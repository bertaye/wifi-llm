#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "StreamingTensor.h"
#include "Tensor.h"
#include "TensorOps.h"

class StreamingModel
{
public:
    using FloatTensor = basicllm::FloatTensor;
    using Q8Tensor = basicllm::Q8Tensor;

    // The shared checkpoint/wire header from LLAMA2_Layers.h
    using ModelConfig = ::ModelConfig;

    struct StreamingWeights
    {
        StreamingTensor token_embedding_table; // (dim, vocab)          also wcls
        StreamingFloatTensor rms_att_weight;   // (dim, n_layers)
        StreamingTensor wq, wk, wv, wo;        // (dim, *, n_layers)
        StreamingFloatTensor rms_ffn_weight;   // (dim, n_layers)
        StreamingTensor w1, w2, w3;            // (*, *, n_layers)
        StreamingFloatTensor rms_final_weight; // (dim,)
    };

    // connectedSocket: ModelHost is already on the line; the constructor
    // takes the buffer size, reads the 28-byte greeting and builds the handles.
    // cacheLen: the KV cache capacity, ForwardWithKVCache's sliding window size
    explicit StreamingModel(int connectedSocket, size_t bufferSize = 96 * 1024, int64_t cacheLen = 10)
        : config(ReadGreeting(connectedSocket, bufferSize)),
          headSize(config.dim / config.n_heads),
          kvDim(headSize * config.n_kv_heads),
          weights{
              {TokenEmbedding, 1, config.dim, config.vocab_size},
              {RmsAtt, 1, config.dim, config.n_layers},
              {Wq, 2, config.dim, config.dim, config.n_layers},
              {Wk, 2, config.dim, kvDim, config.n_layers},
              {Wv, 2, config.dim, kvDim, config.n_layers},
              {Wo, 2, config.dim, config.dim, config.n_layers},
              {RmsFfn, 1, config.dim, config.n_layers},
              {W1, 2, config.dim, config.hidden_dim, config.n_layers},
              {W2, 2, config.hidden_dim, config.dim, config.n_layers},
              {W3, 2, config.dim, config.hidden_dim, config.n_layers},
              {RmsFinal, 1, config.dim},
          },
          cacheLen(cacheLen),
          kCache(kvDim, cacheLen, config.n_layers),
          vCache(kvDim, cacheLen, config.n_layers),
          attScores(cacheLen, config.n_heads),
          dequantColumn(kvDim, 1)
    {
        assert(config.vocab_size > 0 && "unshared wcls is not supported on the streaming side");
        assert(cacheLen >= 2 && "the BOS-pinned eviction needs at least two columns");
    }

    const ModelConfig &Config() const
    {
        return config;
    }

    // For benchmarking/profiling
    int64_t matmulMicros = 0;

    // One forward pass, fully pipelined: every request goes out first, then
    // the compute path drains responses in the same order
    int Forward(const std::vector<int> &tokens, float temperature = 0.0f)
    {
        assert(!tokens.empty());
        const int64_t T = static_cast<int64_t>(tokens.size());

        RequestForwardPass(tokens);

        FloatTensor x = RecvEmbeddings(tokens); // {dim, T}

        for (int32_t l = 0; l < config.n_layers; ++l)
        {
            // Attention block ; responses consumed one at a time
            {
                FloatTensor h = basicllm::RMSNorm(x, weights.rms_att_weight.RecvSlice());

                FloatTensor q(config.dim, T);
                FloatTensor k(kvDim, T);
                FloatTensor v(kvDim, T);
                ChunkedProject(h, weights.wq, q);
                ChunkedProject(h, weights.wk, k);
                ChunkedProject(h, weights.wv, v);
                basicllm::ApplyRoPEInPlace(q, config.n_heads, 10000.0f, 0);
                basicllm::ApplyRoPEInPlace(k, config.n_kv_heads, 10000.0f, 0);

                FloatTensor a = basicllm::MultiHeadAttention(q, k, v, config.n_heads, /*causal=*/true);
                RecvAttentionOut(a, x, T);
            }

            RecvFeedForward(x, T);
        }

        // Only the last position decides the next token
        FloatTensor xLast = basicllm::Slice(x, 1, T - 1, 1);
        FloatTensor xn = basicllm::RMSNorm(xLast, weights.rms_final_weight.Recv());
        return SampleStreamedLogits(xn, temperature);
    }

    // Cached forward for ONE token, same pipelining. K/V are cached pre-RoPE
    // in q8, so sliding just renumbers window indices; BOS stays pinned,
    // column 1 gets evicted
    int ForwardWithKVCache(int token, float temperature = 0.0f)
    {
        if (cachedCount == cacheLen)
        {
            EvictOldest();
        }
        const int64_t pos = cachedCount; // this token's window index

        const std::vector<int> one = {token};
        RequestForwardPass(one);

        FloatTensor x = RecvEmbeddings(one); // {dim, 1}

        for (int32_t l = 0; l < config.n_layers; ++l)
        {
            // Attention block
            {
                FloatTensor h = basicllm::RMSNorm(x, weights.rms_att_weight.RecvSlice());

                FloatTensor q(config.dim, 1);
                FloatTensor k(kvDim, 1);
                FloatTensor v(kvDim, 1);
                ChunkedProject(h, weights.wq, q);
                ChunkedProject(h, weights.wk, k);
                ChunkedProject(h, weights.wv, v);

                // Into the cache before RoPE since we have a sliding window; q alone is rotated, at this index
                Q8Tensor kLayer = basicllm::Slice(kCache, 2, l, 1);
                Q8Tensor vLayer = basicllm::Slice(vCache, 2, l, 1);
                Q8Tensor kColumn = basicllm::Slice(kLayer, 1, pos, 1);
                Q8Tensor vColumn = basicllm::Slice(vLayer, 1, pos, 1);

                //Update the kv caches with the new k/v for this token
                basicllm::Quantize(k, kColumn);
                basicllm::Quantize(v, vColumn);
                
                basicllm::ApplyRoPEInPlace(q, config.n_heads, 10000.0f, pos);

                FloatTensor a(config.dim, 1);
                basicllm::MultiHeadAttentionQ8KVCache(q, kLayer, vLayer, attScores, dequantColumn, a,
                                                      pos + 1, config.n_heads);
                RecvAttentionOut(a, x, 1);
            }

            RecvFeedForward(x, 1);
        }
        ++cachedCount;

        FloatTensor xn = basicllm::RMSNorm(x, weights.rms_final_weight.Recv());
        return SampleStreamedLogits(xn, temperature);
    }

private:
    static ModelConfig ReadGreeting(int connectedSocket, size_t bufferSize)
    {
        bool ok = StreamingTensorBase::Init(connectedSocket, bufferSize);
        assert(ok && "StreamingTensor buffer allocation failed");
        ModelConfig c = {};
        ok = StreamingTensorBase::RecvExact(&c, sizeof c);
        assert(ok && "no config greeting from ModelHost");
        return c;
    }

    // How many weight rows of W fit the buffer at once
    static int64_t MaxBufferRows(const StreamingTensor &W)
    {
        const int64_t rowBytes = W.Count(0) / basicllm::Q8BlockElements * basicllm::Q8BlockBytes;
        const int64_t maxRows = static_cast<int64_t>(StreamingTensorBase::BufferCapacity()) / rowBytes;
        assert(maxRows > 0 && "buffer smaller than one weight row");
        return maxRows;
    }

    // Ask for a weight's whole layer matrix as whole rows
    static void RequestLayerRows(StreamingTensor &W, int32_t layer)
    {
        W.Request({0, 2, {{2, layer, 1}, {1, 0, static_cast<int32_t>(W.Count(1))}}});
    }

    // The pass's whole recipe, in consumption order, in one send
    void RequestForwardPass(const std::vector<int> &tokens)
    {
        StreamingTensorBase::BeginRequestBatch();
        for (int token : tokens)
        {
            weights.token_embedding_table.Request(token); // one embedding row each
        }
        for (int32_t l = 0; l < config.n_layers; ++l)
        {
            weights.rms_att_weight.Request(l);
            RequestLayerRows(weights.wq, l);
            RequestLayerRows(weights.wk, l);
            RequestLayerRows(weights.wv, l);
            RequestLayerRows(weights.wo, l);
            weights.rms_ffn_weight.Request(l);
            RequestLayerRows(weights.w1, l);
            RequestLayerRows(weights.w3, l);
            RequestLayerRows(weights.w2, l);
        }
        weights.rms_final_weight.Request();
        weights.token_embedding_table.Request(
            {0, 1, {{1, 0, static_cast<int32_t>(weights.token_embedding_table.Count(1))}}}); // the classifier sweep
        StreamingTensorBase::FlushRequestBatch();
    }

    // Drain a requested layer matrix in buffer-sized bites of whole rows,
    // matmul'ing each into its slice of out; biting doesn't change the math
    void ChunkedProject(const FloatTensor &x, StreamingTensor &W, FloatTensor &out)
    {
        const int64_t rows = W.Count(1);
        const int64_t maxRows = MaxBufferRows(W);
        if (maxRows < 1)
        {
            abort(); // buffer smaller than one weight row, can't proceed
        }
        for (int64_t r0 = 0; r0 < rows; r0 += maxRows)
        {
            const int64_t n = (rows - r0 < maxRows) ? rows - r0 : maxRows;
            Q8Tensor Wc = W.RecvRows(n);
            FloatTensor outRows = basicllm::Slice(out, 0, r0, n);
            const int64_t t0 = StreamingTensorBase::NowMicros();
            basicllm::MatMul(x, Wc, outRows);
            matmulMicros += StreamingTensorBase::NowMicros() - t0;
        }
    }

    // x += Wo a
    void RecvAttentionOut(const FloatTensor &a, FloatTensor &x, int64_t T)
    {
        FloatTensor attnOut(config.dim, T);
        ChunkedProject(a, weights.wo, attnOut);
        basicllm::AddInPlace(x, attnOut); // residual
    }

    // SwiGLU: x += W2 (SiLU(W1 xn) * W3 xn)
    void RecvFeedForward(FloatTensor &x, int64_t T)
    {
        FloatTensor h2 = basicllm::RMSNorm(x, weights.rms_ffn_weight.RecvSlice());
        FloatTensor gate(config.hidden_dim, T);
        FloatTensor up(config.hidden_dim, T);
        ChunkedProject(h2, weights.w1, gate);
        ChunkedProject(h2, weights.w3, up);
        basicllm::SiLUInPlace(gate);
        basicllm::MulInPlace(gate, up); // gate is now silu(gate) * up
        FloatTensor down(config.dim, T);
        ChunkedProject(gate, weights.w2, down);
        basicllm::AddInPlace(x, down); // residual
    }

    // Streamed argmax/Gumbel sample over the shared classifier: all vocab
    // rows flow through the buffer in bites, only the running best survives
    int SampleStreamedLogits(const FloatTensor &xn, float temperature)
    {
        const int64_t rows = weights.token_embedding_table.Count(1);
        const int64_t maxRows = MaxBufferRows(weights.token_embedding_table);
        FloatTensor chunkLogits(maxRows, 1);

        const bool sampling = temperature > 0.0f;
        // Open-interval uniform so log(u) and log(-log(u)) stay finite
        std::uniform_real_distribution<float> uniform01(1e-6f, 0.999999f);

        int best = 0;
        float bestVal = 0.0f;
        for (int64_t r0 = 0; r0 < rows; r0 += maxRows)
        {
            const int64_t n = (rows - r0 < maxRows) ? rows - r0 : maxRows;
            Q8Tensor rowsView = weights.token_embedding_table.RecvRows(n);
            FloatTensor lc = basicllm::Slice(chunkLogits, 0, 0, n);
            const int64_t t0 = StreamingTensorBase::NowMicros();
            basicllm::MatMul(xn, rowsView, lc);
            matmulMicros += StreamingTensorBase::NowMicros() - t0;

            for (int64_t i = 0; i < n; ++i)
            {
                float val = lc.At(i, 0);
                if (sampling)
                {
                    // Gumbel-max trick here
                    val = val / temperature - std::log(-std::log(uniform01(rng)));
                }
                if (r0 + i == 0 || val > bestVal)
                {
                    bestVal = val;
                    best = static_cast<int>(r0 + i);
                }
            }
        }
        return best;
    }

    // Drop window column 1 from both caches; column 0 (BOS) stays pinned
    void EvictOldest()
    {
        ShiftColumns(kCache);
        ShiftColumns(vCache);
        --cachedCount;
    }

    void ShiftColumns(Q8Tensor &cache)
    {
        const size_t rowBytes = cache.RowBytes();
        for (int32_t l = 0; l < config.n_layers; ++l)
        {
            uint8_t *base = cache.RowData(0, l);
            std::memmove(base + rowBytes, base + 2 * rowBytes, (cachedCount - 2) * rowBytes);
        }
    }

    // Drain the per-token embedding rows, {dim, T}
    FloatTensor RecvEmbeddings(const std::vector<int> &tokens)
    {
        FloatTensor x(config.dim, static_cast<int64_t>(tokens.size()));
        const int first = 0;
        for (size_t t = 0; t < tokens.size(); ++t)
        {
            // Will read the exact number of bytes from the socket
            Q8Tensor row = weights.token_embedding_table.RecvSlice();
            FloatTensor col = basicllm::Slice(x, 1, static_cast<int64_t>(t), 1);
            basicllm::GetRows(row, &first, 1, col);
        }
        return x;
    }

    ModelConfig config;
    int32_t headSize;
    int32_t kvDim;
    StreamingWeights weights;
    int64_t cacheLen;
    Q8Tensor kCache;           // {kvDim, cacheLen, n_layers}, pre-RoPE keys
    Q8Tensor vCache;           // {kvDim, cacheLen, n_layers}
    FloatTensor attScores;     // {cacheLen, n_heads} attention scratch
    FloatTensor dequantColumn; // {kvDim, 1} cache column scratch
    int64_t cachedCount = 0;
    std::mt19937 rng{std::random_device{}()}; // Gumbel-noise RNG; use {42} for reproducible stories
};
