#ifndef MODEL_H
#define MODEL_H

#include "BinaryFileLoader.h"
#include <iostream>
#include "LLAMA2_Layers.h"
#include "Tensor.h"
#include "Tokenizer.h"
#include "Logger.h"
#include "TensorOps.h"
#include <chrono>
#include <random>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>
#include <iomanip>
#include <filesystem>
#include <algorithm>

// Matmul weights are q8, the project default. Activations, norms, KV caches
// and logits stay float.
class Model
{
public:
    using FloatTensor = basicllm::FloatTensor;
    using WeightTensor = basicllm::Q8Tensor;

    // The shared checkpoint/wire header from LLAMA2_Layers.h
    using ModelConfig = ::ModelConfig;
    struct TransformerWeights
    {
        // token embedding table
        WeightTensor token_embedding_table; // (vocab_size, dim)
        // weights for rmsnorms; norms compute in float
        FloatTensor rms_att_weight; // (layer, dim) rmsnorm weights
        FloatTensor rms_ffn_weight; // (layer, dim)
        // weights for matmuls
        WeightTensor wq; // (layer, dim, dim)
        WeightTensor wk; // (layer, dim, dim)
        WeightTensor wv; // (layer, dim, dim)
        WeightTensor wo; // (layer, dim, dim)
        // weights for ffn
        WeightTensor w1; // (layer, hidden_dim, dim)
        WeightTensor w2; // (layer, dim, hidden_dim)
        WeightTensor w3; // (layer, hidden_dim, dim)
        // final rmsnorm
        FloatTensor rms_final_weight; // (dim,)
        // (optional) classifier weights for the logits, on the last layer
        WeightTensor wcls;
    };

    struct Metrics
    {
        std::atomic<uint64_t> generatedTokens = 0;
        std::atomic<double> generateSeconds = 0.0;
        std::atomic<double> lastTokenGenerateMilliSeconds = 0.0;
        void clear()
        {
            generatedTokens = 0;
            generateSeconds = 0.0;
            lastTokenGenerateMilliSeconds = 0.0;
        }
    };

    explicit Model(std::filesystem::path modelBinPath, std::filesystem::path tokenizerBinPath)
    {
        modelBin = BinaryFileLoader::loadFile(modelBinPath);
        if (!modelBin)
        {
            throw std::runtime_error("Failed to load model binary file.");
        }

        memcpy(&config, modelBin.get(), sizeof(ModelConfig));

        Logger::LogDebug("Model config: dim=" + std::to_string(config.dim) +
                         ", hidden_dim=" + std::to_string(config.hidden_dim) +
                         ", n_layers=" + std::to_string(config.n_layers) +
                         ", n_heads=" + std::to_string(config.n_heads) +
                         ", n_kv_heads=" + std::to_string(config.n_kv_heads) +
                         ", vocab_size=" + std::to_string(config.vocab_size) +
                         ", seq_len=" + std::to_string(config.seq_len));

        int headSize = config.dim / config.n_heads; // width of a single head

        // The file is either the raw llama2.c f32 checkpoint or its converted
        // counterpart (same layout, matmul weights as q8 blocks, no freq_cis).
        // There is no file header: the two are told apart by their exact byte
        // size, which the config fully determines.
        int64_t matmulElements = (int64_t)config.dim * config.vocab_size;                    // token_embedding_table
        matmulElements += 2LL * config.n_layers * config.dim * config.n_heads * headSize;    // wq, wo
        matmulElements += 2LL * config.n_layers * config.dim * config.n_kv_heads * headSize; // wk, wv
        matmulElements += 3LL * config.n_layers * config.dim * config.hidden_dim;            // w1, w2, w3
        if (config.vocab_size < 0)
        {
            matmulElements += (int64_t)config.dim * -config.vocab_size; // unshared wcls
        }
        const int64_t normFloats = 2LL * config.n_layers * config.dim + config.dim; // rms_att, rms_ffn, rms_final
        const int64_t freqCisFloats = (int64_t)config.seq_len * headSize;           // only in the f32 checkpoint

        const size_t expectedF32Bytes = sizeof(ModelConfig) + (size_t)(matmulElements + normFloats + freqCisFloats) * sizeof(float);
        const size_t expectedNativeBytes = sizeof(ModelConfig) + (size_t)(matmulElements / basicllm::Q8BlockElements) * basicllm::Q8BlockBytes + (size_t)normFloats * sizeof(float);

        const size_t actualBytes = std::filesystem::file_size(modelBinPath);
        nativeWeightFile = actualBytes == expectedNativeBytes;
        if (!nativeWeightFile && actualBytes != expectedF32Bytes)
        {
            throw std::runtime_error("model file size (" + std::to_string(actualBytes) + " bytes) matches neither an f32 checkpoint (" + std::to_string(expectedF32Bytes) + ") nor a native q8 file (" + std::to_string(expectedNativeBytes) + ") for this config");
        }
        Logger::LogDebug(nativeWeightFile ? "Loading q8 weights zero-copy"
                                          : "Loading f32 checkpoint, quantizing to q8");

        uint8_t *cursor = reinterpret_cast<uint8_t *>(modelBin.get()) + sizeof(ModelConfig);

        // One embedding row per vocab token, row width dim
        weights.token_embedding_table = LoadMatMulWeight(config.dim, config.vocab_size, 1, cursor);

        weights.rms_att_weight = FloatTensor::View(config.dim, config.n_layers, 1, 1, cursor);
        cursor += (size_t)config.n_layers * config.dim * sizeof(float);

        weights.wq = LoadMatMulWeight(config.dim, config.n_heads * headSize, config.n_layers, cursor);
        weights.wk = LoadMatMulWeight(config.dim, config.n_kv_heads * headSize, config.n_layers, cursor);
        weights.wv = LoadMatMulWeight(config.dim, config.n_kv_heads * headSize, config.n_layers, cursor);
        weights.wo = LoadMatMulWeight(config.n_heads * headSize, config.dim, config.n_layers, cursor);

        weights.rms_ffn_weight = FloatTensor::View(config.dim, config.n_layers, 1, 1, cursor);
        cursor += (size_t)config.n_layers * config.dim * sizeof(float);

        weights.w1 = LoadMatMulWeight(config.dim, config.hidden_dim, config.n_layers, cursor);
        weights.w2 = LoadMatMulWeight(config.hidden_dim, config.dim, config.n_layers, cursor);
        weights.w3 = LoadMatMulWeight(config.dim, config.hidden_dim, config.n_layers, cursor);

        weights.rms_final_weight = FloatTensor::View(config.dim, 1, 1, 1, cursor);
        cursor += (size_t)config.dim * sizeof(float);
        if (!nativeWeightFile)
        {
            cursor += (size_t)freqCisFloats * sizeof(float); // Skip freq_cis_real and freq_cis_imag
        }
        weights.wcls = config.vocab_size > 0 ? weights.token_embedding_table : LoadMatMulWeight(config.dim, config.vocab_size, 1, cursor);

        // Initialize the Tokenizer
        tokenizer = std::move(Tokenizer(tokenizerBinPath, config.vocab_size));
        Logger::LogDebug("Initialized tokenizer with vocab size: " + std::to_string(tokenizer.VocabSize()));
    }

    ~Model()
    {
        for (auto &thr : metricThreads)
        {
            if (thr.joinable())
            {
                thr.join();
            }
        }
    }

    std::string Generate(const std::string &prompt, int maxNewTokens, float temperature, std::ostream &outStream, bool stream = true)
    {
        metrics.clear();
        // Encode prompt: BOS prepended, no EOS.
        std::vector<int> tokens = tokenizer.Encode(prompt, /*addBos=*/true, /*addEos=*/false);

        std::string output;
        int prevToken = tokens.empty() ? Tokenizer::BosToken : tokens.back();
        std::cout << prompt << std::flush;
        auto startTime = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < maxNewTokens && step < config.seq_len; ++step)
        {
            auto singleTokenStartTime = std::chrono::high_resolution_clock::now();
            FloatTensor logits = Forward(tokens);                                                                             // {vocab, seqLen}
            int next = static_cast<int>(basicllm::Sample(logits, static_cast<int64_t>(tokens.size()) - 1, temperature, rng)); // temperature<=0 => greedy

            if (next == Tokenizer::EosToken)
            {
                break;
            }

            auto piece = tokenizer.Decode(prevToken, next);
            auto singleTokenEndTime = std::chrono::high_resolution_clock::now();

            // Serialize the token write + metric update with the live-metrics
            // thread so their terminal escape sequences never interleave.
            {
                const char *colors[3] = {"\033[31m", "\033[32m", "\033[34m"}; // red / green / blue
                std::lock_guard<std::mutex> lock(streamMutex);
                if (stream)
                {
                    outStream << colors[metrics.generatedTokens % 3] << piece << "\033[0m" << std::flush;
                }
                metrics.generatedTokens++;
                metrics.lastTokenGenerateMilliSeconds =
                    std::chrono::duration<double, std::milli>(singleTokenEndTime - singleTokenStartTime).count();
            }
            streamCV.notify_one();

            output += piece;
            prevToken = next;
            tokens.push_back(next);

            if (static_cast<int>(tokens.size()) >= config.seq_len)
            {
                break; // hit model's context limit
            }
        }
        auto endTime = std::chrono::high_resolution_clock::now();
        metrics.generateSeconds.store(std::chrono::duration<double>(endTime - startTime).count());

        printMetrics.store(false);
        streamCV.notify_all();
        for (auto &thr : metricThreads)
        {
            if (thr.joinable())
            {
                thr.join();
            }
        }
        metricThreads.clear();
        std::cout << std::endl
                  << std::flush;

        return output;
    }

    std::string GenerateWithKVCache(const std::string &prompt, int maxNewTokens, float temperature, std::ostream &outStream, bool stream = true)
    {
        metrics.clear();
        std::vector<int> tokens = tokenizer.Encode(prompt, /*addBos=*/true, /*addEos=*/false);

        // The tensors of THIS generation: input-specific, so they live here,
        // not as members. Allocated once; the token loop below never allocates
        const int headSize = config.dim / config.n_heads;
        const int kv_dim = headSize * config.n_kv_heads; // k_dim = v_dim = n_kv_heads * headSize

        FloatTensor x(config.dim, 1);          // the residual stream
        FloatTensor xb(config.dim, 1);         // scratch: normed input / attention output
        FloatTensor xb2(config.dim, 1);        // scratch: projection output
        FloatTensor q(config.dim, 1);          // query (k and v go straight into the caches)
        FloatTensor hb(config.hidden_dim, 1);  // feed-forward gate
        FloatTensor hb2(config.hidden_dim, 1); // feed-forward up

        // key_cache stores each token's key vector. One row = one token, width kv_dim,
        // holding ALL kv-heads concatenated, and the matrix repeats per layer
        FloatTensor keyCache(kv_dim, config.seq_len, config.n_layers);
        FloatTensor valueCache(kv_dim, config.seq_len, config.n_layers);

        // With the KV cache only a 'single' token is inferred at a time, so
        //(seq_len, n_heads) score scratch is enough
        FloatTensor att(config.seq_len, config.n_heads); // one score per head per token
        FloatTensor logits(config.vocab_size, 1);        // one score per vocab token

        std::string output;
        int prevToken = tokens.empty() ? Tokenizer::BosToken : tokens.back();
        std::cout << prompt << std::flush;

        auto startTime = std::chrono::high_resolution_clock::now();

        int token = tokens[0]; // start by feeding the first prompt token
        for (int step = 0; step < (maxNewTokens + tokens.size() - 1) && step < config.seq_len; ++step)
        {
            auto singleTokenStartTime = std::chrono::high_resolution_clock::now();
            ForwardWithKVCache(token, step, x, xb, xb2, q, hb, hb2, att, logits, keyCache, valueCache); // fills logits {vocab, 1}

            int next;
            if (step < static_cast<int64_t>(tokens.size()) - 1)
            {
                // PREFILL: still inside the prompt -> we already know the next token, just feed it.
                next = tokens[step + 1];
            }
            else
            {
                // DECODE: past the prompt -> actually sample from the logits.
                next = static_cast<int>(basicllm::Sample(logits, 0, temperature, rng)); // col 0: only column
                if (next == Tokenizer::EosToken)
                {
                    break;
                }

                auto piece = tokenizer.Decode(prevToken, next);
                auto singleTokenEndTime = std::chrono::high_resolution_clock::now();

                // Serialize the token write + metric update with the live-metrics
                // thread so their terminal escape sequences never interleave.
                {
                    const char *colors[3] = {"\033[31m", "\033[32m", "\033[34m"}; // red / green / blue
                    std::lock_guard<std::mutex> lock(streamMutex);
                    if (stream)
                    {
                        outStream << colors[metrics.generatedTokens % 3] << piece << "\033[0m" << std::flush;
                    }
                    metrics.generatedTokens++;
                    metrics.lastTokenGenerateMilliSeconds =
                        std::chrono::duration<double, std::milli>(singleTokenEndTime - singleTokenStartTime).count();
                }
                streamCV.notify_one();
                output += piece;
                prevToken = next;
            }

            token = next;
        }
        auto endTime = std::chrono::high_resolution_clock::now();
        metrics.generateSeconds.store(std::chrono::duration<double>(endTime - startTime).count());
        printMetrics.store(false);
        streamCV.notify_all();
        for (auto &thr : metricThreads)
        {
            if (thr.joinable())
            {
                thr.join();
            }
        }
        metricThreads.clear();
        std::cout << std::endl
                  << std::flush;
        return output;
    }

    FloatTensor Forward(const std::vector<int> &tokens)
    {
        const int64_t seqLen = static_cast<int64_t>(tokens.size());

        // Embed the tokens: {dim, seqLen}
        FloatTensor x = EmbedTokens(tokens.data(), seqLen);

        for (int l = 0; l < config.n_layers; ++l)
        {
            // Attention block
            FloatTensor h = basicllm::RMSNorm(x, basicllm::Slice(weights.rms_att_weight, 1, l, 1)); // hidden state

            FloatTensor q = ProjectWeight(h, weights.wq, l);
            FloatTensor k = ProjectWeight(h, weights.wk, l);
            FloatTensor v = ProjectWeight(h, weights.wv, l);
            basicllm::ApplyRoPEInPlace(q, config.n_heads);
            basicllm::ApplyRoPEInPlace(k, config.n_kv_heads);

            FloatTensor a = basicllm::MultiHeadAttention(q, k, v, config.n_heads, /*causal=*/true);
            basicllm::AddInPlace(x, ProjectWeight(a, weights.wo, l)); // residual
            FloatTensor h2 = basicllm::RMSNorm(x, basicllm::Slice(weights.rms_ffn_weight, 1, l, 1));

            // Feed-forward block (SwiGLU)
            FloatTensor gate = ProjectWeight(h2, weights.w1, l);
            FloatTensor up = ProjectWeight(h2, weights.w3, l);
            basicllm::SiLUInPlace(gate);
            basicllm::MulInPlace(gate, up);
            basicllm::AddInPlace(x, ProjectWeight(gate, weights.w2, l)); // residual
        }

        x = basicllm::RMSNorm(x, weights.rms_final_weight); // final norm
        return ProjectWeight(x, weights.wcls, 0);           // logits {vocab, seqLen}
    }

    // The cached forward pass for ONE token, allocation-free: the caller owns
    // every tensor and passes it in; this function only fills them.
    //   x, xb, xb2, q         {dim, 1}            residual stream + scratch
    //   hb, hb2               {hidden_dim, 1}     feed-forward gate / up
    //   att                   {seq_len, n_heads}  attention score rows
    //   logits                {vocab_size, 1}     the output
    //   kCache, vCache        {kv_dim, seq_len, n_layers}
    // k and v are PROJECTED straight into their cache column, so there is no
    // separate cache write step and no k/v scratch tensors at all.
    void ForwardWithKVCache(int token, int64_t pos,
                            FloatTensor &x, FloatTensor &xb, FloatTensor &xb2,
                            FloatTensor &q, FloatTensor &hb, FloatTensor &hb2,
                            FloatTensor &att, FloatTensor &logits,
                            FloatTensor &kCache, FloatTensor &vCache)
    {
        EmbedTokens(&token, 1, x);

        for (int l = 0; l < config.n_layers; ++l)
        {
            // Attention block
            basicllm::RMSNorm(x, basicllm::Slice(weights.rms_att_weight, 1, l, 1), xb);

            // This layer's k-v cache planes, and this token's column inside them
            FloatTensor kCache_layer = basicllm::Slice(kCache, 2, l, 1);
            FloatTensor vCache_layer = basicllm::Slice(vCache, 2, l, 1);
            FloatTensor kColumn = basicllm::Slice(kCache_layer, 1, pos, 1);
            FloatTensor vColumn = basicllm::Slice(vCache_layer, 1, pos, 1);

            ProjectWeight(xb, weights.wq, l, q);
            ProjectWeight(xb, weights.wk, l, kColumn); // k lands in the cache directly
            ProjectWeight(xb, weights.wv, l, vColumn); // v too
            basicllm::ApplyRoPEInPlace(q, config.n_heads, 10000.0f, pos);
            basicllm::ApplyRoPEInPlace(kColumn, config.n_kv_heads, 10000.0f, pos);

            basicllm::MultiHeadAttentionWithKVCache(q, kCache_layer, vCache_layer, att, xb, pos, config.n_heads);

            ProjectWeight(xb, weights.wo, l, xb2);
            basicllm::AddInPlace(x, xb2); // residual

            // Feed-forward block (SwiGLU)
            basicllm::RMSNorm(x, basicllm::Slice(weights.rms_ffn_weight, 1, l, 1), xb);
            ProjectWeight(xb, weights.w1, l, hb);  // gate
            ProjectWeight(xb, weights.w3, l, hb2); // up
            basicllm::SiLUInPlace(hb);
            basicllm::MulInPlace(hb, hb2);
            ProjectWeight(hb, weights.w2, l, xb2); // down
            basicllm::AddInPlace(x, xb2);          // residual
        }

        basicllm::RMSNorm(x, weights.rms_final_weight, xb); // final norm
        ProjectWeight(xb, weights.wcls, 0, logits);         // logits {vocab, 1}
    }

    void enableLiveMetrics()
    {
        printMetrics.store(true);
        std::cout << std::endl; // padding
        metricThreads.emplace_back([this]()
                                   {
            auto lastTokenCount = this->metrics.generatedTokens.load();
            while (this->printMetrics.load())
            {
                std::unique_lock lock(streamMutex);
                streamCV.wait(lock, [&lastTokenCount, this]() {return lastTokenCount != this->metrics.generatedTokens.load() || !this->printMetrics.load(); });
                lastTokenCount = this->metrics.generatedTokens.load();

                std::cout << "\033[s";
                std::cout << "\033[1;1H";
                std::cout << std::left << std::setw(15);
                std::cout << std::setprecision(3) << 1000.0/this->metrics.lastTokenGenerateMilliSeconds.load();
                std::cout << " tokens/sec";
                std::cout << "\033[u";
                std::cout.flush();
            } });
    }

    Metrics *getMetrics()
    {
        return &metrics;
    }

    const ModelConfig &Config() const { return config; }
    const TransformerWeights &Weights() const { return weights; }

private:
    // Loads one matmul weight section at the byte cursor and advances it.
    // Native q8 file: zero-copy view over the blocks. f32 checkpoint:
    // quantized through Quantize (count0 must divide by the block size).
    WeightTensor LoadMatMulWeight(int64_t count0, int64_t count1, int64_t count2, uint8_t *&cursor)
    {
        if (nativeWeightFile)
        {
            WeightTensor view = WeightTensor::View(count0, count1, count2, 1, cursor);
            cursor += view.TotalBytes();
            return view;
        }

        FloatTensor f32View = FloatTensor::View(count0, count1, count2, 1, cursor);
        cursor += f32View.TotalBytes();
        WeightTensor quantized(count0, count1, count2);
        basicllm::Quantize(f32View, quantized);
        return quantized;
    }

    // Weight projection: out = W[layer] * x through the q8 matmul.
    void ProjectWeight(const FloatTensor &x, const WeightTensor &W, int64_t layer, FloatTensor &out)
    {
        basicllm::MatMul(x, basicllm::Slice(W, 2, layer, 1), out);
    }

    // Returning form of ProjectWeight
    FloatTensor ProjectWeight(const FloatTensor &x, const WeightTensor &W, int64_t layer)
    {
        FloatTensor out(W.ElementCounts[1], x.ElementCounts[1]);
        ProjectWeight(x, W, layer, out);
        return out;
    }

    // Embedding lookup: float rows out of the q8 table
    void EmbedTokens(const int *tokenIds, int64_t seqLen, FloatTensor &out)
    {
        basicllm::GetRows(weights.token_embedding_table, tokenIds, seqLen, out);
    }

    // Returning form of EmbedTokens
    FloatTensor EmbedTokens(const int *tokenIds, int64_t seqLen)
    {
        FloatTensor out(config.dim, seqLen);
        EmbedTokens(tokenIds, seqLen, out);
        return out;
    }

    ModelConfig config{};
    TransformerWeights weights{};
    bool nativeWeightFile = false; // weights stored as q8 on disk, loaded as zero-copy views
    std::unique_ptr<char[]> modelBin;
    Tokenizer tokenizer;
    Metrics metrics{};
    std::atomic<bool> printMetrics{false};
    std::mutex streamMutex;
    std::vector<std::thread> metricThreads;
    std::condition_variable streamCV;
    std::mt19937 rng{std::random_device{}()}; // temperature-sampling RNG; use {42} for reproducible runs
};

#endif // MODEL_H
