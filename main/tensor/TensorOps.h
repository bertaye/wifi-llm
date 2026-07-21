#pragma once

#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "Tensor.h"

namespace basicllm
{

    // Scale first, 32 quants after; memcpy because blocks are not float aligned
    inline float Q8BlockScale(const uint8_t *block)
    {
        float s;
        std::memcpy(&s, block, sizeof s);
        return s;
    }

    inline const int8_t *Q8BlockQuants(const uint8_t *block)
    {
        return reinterpret_cast<const int8_t *>(block + sizeof(float));
    }

    inline int8_t *Q8BlockQuants(uint8_t *block)
    {
        return reinterpret_cast<int8_t *>(block + sizeof(float));
    }

    // Float tensor to q8 blocks, one scale per 32 elements
    inline void Quantize(const FloatTensor &x, Q8Tensor &out)
    {
        const int64_t cols = x.ElementCounts[0];
        assert(out.ElementCounts[0] == cols);
        assert(out.ElementCounts[1] == x.ElementCounts[1]);
        assert(out.ElementCounts[2] == x.ElementCounts[2]);
        assert(out.ElementCounts[3] == x.ElementCounts[3]);

        const int64_t blocks = cols / Q8BlockElements;
        for (int64_t i3 = 0; i3 < x.ElementCounts[3]; ++i3)
        {
            for (int64_t i2 = 0; i2 < x.ElementCounts[2]; ++i2)
            {
                for (int64_t i1 = 0; i1 < x.ElementCounts[1]; ++i1)
                {
                    uint8_t *row = out.RowData(i1, i2, i3);
                    for (int64_t b = 0; b < blocks; ++b)
                    {
                        const int64_t c0 = b * Q8BlockElements;
                        float maxAbs = 0.0f;
                        for (int64_t i = 0; i < Q8BlockElements; ++i)
                        {
                            const float v = std::fabs(x.At(c0 + i, i1, i2, i3));
                            if (v > maxAbs)
                            {
                                maxAbs = v;
                            }
                        }
                        const float scale = maxAbs / 127.0f;
                        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
                        uint8_t *block = row + b * Q8BlockBytes;
                        std::memcpy(block, &scale, sizeof scale);
                        int8_t *quants = Q8BlockQuants(block);
                        for (int64_t i = 0; i < Q8BlockElements; ++i)
                        {
                            quants[i] = static_cast<int8_t>(std::lroundf(x.At(c0 + i, i1, i2, i3) * inv));
                        }
                    }
                }
            }
        }
    }

    // Weight matmul against a q8 tensor: out[r,t] = sum_k W[k,r] * x[k,t].
    // x: {K, T} float, w: {K, rows} q8, out: {rows, T} float.
    inline void MatMul(const FloatTensor &x, const Q8Tensor &w, FloatTensor &out)
    {
        const int64_t K = x.ElementCounts[0];
        const int64_t T = x.ElementCounts[1];
        const int64_t rows = w.ElementCounts[1];
        assert(w.ElementCounts[0] == K);
        assert(out.ElementCounts[0] == rows && out.ElementCounts[1] == T);

        const int64_t blocks = K / Q8BlockElements;
        for (int64_t t = 0; t < T; ++t)
        {
            for (int64_t r = 0; r < rows; ++r)
            {
                const uint8_t *row = w.RowData(r);
                float sum = 0.0f;
                for (int64_t b = 0; b < blocks; ++b)
                {
                    const uint8_t *block = row + b * Q8BlockBytes;
                    const int8_t *quants = Q8BlockQuants(block);
                    const int64_t k0 = b * Q8BlockElements;
                    float dot = 0.0f;
                    for (int64_t i = 0; i < Q8BlockElements; ++i)
                    {
                        dot += quants[i] * x.At(k0 + i, t);
                    }
                    sum += Q8BlockScale(block) * dot;
                }
                out.At(r, t) = sum;
            }
        }
    }

    // Q8 back to floats; shapes must match
    inline void Dequantize(const Q8Tensor &x, FloatTensor &out)
    {
        const int64_t cols = x.ElementCounts[0];
        assert(out.ElementCounts[0] == cols);
        assert(out.ElementCounts[1] == x.ElementCounts[1]);
        assert(out.ElementCounts[2] == x.ElementCounts[2]);
        assert(out.ElementCounts[3] == x.ElementCounts[3]);

        const int64_t blocks = cols / Q8BlockElements;
        for (int64_t i3 = 0; i3 < x.ElementCounts[3]; ++i3)
        {
            for (int64_t i2 = 0; i2 < x.ElementCounts[2]; ++i2)
            {
                for (int64_t i1 = 0; i1 < x.ElementCounts[1]; ++i1)
                {
                    const uint8_t *row = x.RowData(i1, i2, i3);
                    for (int64_t b = 0; b < blocks; ++b)
                    {
                        const uint8_t *block = row + b * Q8BlockBytes;
                        const int8_t *quants = Q8BlockQuants(block);
                        const float scale = Q8BlockScale(block);
                        const int64_t c0 = b * Q8BlockElements;
                        for (int64_t i = 0; i < Q8BlockElements; ++i)
                        {
                            out.At(c0 + i, i1, i2, i3) = scale * quants[i];
                        }
                    }
                }
            }
        }
    }

    // Slice along dim: keep elements [start, start+length). Zero-copy view sharing
    // bytes and strides, so the result may be non contiguous.
    inline FloatTensor Slice(const FloatTensor &x, int dim, int64_t start, int64_t length)
    {
        assert(dim >= 0 && dim < MaxDims);
        assert(start >= 0 && start + length <= x.ElementCounts[dim]);
        FloatTensor v = x;
        v.ElementCounts[dim] = length;
        v.Data = x.Data + start * x.ByteStrides[dim];
        return v;
    }

    // Q8 variant. Dim 0 cuts must land on block boundaries.
    inline Q8Tensor Slice(const Q8Tensor &x, int dim, int64_t start, int64_t length)
    {
        assert(dim >= 0 && dim < MaxDims);
        assert(start >= 0 && start + length <= x.ElementCounts[dim]);
        Q8Tensor v = x;
        v.ElementCounts[dim] = length;
        if (dim == 0)
        {
            assert(start % Q8BlockElements == 0 && length % Q8BlockElements == 0);
            v.Data = x.Data + start / Q8BlockElements * x.ByteStrides[0];
        }
        else
        {
            v.Data = x.Data + start * x.ByteStrides[dim];
        }
        return v;
    }

    // Embedding lookup: out column s = float row tokenIds[s] of the q8 table
    inline void GetRows(const Q8Tensor &table, const int *tokenIds, int64_t seqLen, FloatTensor &out)
    {
        assert(out.ElementCounts[0] == table.ElementCounts[0] && out.ElementCounts[1] == seqLen);
        for (int64_t s = 0; s < seqLen; ++s)
        {
            FloatTensor col = Slice(out, 1, s, 1);
            Dequantize(Slice(table, 1, tokenIds[s], 1), col);
        }
    }

    // Transpose: swap dims 0 and 1. Zero-copy view.
    inline FloatTensor Transpose(const FloatTensor &a)
    {
        FloatTensor t = a;
        std::swap(t.ElementCounts[0], t.ElementCounts[1]);
        std::swap(t.ByteStrides[0], t.ByteStrides[1]);
        return t;
    }

    // C = A * B.  A: {K, M}, B: {N, K}, C: {N, M}.  C[m,n] = sum_k A[m,k] * B[k,n].
    inline FloatTensor MatMul(const FloatTensor &a, const FloatTensor &b)
    {
        const int64_t K = a.ElementCounts[0];
        const int64_t M = a.ElementCounts[1];
        const int64_t N = b.ElementCounts[0];
        assert(b.ElementCounts[1] == K);

        FloatTensor c(N, M);
        for (int64_t m = 0; m < M; ++m)
        {
            for (int64_t n = 0; n < N; ++n)
            {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k)
                {
                    sum += a.At(k, m) * b.At(n, k);
                }
                c.At(n, m) = sum;
            }
        }
        return c;
    }

    inline void ScaleInPlace(FloatTensor &a, float s)
    {
        for (int64_t r = 0; r < a.ElementCounts[1]; ++r)
        {
            for (int64_t c = 0; c < a.ElementCounts[0]; ++c)
            {
                a.At(c, r) *= s;
            }
        }
    }

    // Row-wise softmax, numerically stable.
    inline void SoftmaxInPlace(FloatTensor &a)
    {
        const int64_t cols = a.ElementCounts[0];
        const int64_t rows = a.ElementCounts[1];
        for (int64_t r = 0; r < rows; ++r)
        {
            float maxVal = a.At(0, r);
            for (int64_t c = 1; c < cols; ++c)
            {
                if (a.At(c, r) > maxVal)
                {
                    maxVal = a.At(c, r);
                }
            }
            float sum = 0.0f;
            for (int64_t c = 0; c < cols; ++c)
            {
                const float e = std::exp(a.At(c, r) - maxVal);
                a.At(c, r) = e;
                sum += e;
            }
            for (int64_t c = 0; c < cols; ++c)
            {
                a.At(c, r) /= sum;
            }
        }
    }

    // out[c,r] = x[c,r] / sqrt(sum_c x[c]^2 / N + eps) * weight[c]
    inline void RMSNorm(const FloatTensor &x, const FloatTensor &weight, FloatTensor &out, float eps = 1e-5f)
    {
        const int64_t cols = x.ElementCounts[0];
        const int64_t rows = x.ElementCounts[1];
        assert(weight.ElementCounts[0] == cols);
        assert(out.ElementCounts[0] == cols && out.ElementCounts[1] == rows);

        for (int64_t r = 0; r < rows; ++r)
        {
            float sumSq = 0.0f;
            for (int64_t c = 0; c < cols; ++c)
            {
                const float v = x.At(c, r);
                sumSq += v * v;
            }
            const float invRms = 1.0f / std::sqrt(sumSq / (float)cols + eps);
            for (int64_t c = 0; c < cols; ++c)
            {
                out.At(c, r) = x.At(c, r) * invRms * weight.At(c);
            }
        }
    }

    inline FloatTensor RMSNorm(const FloatTensor &x, const FloatTensor &weight, float eps = 1e-5f)
    {
        FloatTensor out(x.ElementCounts[0], x.ElementCounts[1]);
        RMSNorm(x, weight, out, eps);
        return out;
    }

    // silu(x) = x * sigmoid(x)
    inline void SiLUInPlace(FloatTensor &x)
    {
        for (int64_t r = 0; r < x.ElementCounts[1]; ++r)
        {
            for (int64_t c = 0; c < x.ElementCounts[0]; ++c)
            {
                const float v = x.At(c, r);
                x.At(c, r) = v / (1.0f + std::exp(-v));
            }
        }
    }

    inline void AddInPlace(FloatTensor &a, const FloatTensor &b)
    {
        assert(b.ElementCounts[0] == a.ElementCounts[0] && b.ElementCounts[1] == a.ElementCounts[1]);
        for (int64_t r = 0; r < a.ElementCounts[1]; ++r)
        {
            for (int64_t c = 0; c < a.ElementCounts[0]; ++c)
            {
                a.At(c, r) += b.At(c, r);
            }
        }
    }

    inline void MulInPlace(FloatTensor &a, const FloatTensor &b)
    {
        assert(b.ElementCounts[0] == a.ElementCounts[0] && b.ElementCounts[1] == a.ElementCounts[1]);
        for (int64_t r = 0; r < a.ElementCounts[1]; ++r)
        {
            for (int64_t c = 0; c < a.ElementCounts[0]; ++c)
            {
                a.At(c, r) *= b.At(c, r);
            }
        }
    }

    // RoPE per head, rotating in place. X is {dim, seqLen} with dim = numHeads * headDim;
    // the frequency schedule restarts per head. Used on Q and K, V is untouched.
    inline void ApplyRoPEInPlace(FloatTensor &x, int numHeads, float base = 10000.0f, int64_t positionOffset = 0)
    {
        const int64_t dim = x.ElementCounts[0];
        const int64_t seqLen = x.ElementCounts[1];
        const int64_t headDim = dim / numHeads;
        assert(dim % numHeads == 0);
        assert(headDim % 2 == 0);

        const int64_t numPairs = headDim / 2;
        for (int64_t r = 0; r < seqLen; ++r)
        {
            const int64_t position = positionOffset + r;
            for (int h = 0; h < numHeads; ++h)
            {
                const int64_t start = h * headDim;
                for (int64_t i = 0; i < numPairs; ++i)
                {
                    const float freq = std::pow(base, -2.0f * (float)i / (float)headDim);
                    const float angle = (float)position * freq;
                    const float cosA = std::cos(angle);
                    const float sinA = std::sin(angle);

                    const float v0 = x.At(start + 2 * i, r);
                    const float v1 = x.At(start + 2 * i + 1, r);
                    x.At(start + 2 * i, r) = v0 * cosA - v1 * sinA;
                    x.At(start + 2 * i + 1, r) = v0 * sinA + v1 * cosA;
                }
            }
        }
    }

    // Greedy sample: vocab index of the largest logit at sequence position pos.
    inline int64_t ArgMax(const FloatTensor &logits, int64_t pos)
    {
        const int64_t vocabSize = logits.ElementCounts[0];
        int64_t best = 0;
        float bestVal = logits.At(0, pos);
        for (int64_t v = 1; v < vocabSize; ++v)
        {
            const float val = logits.At(v, pos);
            if (val > bestVal)
            {
                bestVal = val;
                best = v;
            }
        }
        return best;
    }

    // Temperature sampling from softmax(logits[:,pos] / temperature).
    // temperature <= 0 falls back to greedy.
    inline int64_t Sample(const FloatTensor &logits, int64_t pos, float temperature, std::mt19937 &rng)
    {
        const int64_t vocabSize = logits.ElementCounts[0];
        if (temperature <= 0.0f)
        {
            return ArgMax(logits, pos);
        }

        float maxLogit = logits.At(0, pos);
        for (int64_t v = 1; v < vocabSize; ++v)
        {
            maxLogit = std::max(maxLogit, logits.At(v, pos));
        }

        std::vector<float> probs(vocabSize);
        float sum = 0.0f;
        for (int64_t v = 0; v < vocabSize; ++v)
        {
            const float e = std::exp((logits.At(v, pos) - maxLogit) / temperature);
            probs[v] = e;
            sum += e;
        }

        // Inverse-CDF draw against the unnormalized cumulative sum.
        std::uniform_real_distribution<float> dist(0.0f, sum);
        const float r = dist(rng);
        float cumulative = 0.0f;
        for (int64_t v = 0; v < vocabSize; ++v)
        {
            cumulative += probs[v];
            if (r < cumulative)
            {
                return v;
            }
        }
        return vocabSize - 1;
    }

    // Causal mask: score of a token against its successors goes to -inf.
    inline void MaskCausal(FloatTensor &scores)
    {
        const float negInf = -std::numeric_limits<float>::infinity();
        for (int64_t r = 0; r < scores.ElementCounts[1]; ++r)
        {
            for (int64_t c = r + 1; c < scores.ElementCounts[0]; ++c)
            {
                scores.At(c, r) = negInf;
            }
        }
    }

    // Attention(Q, K, V) = softmax(Q*K^T / sqrt(headDim)) * V, optionally causal.
    // Q: {headDim, seqQ}, K: {headDim, seqK}, V: {headDimV, seqK} -> out: {headDimV, seqQ}.
    inline FloatTensor Attention(const FloatTensor &q, const FloatTensor &k, const FloatTensor &v, bool causal = false)
    {
        const int64_t headDim = q.ElementCounts[0];
        FloatTensor scores = MatMul(q, Transpose(k));
        ScaleInPlace(scores, 1.0f / std::sqrt((float)headDim));
        if (causal)
        {
            MaskCausal(scores);
        }
        SoftmaxInPlace(scores);
        return MatMul(scores, v);
    }

    // Multi-head attention: attend per headDim wide slice, concatenate back.
    // Q/K/V: {embedDim, seqLen}, embedDim = numHeads * headDim.
    inline FloatTensor MultiHeadAttention(const FloatTensor &q, const FloatTensor &k, const FloatTensor &v,
                                          int numHeads, bool causal = false)
    {
        const int64_t embedDim = q.ElementCounts[0];
        const int64_t seqLen = q.ElementCounts[1];
        const int64_t headDim = embedDim / numHeads;
        assert(embedDim % numHeads == 0);

        FloatTensor out(embedDim, seqLen);
        for (int h = 0; h < numHeads; ++h)
        {
            const int64_t start = h * headDim;
            FloatTensor oh = Attention(Slice(q, 0, start, headDim), Slice(k, 0, start, headDim), Slice(v, 0, start, headDim), causal);
            for (int64_t r = 0; r < seqLen; ++r)
            {
                for (int64_t c = 0; c < headDim; ++c)
                {
                    out.At(start + c, r) = oh.At(c, r);
                }
            }
        }
        return out;
    }

    // One-token attention against the KV cache, allocation free.
    //   q:              {dim, 1}            this token's query, already RoPE'd
    //   kCache, vCache: {kvDim, seqLen}     THIS layer's planes; k/v for pos already written
    //   att:            {seqLen, numHeads}  caller-owned score scratch
    //   out:            {dim, 1}
    // Attends over columns 0..pos. Assumes n_kv_heads == n_heads.
    inline void MultiHeadAttentionWithKVCache(const FloatTensor &q, const FloatTensor &kCache, const FloatTensor &vCache,
                                              FloatTensor &att, FloatTensor &out, int64_t pos, int numHeads)
    {
        const int64_t dim = q.ElementCounts[0];
        const int64_t headDim = dim / numHeads;
        assert(kCache.ElementCounts[0] == dim && "GQA is not supported yet");
        assert(att.ElementCounts[0] > pos);

        const float scale = 1.0f / std::sqrt((float)headDim);
        for (int h = 0; h < numHeads; ++h)
        {
            const int64_t offset = h * headDim;

            float maxVal = -std::numeric_limits<float>::infinity();
            for (int64_t t = 0; t <= pos; ++t)
            {
                float dot = 0.0f;
                for (int64_t c = 0; c < headDim; ++c)
                {
                    dot += q.At(offset + c, 0) * kCache.At(offset + c, t);
                }
                const float score = dot * scale;
                att.At(t, h) = score;
                if (score > maxVal)
                {
                    maxVal = score;
                }
            }

            float sum = 0.0f;
            for (int64_t t = 0; t <= pos; ++t)
            {
                const float e = std::exp(att.At(t, h) - maxVal);
                att.At(t, h) = e;
                sum += e;
            }
            const float inv = 1.0f / sum;

            for (int64_t c = 0; c < headDim; ++c)
            {
                float acc = 0.0f;
                for (int64_t t = 0; t <= pos; ++t)
                {
                    acc += att.At(t, h) * vCache.At(offset + c, t);
                }
                out.At(offset + c, 0) = acc * inv;
            }
        }
    }

    // One-token attention against a q8 KV cache of pre-RoPE keys: each key
    // is rotated at its window index while read, so the window slides freely.
    //   q:              {dim, 1}         already RoPE'd at index count-1
    //   kCache, vCache: {kvDim, len} q8  THIS layer's planes, count columns valid
    //   att:            {len, numHeads}  score scratch
    //   column:         {kvDim, 1}       dequant scratch
    //   out:            {dim, 1}
    // Assumes n_kv_heads == n_heads.
    inline void MultiHeadAttentionQ8KVCache(const FloatTensor &q, const Q8Tensor &kCache, const Q8Tensor &vCache,
                                            FloatTensor &att, FloatTensor &column, FloatTensor &out,
                                            int64_t count, int numHeads, float base = 10000.0f)
    {
        const int64_t dim = q.ElementCounts[0];
        const int64_t headDim = dim / numHeads;
        assert(kCache.ElementCounts[0] == dim && "GQA is not supported yet");
        assert(att.ElementCounts[0] >= count && att.ElementCounts[1] >= numHeads);
        assert(column.ElementCounts[0] == dim);
        assert(out.ElementCounts[0] == dim);

        const float scale = 1.0f / std::sqrt((float)headDim);

        // Scores: rotate each cached key at its own window index
        for (int64_t t = 0; t < count; ++t)
        {
            Dequantize(Slice(kCache, 1, t, 1), column);
            ApplyRoPEInPlace(column, numHeads, base, t);
            for (int h = 0; h < numHeads; ++h)
            {
                const int64_t offset = h * headDim;
                float dot = 0.0f;
                for (int64_t c = 0; c < headDim; ++c)
                {
                    dot += q.At(offset + c, 0) * column.At(offset + c, 0);
                }
                att.At(t, h) = dot * scale;
            }
        }

        // Softmax per head
        for (int h = 0; h < numHeads; ++h)
        {
            float maxVal = att.At(0, h);
            for (int64_t t = 1; t < count; ++t)
            {
                if (att.At(t, h) > maxVal)
                {
                    maxVal = att.At(t, h);
                }
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < count; ++t)
            {
                const float e = std::exp(att.At(t, h) - maxVal);
                att.At(t, h) = e;
                sum += e;
            }
            for (int64_t t = 0; t < count; ++t)
            {
                att.At(t, h) /= sum;
            }
        }

        // Weighted V sum
        for (int64_t c = 0; c < dim; ++c)
        {
            out.At(c, 0) = 0.0f;
        }
        for (int64_t t = 0; t < count; ++t)
        {
            Dequantize(Slice(vCache, 1, t, 1), column);
            for (int h = 0; h < numHeads; ++h)
            {
                const int64_t offset = h * headDim;
                const float w = att.At(t, h);
                for (int64_t c = 0; c < headDim; ++c)
                {
                    out.At(offset + c, 0) += w * column.At(offset + c, 0);
                }
            }
        }
    }

} // namespace basicllm
