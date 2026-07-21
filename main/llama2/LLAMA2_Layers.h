#pragma once
#include <stdint.h>

// The wire protocol between the weight host (ModelHost.cpp on the PC) and the
// streaming client (the ESP32, later). Both sides include this header.
//
//   1. The client listens on port 9000; the host connects out and immediately
//      sends the checkpoint's 28-byte config header (Model.h's ModelConfig,
//      seven int32s) as its greeting.
//   2. The client sends TensorRequests; the host answers each one with the
//      bytes of the requested view, packed in logical order.
//
// A request names a base tensor and applies 0..2 slices to it (0 = the
// whole tensor), each with
// the exact semantics of basicllm::Slice(X, dim, start, length): keep
// elements [start, start+length) along dim. Two slices apply in order, i.e.
// inner call first: Slice(Slice(wq, 2, layer, 1), 1, row0, nRows) goes on
// the wire as s[0] = {2, layer, 1}, s[1] = {1, row0, nRows}.
//
// There is no length field in either direction; both sides derive the
// response size from the view's element counts c0,c1,c2:
//     bytes = rowBytes(c0) * c1 * c2
// where rowBytes(c0) is c0/32*36 for q8 tensors (32 int8 quants + 1 float
// scale per block) and c0*4 for f32. Slicing dim 0 of a q8 tensor must stay
// on 32-element block boundaries, exactly like the op. The slices must
// leave a contiguous byte run (cutting dim 0 while keeping several rows is
// the caller's bug: the host sends views verbatim, it does not gather).
// Everything on the wire is little-endian.

// The checkpoint's 28-byte config header (llama2.c layout). Also the greeting
// ModelHost sends when it connects.
struct ModelConfig
{
    int32_t dim;        // transformer dimension
    int32_t hidden_dim; // for ffn layers
    int32_t n_layers;   // number of layers
    int32_t n_heads;    // number of query heads
    int32_t n_kv_heads; // key/value heads (< n_heads means multiquery)
    int32_t vocab_size; // negative means unshared classifier weights
    int32_t seq_len;    // max sequence length
};
static_assert(sizeof(ModelConfig) == 28, "the config header is seven int32s");

// Values are positional: the checkpoint's layout-walk order, the same order
// ModelHost's cursor walk and Model.h's loader traverse the file. Shapes are
// (count0, count1, count2) with dim 0 contiguous.
enum TensorId : uint8_t {
    TokenEmbedding,   // (dim, vocab, 1)          q8
    RmsAtt,           // (dim, n_layers, 1)       f32
    Wq,               // (dim, dim, n_layers)     q8
    Wk,               // (dim, kv_dim, n_layers)  q8
    Wv,               // (dim, kv_dim, n_layers)  q8
    Wo,               // (dim, dim, n_layers)     q8
    RmsFfn,           // (dim, n_layers, 1)       f32
    W1,               // (dim, hidden, n_layers)  q8
    W2,               // (hidden, dim, n_layers)  q8
    W3,               // (dim, hidden, n_layers)  q8
    RmsFinal,         // (dim, 1, 1)              f32
    TensorIdCount
};

// Log-line names, indexed by TensorId; match Model.h's member names
constexpr const char* TensorNames[TensorIdCount] = {
    "token_embedding", "rms_att", "wq", "wk", "wv", "wo",
    "rms_ffn", "w1", "w2", "w3", "rms_final",
};

#pragma pack(push, 1)   // exact wire bytes on gcc, clang and msvc alike
struct TensorRequest {
    uint8_t tensor;    // TensorId
    uint8_t nSlices;   // 0..2 (0 = whole tensor)
    struct {
        uint8_t dim;
        int32_t start, length;   // element units, basicllm::Slice semantics
    } s[2];
};
#pragma pack(pop)
static_assert(sizeof(TensorRequest) == 20, "wire format is packed");
