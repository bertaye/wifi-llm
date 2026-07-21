// ModelHost: loads the model with the same C++ that runs it (Model.h) and
// serves weight slices to the ESP32. One step per request: take the
// TensorRequest, apply Slice, send the view's bytes. Linux/Windows,
// sockets via kissnet.
//
// Build: g++ -std=c++17 -O2 -Imain -Imain/tensor -Imain/llama2 host/ModelHost.cpp -o ModelHost
// Run:   ./ModelHost <client-ip> [model.bin]
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifndef _WIN32
#include <csignal> // kissnet leaves SIGPIPE alone; a dropped client must not kill us
#endif

#include "kissnet.hpp"
#include "llama2/LLAMA2_Layers.h"
#include "llama2/Model.h"

static constexpr kissnet::port_t Port = 9000;

// TensorIdTensorMap value: an entry carries one pointer per weight format
// and exactly one is set
struct TensorEntry
{
    const basicllm::Q8Tensor *q8;
    const basicllm::FloatTensor *f32;
};

static bool SendAll(kissnet::tcp_socket &sock, const uint8_t *p, size_t n)
{
    while (n > 0)
    {
        auto [sent, status] = sock.send(reinterpret_cast<const std::byte *>(p), n);
        if (!status || sent == 0)
        {
            return false;
        }
        p += sent;
        n -= sent;
    }
    return true;
}

static bool RecvExact(kissnet::tcp_socket &sock, void *dst, size_t n)
{
    auto *p = reinterpret_cast<std::byte *>(dst);
    while (n > 0)
    {
        auto [got, status] = sock.recv(p, n);
        if (!status || got == 0)
        {
            return false;
        }
        p += got;
        n -= got;
    }
    return true;
}

// Apply the request's slices, basicllm::Slice semantics
static basicllm::Q8Tensor ApplySlices(basicllm::Q8Tensor v, const TensorRequest &q)
{
    for (int i = 0; i < q.nSlices; ++i)
    {
        v = basicllm::Slice(v, q.s[i].dim, q.s[i].start, q.s[i].length);
    }
    return v;
}

static basicllm::FloatTensor ApplySlices(basicllm::FloatTensor v, const TensorRequest &q)
{
    for (int i = 0; i < q.nSlices; ++i)
    {
        v = basicllm::Slice(v, q.s[i].dim, q.s[i].start, q.s[i].length);
    }
    return v;
}

// A view's byte run; points into model-owned memory, so it outlives the view
struct ViewBytes
{
    const uint8_t *data;
    size_t size;
};

static ViewBytes ResolveView(const TensorEntry &tensor, const TensorRequest &q)
{
    if (tensor.q8 != nullptr)
    {
        const basicllm::Q8Tensor v = ApplySlices(*tensor.q8, q);
        return {v.Data, v.TotalBytes()};
    }
    const basicllm::FloatTensor v = ApplySlices(*tensor.f32, q);
    return {v.Data, v.TotalBytes()};
}

// One session: greet with the 28-byte config, then answer requests until the
// client disconnects or breaks protocol (closing the socket is the only
// error signal ; responses carry no framing).
static void Serve(kissnet::tcp_socket &sock, const Model &model)
{
    const auto &c = model.Config();
    if (!SendAll(sock, reinterpret_cast<const uint8_t *>(&c), sizeof c))
    {
        return;
    }

    const auto &w = model.Weights();
    const std::array<TensorEntry, TensorIdCount> TensorIdTensorMap =
        {{
            {&w.token_embedding_table, nullptr}, // TokenEmbedding
            {nullptr, &w.rms_att_weight},        // RmsAtt
            {&w.wq, nullptr},                    // Wq
            {&w.wk, nullptr},                    // Wk
            {&w.wv, nullptr},                    // Wv
            {&w.wo, nullptr},                    // Wo
            {nullptr, &w.rms_ffn_weight},        // RmsFfn
            {&w.w1, nullptr},                    // W1
            {&w.w2, nullptr},                    // W2
            {&w.w3, nullptr},                    // W3
            {nullptr, &w.rms_final_weight},      // RmsFinal
        }};

    size_t served = 0;
    TensorRequest q;
    while (RecvExact(sock, &q, sizeof q))
    {
        if (q.tensor >= TensorIdCount || q.nSlices > 2)
        {
            printf("bad request (tensor %d, nSlices %d), closing\n", q.tensor, q.nSlices);
            return;
        }

        const ViewBytes view = ResolveView(TensorIdTensorMap[q.tensor], q);
        if (!SendAll(sock, view.data, view.size))
        {
            printf("client dropped mid-send\n");
            return;
        }
        if (++served % 500 == 0)
        {
            printf("%zu requests served\n", served);
        }
    }
    printf("client closed the connection after %zu requests\n", served);
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: ModelHost <client-ip> [model.bin]\n");
        return 1;
    }
    const char *clientIp = argv[1];
    const char *modelPath = argc > 2 ? argv[2] : "models/stories15M-q8.bin";

    Model model(modelPath, "models/tokenizer.bin"); // tokenizer optional, unused here
    const auto &c = model.Config();
    printf("config: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d\n",
           c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len);

#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif
    try
    {
        kissnet::tcp_socket sock(kissnet::endpoint(clientIp, Port));
        if (!sock.connect())
        {
            throw std::runtime_error("refused");
        }
        sock.set_tcp_no_delay(); // Nagle holds each response's tail segment against delayed ACKs
        printf("connected to %s:%d, serving %s\n", clientIp, Port, modelPath);
        Serve(sock, model);
    }
    catch (const std::exception &e) // kissnet throws when nothing listens
    {
        fprintf(stderr, "connect to %s:%d failed (%s) ; is the client up?\n", clientIp, Port, e.what());
        return 1;
    }
    return 0;
}
