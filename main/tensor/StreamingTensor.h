#pragma once

// StreamingTensor: a weight that lives on ModelHost. A handle knows its
// TensorId, its shape, and which dim Download(i) slices. Bytes land in ONE
// buffer shared by every handle; Downloads return views over it.
//
// THE ONE LAW: a view is valid only until the next Download or Recv.
// Consume each weight before fetching the next.
//
// Use Download alone, or pipeline: Request everything upfront, then Recv
// in the same order. The wire has no framing; order is the contract.
//
// Wire protocol: LLAMA2_Layers.h. BSD sockets, so this also builds on Linux.

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#ifdef ESP_PLATFORM
#include "lwip/sockets.h"
#else
#include <sys/socket.h>
#endif

#include "LLAMA2_Layers.h"
#include "Tensor.h"

// The static half every handle shares: the connection to ModelHost, the one
// buffer all views point into, and exact-count send/recv (which
// StreamingModel also uses to read the 28-byte config greeting).
class StreamingTensorBase
{
public:
    // Call once after ModelHost connected, before any Download. Reconnects
    // reuse the buffer: it is allocated on the first call and never freed.
    static bool Init(int connectedSocket, size_t bufferSize)
    {
        Socket = connectedSocket;
        if (Buffer == nullptr)
        {
            Buffer = static_cast<uint8_t *>(malloc(bufferSize));
            Capacity = bufferSize;
        }
        assert(bufferSize <= Capacity && "buffer cannot grow after the first Init");
        return Buffer != nullptr;
    }

    static size_t BufferCapacity()
    {
        return Capacity;
    }

    // Profiling: wire time, bytes and request count, accumulated across
    // Downloads. The caller zeroes them per token.
    inline static int64_t DownloadMicros = 0;
    inline static int64_t DownloadBytes = 0;
    inline static int64_t DownloadCount = 0;

    // Monotonic microseconds; std::chrono so the PC test build works too.
    static int64_t NowMicros()
    {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    static bool SendAll(const void *src, size_t n)
    {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        while (n > 0)
        {
            ssize_t sent = send(Socket, p, n, 0);
            if (sent <= 0)
            {
                return false;
            }
            p += sent;
            n -= sent;
        }
        return true;
    }

    static bool RecvExact(void *dst, size_t n)
    {
        uint8_t *p = static_cast<uint8_t *>(dst);
        while (n > 0)
        {
            ssize_t got = recv(Socket, p, n, 0);
            if (got <= 0)
            {
                return false;
            }
            p += got;
            n -= got;
        }
        return true;
    }

    // Between Begin and Flush requests queue up and leave in one send
    static void BeginRequestBatch()
    {
        PendingCount = 0;
        Batching = true;
    }

    static void FlushRequestBatch()
    {
        Batching = false;
        if (PendingCount == 0)
        {
            return;
        }
        const int64_t t0 = NowMicros();
        bool ok = SendAll(Pending, PendingCount * sizeof(TensorRequest));
        DownloadMicros += NowMicros() - t0;
        assert(ok && "lost the ModelHost connection");
        PendingCount = 0;
    }

protected:
    static constexpr int MaxPendingRequests = 128;

    inline static int Socket = -1;
    inline static uint8_t *Buffer = nullptr;
    inline static size_t Capacity = 0;
    inline static TensorRequest Pending[MaxPendingRequests] = {};
    inline static int PendingCount = 0;
    inline static bool Batching = false;
};

// Per-weight identity, shape and request plumbing shared by both handles
class StreamingTensorHandle : public StreamingTensorBase
{
public:
    StreamingTensorHandle(TensorId id, int sliceDim, int64_t count0, int64_t count1 = 1, int64_t count2 = 1)
        : Id(id), SliceDim(sliceDim), Counts{count0, count1, count2}
    {
    }

    int64_t Count(int d) const
    {
        return Counts[d];
    }

    // Send half of a pipelined download; drain later with a matching Recv
    void Request(TensorRequest q)
    {
        SendRequest(q);
    }

    void Request()
    {
        SendRequest(WholeRequest());
    }

    void Request(int32_t i)
    {
        SendRequest(SliceRequest(i));
    }

protected:
    static TensorRequest WholeRequest()
    {
        TensorRequest q = {};
        q.nSlices = 0;
        return q;
    }

    TensorRequest SliceRequest(int32_t i) const
    {
        TensorRequest q = {};
        q.nSlices = 1;
        q.s[0] = {static_cast<uint8_t>(SliceDim), i, 1};
        return q;
    }

    // The counts with the request's slices applied
    void ResolveCounts(const TensorRequest &q, int64_t c[3]) const
    {
        assert(q.nSlices <= 2);
        for (int i = 0; i < 3; ++i)
        {
            c[i] = Counts[i];
        }
        for (int i = 0; i < q.nSlices; ++i)
        {
            assert(q.s[i].dim < 3);
            c[q.s[i].dim] = q.s[i].length;
        }
    }

    // Stamp the id, then queue or send
    void SendRequest(TensorRequest q)
    {
        q.tensor = static_cast<uint8_t>(Id);
        assert(q.nSlices <= 2);
        ++DownloadCount;
        if (Batching)
        {
            assert(PendingCount < MaxPendingRequests && "request batch overflow");
            Pending[PendingCount] = q;
            ++PendingCount;
            return;
        }
        const int64_t t0 = NowMicros();
        bool ok = SendAll(&q, sizeof q);
        DownloadMicros += NowMicros() - t0;
        assert(ok && "lost the ModelHost connection");
    }

    // Pull the next payload bytes into the shared buffer
    void ReceivePayload(size_t bytes)
    {
        assert(bytes <= Capacity && "fetch larger than the buffer");
        const int64_t t0 = NowMicros();
        bool ok = RecvExact(Buffer, bytes);
        DownloadMicros += NowMicros() - t0;
        DownloadBytes += static_cast<int64_t>(bytes);
        assert(ok && "lost the ModelHost connection");
    }

    TensorId Id;
    int SliceDim;
    int64_t Counts[3];
};

// A streamed q8 weight, the default
class StreamingTensor : public StreamingTensorHandle
{
public:
    using StreamingTensorHandle::StreamingTensorHandle;

    basicllm::Q8Tensor Download()
    {
        return Download(WholeRequest());
    }

    basicllm::Q8Tensor Download(int32_t i)
    {
        return Download(SliceRequest(i));
    }

    basicllm::Q8Tensor Download(TensorRequest q)
    {
        int64_t c[3];
        ResolveCounts(q, c);
        basicllm::Q8Tensor v = basicllm::Q8Tensor::View(c[0], c[1], c[2], 1, Buffer);
        SendRequest(q);
        ReceivePayload(v.TotalBytes());
        return v;
    }

    // The next n whole rows of the pending response
    basicllm::Q8Tensor RecvRows(int64_t n)
    {
        basicllm::Q8Tensor v = basicllm::Q8Tensor::View(Counts[0], n, 1, 1, Buffer);
        ReceivePayload(v.TotalBytes());
        return v;
    }

    // One slice-dim cut of a pending Request(i)
    basicllm::Q8Tensor RecvSlice()
    {
        int64_t c[3] = {Counts[0], Counts[1], Counts[2]};
        c[SliceDim] = 1; // any Request(i) response: one cut along SliceDim
        basicllm::Q8Tensor v = basicllm::Q8Tensor::View(c[0], c[1], c[2], 1, Buffer);
        ReceivePayload(v.TotalBytes());
        return v;
    }
};

// A streamed f32 weight; the rms norm vectors stay float on the wire.
class StreamingFloatTensor : public StreamingTensorHandle
{
public:
    using StreamingTensorHandle::StreamingTensorHandle;

    basicllm::FloatTensor Download()
    {
        return Download(WholeRequest());
    }

    basicllm::FloatTensor Download(int32_t i)
    {
        return Download(SliceRequest(i));
    }

    basicllm::FloatTensor Download(TensorRequest q)
    {
        int64_t c[3];
        ResolveCounts(q, c);
        basicllm::FloatTensor v = basicllm::FloatTensor::View(c[0], c[1], c[2], 1, Buffer);
        SendRequest(q);
        ReceivePayload(v.TotalBytes());
        return v;
    }

    // The whole tensor of a pending Request()
    basicllm::FloatTensor Recv()
    {
        int64_t c[3];
        ResolveCounts(WholeRequest(), c);
        basicllm::FloatTensor v = basicllm::FloatTensor::View(c[0], c[1], c[2], 1, Buffer);
        ReceivePayload(v.TotalBytes());
        return v;
    }

    // One slice-dim cut of a pending Request(i)
    basicllm::FloatTensor RecvSlice()
    {
        int64_t c[3] = {Counts[0], Counts[1], Counts[2]};
        c[SliceDim] = 1; // any Request(i) response: one cut along SliceDim
        basicllm::FloatTensor v = basicllm::FloatTensor::View(c[0], c[1], c[2], 1, Buffer);
        ReceivePayload(v.TotalBytes());
        return v;
    }
};
