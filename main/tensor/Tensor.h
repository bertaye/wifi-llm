#pragma once

#include <cassert>
#include <cstdint>
#include <cstdlib>

namespace basicllm
{

    constexpr int MaxDims = 4;

    // Q8 block layout: one float scale followed by 32 int8 quants, 36 bytes.
    constexpr int64_t Q8BlockElements = 32;
    constexpr int64_t Q8BlockBytes = 36;

    // F32 tensor for activations, norms, caches and logits.
    // Dim 0 is the innermost contiguous axis.
    struct FloatTensor
    {
        int64_t ElementCounts[MaxDims] = {1, 1, 1, 1};
        size_t ByteStrides[MaxDims] = {0, 0, 0, 0};
        uint8_t *Data = nullptr;
        int *RefCount = nullptr;
        // What malloc returned. Ops like Slice move Data into the middle of the
        // block, so the last owner must free THIS pointer, never Data.
        uint8_t *AllocationBase = nullptr;

        FloatTensor() = default;

        explicit FloatTensor(int64_t count0, int64_t count1 = 1, int64_t count2 = 1, int64_t count3 = 1)
        {
            SetShape(count0, count1, count2, count3);
            Data = static_cast<uint8_t *>(std::malloc(TotalBytes()));
            RefCount = new int(1);
            AllocationBase = Data;
        }

        static FloatTensor View(int64_t count0, int64_t count1, int64_t count2, int64_t count3, uint8_t *dataPtr)
        {
            FloatTensor t;
            t.SetShape(count0, count1, count2, count3);
            t.Data = dataPtr;
            return t;
        }

        FloatTensor(const FloatTensor &other)
        {
            CopyFieldsFrom(other);
            if (RefCount)
            {
                ++*RefCount;
            }
        }

        FloatTensor &operator=(const FloatTensor &other)
        {
            if (this == &other)
            {
                return *this;
            }
            if (other.RefCount)
            {
                ++*other.RefCount;
            }
            Release();
            CopyFieldsFrom(other);
            return *this;
        }

        FloatTensor(FloatTensor &&other) noexcept
        {
            CopyFieldsFrom(other);
            other.Detach();
        }

        FloatTensor &operator=(FloatTensor &&other) noexcept
        {
            if (this == &other)
            {
                return *this;
            }
            Release();
            CopyFieldsFrom(other);
            other.Detach();
            return *this;
        }

        ~FloatTensor()
        {
            Release();
        }

        int64_t TotalElements() const
        {
            return ElementCounts[0] * ElementCounts[1] * ElementCounts[2] * ElementCounts[3];
        }

        size_t TotalBytes() const
        {
            return static_cast<size_t>(TotalElements()) * sizeof(float);
        }

        float &At(int64_t i0, int64_t i1 = 0, int64_t i2 = 0, int64_t i3 = 0)
        {
            assert(Data);
            return *reinterpret_cast<float *>(Data + i0 * ByteStrides[0] + i1 * ByteStrides[1] + i2 * ByteStrides[2] + i3 * ByteStrides[3]);
        }

        float At(int64_t i0, int64_t i1 = 0, int64_t i2 = 0, int64_t i3 = 0) const
        {
            assert(Data);
            return *reinterpret_cast<const float *>(Data + i0 * ByteStrides[0] + i1 * ByteStrides[1] + i2 * ByteStrides[2] + i3 * ByteStrides[3]);
        }

        bool IsContiguous() const
        {
            return ByteStrides[0] == sizeof(float) && ByteStrides[1] == ByteStrides[0] * static_cast<size_t>(ElementCounts[0]) && ByteStrides[2] == ByteStrides[1] * static_cast<size_t>(ElementCounts[1]) && ByteStrides[3] == ByteStrides[2] * static_cast<size_t>(ElementCounts[2]);
        }

    private:
        void SetShape(int64_t count0, int64_t count1, int64_t count2, int64_t count3)
        {
            ElementCounts[0] = count0;
            ElementCounts[1] = count1;
            ElementCounts[2] = count2;
            ElementCounts[3] = count3;
            ByteStrides[0] = sizeof(float);
            ByteStrides[1] = ByteStrides[0] * count0;
            ByteStrides[2] = ByteStrides[1] * count1;
            ByteStrides[3] = ByteStrides[2] * count2;
        }

        void CopyFieldsFrom(const FloatTensor &other)
        {
            for (int i = 0; i < MaxDims; ++i)
            {
                ElementCounts[i] = other.ElementCounts[i];
                ByteStrides[i] = other.ByteStrides[i];
            }
            Data = other.Data;
            RefCount = other.RefCount;
            AllocationBase = other.AllocationBase;
        }

        void Release()
        {
            if (RefCount && --*RefCount == 0)
            {
                std::free(AllocationBase);
                delete RefCount;
            }
        }

        void Detach()
        {
            Data = nullptr;
            RefCount = nullptr;
            AllocationBase = nullptr;
        }
    };

    // The default tensor: q8 blocks, used for every weight. Dim 0 is stored as
    // count0/32 blocks of 36 bytes; ByteStrides[0] is bytes per block.
    struct Q8Tensor
    {
        int64_t ElementCounts[MaxDims] = {1, 1, 1, 1};
        size_t ByteStrides[MaxDims] = {0, 0, 0, 0};
        uint8_t *Data = nullptr;
        int *RefCount = nullptr;
        uint8_t *AllocationBase = nullptr;

        Q8Tensor() = default;

        explicit Q8Tensor(int64_t count0, int64_t count1 = 1, int64_t count2 = 1, int64_t count3 = 1)
        {
            SetShape(count0, count1, count2, count3);
            Data = static_cast<uint8_t *>(std::malloc(TotalBytes()));
            RefCount = new int(1);
            AllocationBase = Data;
        }

        static Q8Tensor View(int64_t count0, int64_t count1, int64_t count2, int64_t count3, uint8_t *dataPtr)
        {
            Q8Tensor t;
            t.SetShape(count0, count1, count2, count3);
            t.Data = dataPtr;
            return t;
        }

        Q8Tensor(const Q8Tensor &other)
        {
            CopyFieldsFrom(other);
            if (RefCount)
            {
                ++*RefCount;
            }
        }

        Q8Tensor &operator=(const Q8Tensor &other)
        {
            if (this == &other)
            {
                return *this;
            }
            if (other.RefCount)
            {
                ++*other.RefCount;
            }
            Release();
            CopyFieldsFrom(other);
            return *this;
        }

        Q8Tensor(Q8Tensor &&other) noexcept
        {
            CopyFieldsFrom(other);
            other.Detach();
        }

        Q8Tensor &operator=(Q8Tensor &&other) noexcept
        {
            if (this == &other)
            {
                return *this;
            }
            Release();
            CopyFieldsFrom(other);
            other.Detach();
            return *this;
        }

        ~Q8Tensor()
        {
            Release();
        }

        int64_t TotalElements() const
        {
            return ElementCounts[0] * ElementCounts[1] * ElementCounts[2] * ElementCounts[3];
        }

        size_t RowBytes() const
        {
            return static_cast<size_t>(ElementCounts[0] / Q8BlockElements * Q8BlockBytes);
        }

        size_t TotalBytes() const
        {
            return RowBytes() * ElementCounts[1] * ElementCounts[2] * ElementCounts[3];
        }

        // Start of the block run holding one dim 0 row.
        uint8_t *RowData(int64_t i1, int64_t i2 = 0, int64_t i3 = 0)
        {
            assert(Data);
            return Data + i1 * ByteStrides[1] + i2 * ByteStrides[2] + i3 * ByteStrides[3];
        }

        const uint8_t *RowData(int64_t i1, int64_t i2 = 0, int64_t i3 = 0) const
        {
            assert(Data);
            return Data + i1 * ByteStrides[1] + i2 * ByteStrides[2] + i3 * ByteStrides[3];
        }

    private:
        void SetShape(int64_t count0, int64_t count1, int64_t count2, int64_t count3)
        {
            assert(count0 % Q8BlockElements == 0 && "q8 dim 0 must divide by the block size");
            ElementCounts[0] = count0;
            ElementCounts[1] = count1;
            ElementCounts[2] = count2;
            ElementCounts[3] = count3;
            ByteStrides[0] = Q8BlockBytes;
            ByteStrides[1] = static_cast<size_t>(count0 / Q8BlockElements) * Q8BlockBytes;
            ByteStrides[2] = ByteStrides[1] * count1;
            ByteStrides[3] = ByteStrides[2] * count2;
        }

        void CopyFieldsFrom(const Q8Tensor &other)
        {
            for (int i = 0; i < MaxDims; ++i)
            {
                ElementCounts[i] = other.ElementCounts[i];
                ByteStrides[i] = other.ByteStrides[i];
            }
            Data = other.Data;
            RefCount = other.RefCount;
            AllocationBase = other.AllocationBase;
        }

        void Release()
        {
            if (RefCount && --*RefCount == 0)
            {
                std::free(AllocationBase);
                delete RefCount;
            }
        }

        void Detach()
        {
            Data = nullptr;
            RefCount = nullptr;
            AllocationBase = nullptr;
        }
    };

} // namespace basicllm
