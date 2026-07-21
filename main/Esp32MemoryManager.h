#pragma once

// ESP32-side memory bookkeeping: what lives where, and how to reach flash.
// A thin veneer over ESP-IDF so main.cpp can ask "how much room is left" and
// "give me a pointer into flash" without scattering IDF calls around.
//
// How flash bytes become pointers, in one paragraph: the app image's rodata
// (including every EMBED_FILES blob, like tokenizer.bin) is never copied to
// RAM. The 2nd-stage bootloader programs the flash MMU so those segments are
// visible through the cache in the DROM window (0x3F400000+) ; they are the
// "map" segments in the boot log, versus the "load" segments that really go
// to RAM. Reading through such a pointer is a cache hit or a transparent SPI
// flash fill. MapPartition below performs the same trick at runtime for
// flash regions outside the app image.

#include <cstddef>
#include <cstdint>
#include <fmt/core.h>
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"

// tokenizer.bin
extern const uint8_t tokenizer_bin_start[] asm("_binary_tokenizer_bin_start");
extern const uint8_t tokenizer_bin_end[] asm("_binary_tokenizer_bin_end");

class Esp32MemoryManager
{
public:
    struct FlashRegion
    {
        const uint8_t *data = nullptr;
        size_t size = 0;
    };

    // The EMBED_FILES tokenizer blob, already memory-mapped as app rodata
    static FlashRegion EmbeddedTokenizer()
    {
        return {tokenizer_bin_start, static_cast<size_t>(tokenizer_bin_end - tokenizer_bin_start)};
    }

    // Memory-map a whole data partition by label
    static FlashRegion MapPartition(const char *label)
    {
        const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_ANY, ESP_PARTITION_SUBTYPE_ANY, label);
        if (part == nullptr)
        {
            return {};
        }
        const void *mapped = nullptr;
        esp_partition_mmap_handle_t handle;
        if (esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &mapped, &handle) != ESP_OK)
        {
            return {};
        }
        return {static_cast<const uint8_t *>(mapped), part->size};
    }

    // RAM available right now
    static size_t FreeHeap()
    {
        return heap_caps_get_free_size(MALLOC_CAP_8BIT);
    }

    // Biggest single allocation that could succeed right now
    static size_t LargestFreeBlock()
    {
        return heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
    }

    // The lowest FreeHeap has EVER dipped since boot. This means how close we are
    // to running out of RAM
    static size_t WorstEverFreeHeap()
    {
        return heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT);
    }

    static void PrintLayout()
    {
        uint32_t flashBytes = 0;
        esp_flash_get_size(nullptr, &flashBytes);
        fmt::print("flash: {} MiB\n", flashBytes / (1024 * 1024));

        size_t partitionEnd = 0;
        esp_partition_iterator_t it = esp_partition_find(ESP_PARTITION_TYPE_ANY, ESP_PARTITION_SUBTYPE_ANY, nullptr);
        while (it != nullptr)
        {
            const esp_partition_t *p = esp_partition_get(it);
            fmt::print("  {:<10} {}  0x{:06x}  {:>5} KiB\n", p->label,
                       p->type == ESP_PARTITION_TYPE_APP ? "app " : "data",
                       p->address, p->size / 1024);
            if (p->address + p->size > partitionEnd)
            {
                partitionEnd = p->address + p->size;
            }
            it = esp_partition_next(it); // frees the iterator when it returns null
        }
        fmt::print("  unallocated: {} KiB\n", (flashBytes - partitionEnd) / 1024);

        const FlashRegion tok = EmbeddedTokenizer();
        fmt::print("embedded tokenizer: {} KiB, mapped at {}\n",
                   tok.size / 1024, static_cast<const void *>(tok.data));
        fmt::print("heap: free {} KiB, largest block {} KiB\n",
                   FreeHeap() / 1024, LargestFreeBlock() / 1024);
    }
};
