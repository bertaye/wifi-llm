#ifndef MMAPTOKENIZER_H
#define MMAPTOKENIZER_H
#include <string>
#include <cstdint>
#include <cstring>
#include <cstdio>

// Decode-only counterpart to Tokenizer.h for RAM-poor targets. Reads the same
// llama2.c `tokenizer.bin` image, but straight out of a memory-mapped buffer
// (e.g. an EMBED_FILES blob sitting in flash .rodata) instead of parsing it
// into vocab strings and a lookup map ; which would cost >1 MiB of heap at
// vocab 32000. The binary layout (written by llama2.c's tokenizer.py) is:
//   [int32]              maxTokenLength           - longest token in bytes
//   repeated vocabSize times, one record per token id:
//     [float32]          score                    - BPE merge score (unused here)
//     [int32]            length                   - token byte length
//     [byte * length]    bytes                    - token text (not null-terminated)
// Decode walks the records from the top, so it is linear in the token id ;
// one pass over a few hundred KiB of cached flash, nothing next to a
// forward pass. Encode stays on the PC side (Tokenizer.h): it needs the
// in-RAM lookup map this class exists to avoid.
class MMapTokenizer
{
public:
    // The first three vocab entries are the special tokens <unk>, <s>, </s>.
    static constexpr int BosToken = 1; // <s>  beginning of sequence
    static constexpr int EosToken = 2; // </s> end of sequence

    MMapTokenizer(const uint8_t *begin, const uint8_t *end)
        : begin(begin), end(end)
    {
    }

    // Convert a single token id back into its text piece.
    // prevToken is needed to strip the leading space sentencepiece adds after BOS.
    std::string Decode(int prevToken, int token) const
    {
        const uint8_t *p = begin + sizeof(int32_t); // skip maxTokenLength
        int32_t length = 0;
        for (int i = 0; i < token; ++i)
        {
            std::memcpy(&length, p + sizeof(float), sizeof(length));
            p += sizeof(float) + sizeof(int32_t) + length;
            if (p + sizeof(float) + sizeof(int32_t) > end)
            {
                return "<id " + std::to_string(token) + "?>"; // id past the embedded vocab
            }
        }
        std::memcpy(&length, p + sizeof(float), sizeof(length));
        std::string piece(reinterpret_cast<const char *>(p) + sizeof(float) + sizeof(int32_t), length);

        // sentencepiece prepends a space to the first real token; drop it after BOS.
        if (prevToken == BosToken && !piece.empty() && piece[0] == ' ')
        {
            piece.erase(0, 1);
        }

        // Raw byte tokens are stored as the literal text "<0xNN>"; emit the byte itself.
        unsigned int byteValue;
        if (std::sscanf(piece.c_str(), "<0x%02X>", &byteValue) == 1)
        {
            return std::string(1, static_cast<char>(byteValue));
        }

        return piece;
    }

private:
    const uint8_t *begin;
    const uint8_t *end;
};

#endif // MMAPTOKENIZER_H
