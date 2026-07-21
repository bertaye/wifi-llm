#!/usr/bin/env python3
"""
Quantize a llama2.c fp32 checkpoint (stories15M.bin) into the project's native
q8 weight file (stories15M-q8.bin).

Output layout (what Model.h calls a "native q8 file"):
  * the 28-byte config header, copied verbatim
  * every matmul weight as q8 blocks: per 32 elements one little-endian f32
    scale followed by 32 int8 quants (36 bytes per block, scale = maxAbs/127)
  * the rms norm vectors kept as f32
  * freq_cis_real/imag dropped (recomputed at runtime)
  * wcls only when the checkpoint has unshared classifier weights (vocab < 0)

This mirrors basicllm::Quantize exactly, so the file loads zero-copy.

Usage:
    python quantize.py                     # stories15M.bin -> stories15M-q8.bin
    python quantize.py in.bin out-q8.bin   # explicit paths
"""

import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = 32  # elements per q8 block, 36 bytes on disk


def quantize_q8(x):
    """f32 array, length divisible by 32 -> q8 block bytes (scale + 32 int8)."""
    blocks = x.reshape(-1, BLOCK).astype(np.float32)
    scales = np.abs(blocks).max(axis=1) / 127.0
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    v = blocks * inv[:, None]
    # round half away from zero, matching C++ lroundf
    quants = np.trunc(v + np.copysign(0.5, v)).astype(np.int8)

    out = np.empty((blocks.shape[0], 4 + BLOCK), dtype=np.uint8)
    out[:, :4] = scales.astype(np.float32).view(np.uint8).reshape(-1, 4)
    out[:, 4:] = quants.view(np.uint8)
    return out.tobytes()


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "stories15M.bin")
    dst = sys.argv[2] if len(sys.argv) > 2 else (
        os.path.splitext(src)[0] + "-q8.bin")

    with open(src, "rb") as f:
        header = f.read(28)
        dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack("<7i", header)
        weights = np.frombuffer(f.read(), dtype=np.float32)
    print(f"{os.path.basename(src)}: dim={dim} hidden={hidden} layers={n_layers} "
          f"heads={n_heads} kv_heads={n_kv} vocab={vocab} seq_len={seq}")

    head_size = dim // n_heads
    kv_dim = n_kv * head_size
    shared_cls = vocab > 0
    vocab = abs(vocab)

    # (element count, quantize?) in the checkpoint's layout-walk order
    sections = [
        ("token_embedding", vocab * dim, True),
        ("rms_att", n_layers * dim, False),
        ("wq", n_layers * dim * dim, True),
        ("wk", n_layers * dim * kv_dim, True),
        ("wv", n_layers * dim * kv_dim, True),
        ("wo", n_layers * dim * dim, True),
        ("rms_ffn", n_layers * dim, False),
        ("w1", n_layers * dim * hidden, True),
        ("w2", n_layers * hidden * dim, True),
        ("w3", n_layers * dim * hidden, True),
        ("rms_final", dim, False),
        ("freq_cis", seq * head_size, None),  # dropped
    ]
    if not shared_cls:
        sections.append(("wcls", vocab * dim, True))

    expected = sum(n for _, n, _ in sections)
    if expected != weights.size:
        sys.exit(f"error: {src} has {weights.size} floats after the header, "
                 f"expected {expected} - not an fp32 llama2.c checkpoint?")

    with open(dst, "wb") as f:
        f.write(header)
        cursor = 0
        for name, count, quant in sections:
            chunk = weights[cursor:cursor + count]
            cursor += count
            if quant is None:
                print(f"  {name:<16} {count:>10,} floats  dropped")
                continue
            if quant:
                if count % BLOCK:
                    sys.exit(f"error: {name} size {count} not divisible by {BLOCK}")
                f.write(quantize_q8(chunk))
                print(f"  {name:<16} {count:>10,} floats  -> q8")
            else:
                f.write(chunk.tobytes())
                print(f"  {name:<16} {count:>10,} floats  kept f32")

    print(f"\nwrote {os.path.getsize(dst):,} bytes -> {dst} "
          f"({os.path.getsize(src):,} bytes fp32, "
          f"{os.path.getsize(src) / os.path.getsize(dst):.2f}x smaller)")


if __name__ == "__main__":
    main()
