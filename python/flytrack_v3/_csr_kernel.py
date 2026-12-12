"""Lazy-loaded Triton kernel for one-writer-per-entry CSR inference."""

import triton
import triton.language as tl


@triton.jit
def reduce_rows(
    ptr,
    col,
    weight,
    rates,
    output,
    width,
    BLOCK_E: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
    start = tl.load(ptr + row)
    stop = tl.load(ptr + row + 1)
    acc = tl.zeros((BLOCK_E, BLOCK_B), dtype=tl.float32)
    for src in range(start, stop, BLOCK_E):
        edges = src + tl.arange(0, BLOCK_E)
        valid = edges < stop
        w = tl.load(weight + edges, mask=valid, other=0.0)
        j = tl.load(col + edges, mask=valid, other=0)
        x = tl.load(
            rates + (j[:, None] * width + batch[None, :]),
            mask=valid[:, None] & (batch[None, :] < width),
            other=0.0,
        )
        acc = acc + w[:, None] * x
    total = tl.sum(acc, axis=0)
    tl.store(output + row * width + batch, total, mask=batch < width)
