"""Inference-only CSR sum over fixed-capacity actor columns."""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _bag_sum(Indices, Weight, Offsets, Coefficients, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    start = tl.load(Offsets + row)
    stop = tl.load(Offsets + row + 1)
    acc = tl.full((BLOCK,), 0., tl.float32)
    # Keep CSR order and reduce in FP32. Repeated offsets write exact zeros,
    # without touching the unused tail of either term buffer.
    for i in range(start, stop):
        index = tl.load(Indices + i)
        value = tl.load(Weight + index * D + d, d < D, 0.).to(tl.float32)
        if Coefficients is not None:
            # The host slab is FP32. Match the eager cast before pooling.
            scale = tl.load(Coefficients + i).to(Weight.dtype.element_ty).to(tl.float32)
            value = value * scale
        acc += value
    tl.store(Out + row * D + d, acc, d < D)


def embedding_bag(
    indices: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None, *, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum CSR rows including a terminal offset, which may be below term capacity."""
    rows, width = offsets.numel() - 1, weight.shape[1]
    if out is None:
        out = weight.new_empty((rows, width))
    elif out.shape != (rows, width) or out.device != weight.device or out.dtype != weight.dtype or not out.is_contiguous():
        raise ValueError("Incompatible embedding_bag output buffer")
    if out.numel():
        _bag_sum[(rows,)](
            indices.contiguous(), weight.contiguous(), offsets.contiguous(),
            None if per_sample_weights is None else per_sample_weights.contiguous(),
            out, width, triton.next_power_of_2(width), num_warps=1 if width <= 256 else 4,
        )
    return out
