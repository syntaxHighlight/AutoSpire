"""Learner residual stream and per-logical-batch asymmetric PCGrad on CUDA."""

from __future__ import annotations

from itertools import accumulate
from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from .torch_device import to_device


@triton.jit
def _add_norm(
    X, Branch, Weight, Residual, Norm, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    idx = row[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + idx, mask, 0.).to(tl.float32)
    x += tl.load(Branch + idx, mask, 0.).to(tl.float32)
    tl.store(Residual + idx, x, mask)
    scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
    w = tl.load(Weight + col, col < D, 0.).to(tl.float32)
    tl.store(Norm + idx, x * scale[:, None] * w[None, :], mask)


@triton.jit
def _add_norm_bwd(
    Residual, Weight, DR, DN, DX, DB, DW, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    w = tl.load(Weight + col, col < D, 0.).to(tl.float32)
    # Keep one accumulator per lane across tiles. Only the final reduction
    # crosses warps, and the workspace is independent of long sequence lengths.
    dw = tl.full((ROWS, BLOCK), 0., tl.float32)
    for first in range(tl.program_id(0) * ROWS, N, tl.num_programs(0) * ROWS):
        row = first + tl.arange(0, ROWS)
        idx = row[:, None] * D + col[None, :]
        mask = (row[:, None] < N) & (col[None, :] < D)
        x = tl.load(Residual + idx, mask, 0.)
        scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
        y = x * scale[:, None]
        grad = tl.load(DN + idx, mask, 0.).to(tl.float32)
        weighted = grad * w[None, :]
        dot = tl.sum(weighted * y, axis=1) / D
        dx = tl.load(DR + idx, mask, 0.) + scale[:, None] * (weighted - y * dot[:, None])
        tl.store(DX + idx, dx, mask)
        tl.store(DB + idx, dx, mask)
        dw += grad * y
    tl.store(DW + tl.program_id(0) * D + col, tl.sum(dw, axis=0), col < D)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, branch, weight, eps):
        residual = torch.empty_like(x, dtype=torch.float32)
        norm = torch.empty_like(x, dtype=torch.bfloat16)
        n, width = x.shape
        block = triton.next_power_of_2(width)
        rows = max(1, min(16, 512 // block))
        if n:
            _add_norm[(triton.cdiv(n, rows),)](
                x, branch, weight, residual, norm, eps, n, width, block, rows, num_warps=2,
            )
        ctx.save_for_backward(residual, weight)
        ctx.tile = block, rows
        ctx.branch_dtype = branch.dtype
        ctx.eps = eps
        return residual, norm

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        dr, dn = grad_outputs
        residual, weight = ctx.saved_tensors
        n, width = residual.shape
        block, rows = ctx.tile
        programs = min(triton.cdiv(n, rows), 256)
        dx = torch.empty_like(residual)
        db = torch.empty_like(residual, dtype=ctx.branch_dtype)
        dw = residual.new_empty((programs, width))
        if n:
            _add_norm_bwd[(programs,)](
                residual, weight, dr.contiguous(), dn.contiguous(), dx, db, dw, ctx.eps, n, width, block, rows, num_warps=2,
            )
        return dx, db, dw.sum(0), None


def residual_norm(
    x: torch.Tensor, branch: torch.Tensor, layer: torch.nn.RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the FP32 sum for the skip connection, emitting BF16 only for the projection."""
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    return _ResidualNorm.apply(x.contiguous(), branch.contiguous(), layer.weight, eps)


@triton.jit
def _pcgrad_tiles(Pol, Diff, Starts, Parts, Coeff, Result, BLOCK: tl.constexpr):
    group = tl.program_id(1)
    tile = tl.program_id(0)
    tiles = tl.num_programs(0)
    idx = tl.load(Starts + group) + tile * BLOCK + tl.arange(0, BLOCK)
    mask = idx < tl.load(Starts + group + 1)
    pol = tl.load(Pol + idx, mask, 0.).to(tl.float32)
    diff = tl.load(Diff + idx, mask, 0.).to(tl.float32)
    slot = Parts + group * 3 * tiles + tile
    if Coeff is None:
        tl.store(slot, tl.sum(pol * pol, axis=0))
        tl.store(slot + tiles, tl.sum(diff * diff, axis=0))
        tl.store(slot + 2 * tiles, tl.sum(pol * diff, axis=0))
    else:
        projected = diff - tl.load(Coeff + group * 2) * pol
        if Result is None:
            # Compute this norm explicitly. Subtracting squared norms is ill-conditioned
            # when the auxiliary gradient is nearly antiparallel to the policy gradient.
            tl.store(slot, tl.sum(projected * projected, axis=0))
        else:
            effective = projected * tl.load(Coeff + group * 2 + 1)
            tl.store(Result + idx, pol + effective, mask)


@triton.jit
def _pcgrad_group(Parts, Coeff, Reports, Cap, Tiles, BLOCK: tl.constexpr, PROJECTED: tl.constexpr):
    group = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    base = Parts + group * 3 * Tiles + tile
    norm_sq = tl.sum(tl.load(base, tile < Tiles, 0.), axis=0)
    report = Reports + group * 5
    if not PROJECTED:
        pol = tl.sqrt(norm_sq)
        diff = tl.sqrt(tl.sum(tl.load(base + Tiles, tile < Tiles, 0.), axis=0))
        dot = tl.sum(tl.load(base + 2 * Tiles, tile < Tiles, 0.), axis=0)
        both = (pol > 1.e-8) & (diff > 1.e-8)
        conflict = both & (dot < 0.)
        tl.store(Coeff + group * 2, tl.where(conflict, dot / (norm_sq + 1.e-12), 0.))
        tl.store(Coeff + group * 2 + 1, pol)
        tl.store(report, tl.where(both, dot / (pol * diff + 1.e-12), 0.))
        tl.store(report + 1, conflict.to(tl.float32))
        tl.store(report + 2, tl.where(both, diff / (pol + 1.e-12), 0.))
        tl.store(report + 4, both.to(tl.float32))
    else:
        pol = tl.load(Coeff + group * 2 + 1)
        projected = tl.sqrt(norm_sq)
        scale = tl.where(pol > 1.e-8, tl.minimum(1., (Cap * pol) / (projected + 1.e-12)), 0.)
        tl.store(Coeff + group * 2 + 1, scale)
        both = tl.load(report + 4) != 0.
        tl.store(report + 3, tl.where(both, projected * scale / (pol + 1.e-12), 0.))


def pcgrad(
    policy: torch.Tensor, auxiliary: torch.Tensor, cap: float, lengths: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Five launches independent of group count. Padding never enters a projection."""
    policy, auxiliary = policy.contiguous(), auxiliary.contiguous()
    sizes = [length * policy.shape[1] for length in lengths]
    starts = to_device(list(accumulate(sizes, initial=0)), policy.device, dtype=torch.int32)
    block = 2048
    tiles = max(1, triton.cdiv(max(sizes), block))
    groups = len(lengths)
    parts = policy.new_empty((groups, 3, tiles))
    coeff = policy.new_empty((groups, 2))
    reports = policy.new_empty((groups, 5))
    result = torch.empty_like(policy)
    partial = _pcgrad_tiles[(tiles, groups)]
    reduce = _pcgrad_group[(groups,)]
    size = triton.next_power_of_2(tiles)
    partial(policy, auxiliary, starts, parts, None, None, block)
    reduce(parts, coeff, reports, cap, tiles, size, False)
    partial(policy, auxiliary, starts, parts, coeff, None, block, enable_fp_fusion=False)
    reduce(parts, coeff, reports, cap, tiles, size, True)
    partial(policy, auxiliary, starts, parts, coeff, result, block, enable_fp_fusion=False)
    return result, reports
