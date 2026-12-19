"""Learner residual stream and per-logical-batch asymmetric PCGrad on CUDA."""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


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
    # Normalize the same rounded skip that the backward pass will read.
    skip = x.to(Residual.dtype.element_ty)
    tl.store(Residual + idx, skip, mask)
    x = skip.to(tl.float32)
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
        x = tl.load(Residual + idx, mask, 0.).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
        y = x * scale[:, None]
        grad = tl.load(DN + idx, mask, 0.).to(tl.float32)
        weighted = grad * w[None, :]
        dot = tl.sum(weighted * y, axis=1) / D
        dr = tl.load(DR + idx, mask, 0.).to(tl.float32)
        dx = dr + scale[:, None] * (weighted - y * dot[:, None])
        tl.store(DX + idx, dx, mask)
        if DB is not None:
            tl.store(DB + idx, dx, mask)
        dw += grad * y
    tl.store(DW + tl.program_id(0) * D + col, tl.sum(dw, axis=0), col < D)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, branch, weight, eps):
        residual = torch.empty_like(x)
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
        db = None if dx.dtype == ctx.branch_dtype else torch.empty_like(residual, dtype=ctx.branch_dtype)
        dw = residual.new_empty((programs, width), dtype=torch.float32)
        if n:
            _add_norm_bwd[(programs,)](
                residual, weight, dr.contiguous(), dn.contiguous(), dx, db, dw, ctx.eps, n, width, block, rows, num_warps=2,
            )
        return dx, dx if db is None else db, dw.sum(0), None


def residual_norm(
    x: torch.Tensor, branch: torch.Tensor, layer: torch.nn.RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Store the skip in the stream dtype and compute both RMSNorm reductions in FP32."""
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    return _ResidualNorm.apply(x.contiguous(), branch.contiguous(), layer.weight, eps)


@triton.jit
def _pcgrad_tiles(
    Pol, Diff, Critic, Starts, N, Parts, Coeff, Result, BLOCK: tl.constexpr,
    REFINE: tl.constexpr = False, ROUNDOFF: tl.constexpr = 2.0**-22,
):
    group = tl.program_id(1)
    tile = tl.program_id(0)
    tiles = tl.num_programs(0)
    slot = Parts + group * 5 * tiles + tile
    if REFINE:
        # Only conflicting groups need a second projection.
        coefficient = tl.load(Coeff + group * 3)
        if coefficient == 0.:
            tl.store(slot, 0.)
            return
    idx = tile * BLOCK + tl.arange(0, BLOCK)
    if Starts is None:
        mask = idx < N
    else:
        idx += tl.load(Starts + group)
        mask = idx < tl.load(Starts + group + 1)
    pol = tl.load(Pol + idx, mask, 0.).to(tl.float32)
    diff = 0. if Diff is None else tl.load(Diff + idx, mask, 0.).to(tl.float32)
    critic = 0. if Critic is None else tl.load(Critic + idx, mask, 0.).to(tl.float32)
    if Coeff is None:
        # Share ||policy||² with the Critic diagnostics, before projection.
        tl.store(slot, tl.sum(pol * pol, axis=0))
        if Result is None:
            tl.store(slot + tiles, tl.sum(diff * diff, axis=0))
            tl.store(slot + 2 * tiles, tl.sum(pol * diff, axis=0))
        if Critic is not None:
            tl.store(slot + 3 * tiles, tl.sum(pol * critic, axis=0))
            tl.store(slot + 4 * tiles, tl.sum(critic * critic, axis=0))
    else:
        residual = diff - tl.load(Coeff + group * 3) * pol
        if REFINE:
            tl.store(slot, tl.sum(residual * pol, axis=0))
            return
        projected = residual - tl.load(Coeff + group * 3 + 1) * pol
        if Result is None:
            # Compute this norm explicitly. Subtracting squared norms is ill-conditioned
            # when the auxiliary gradient is nearly antiparallel to the policy gradient.
            tl.store(slot, tl.sum(projected * projected, axis=0))
            # Compare each coordinate with twice FP32 epsilon, keeping the whole direction.
            resolved = tl.abs(projected) > ROUNDOFF * tl.abs(diff)
            tl.store(slot + tiles, tl.sum(resolved.to(tl.int32), axis=0))
        else:
            diff = projected * tl.load(Coeff + group * 3 + 2)
    if Result is not None:
        tl.store(Result + idx, pol + diff + critic, mask)


@triton.jit
def _masked_ratio(active, numerator, denominator):
    # Keep active denominators exact, including small squared norms.
    return tl.where(active, numerator, 0.) / tl.where(active, denominator, 1.)


@triton.jit
def _pcgrad_group(
    Parts, Coeff, Reports, CriticReports, Cap, Tiles, BLOCK: tl.constexpr, PROJECTED: tl.constexpr,
    REFINE: tl.constexpr = False,
):
    group = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    base = Parts + group * 5 * Tiles + tile
    total = tl.sum(tl.load(base, tile < Tiles, 0.), axis=0)
    if REFINE:
        # Keep the correction separate: adding it to the first coefficient
        # would round away the low bits we are trying to recover.
        conflict = tl.load(Coeff + group * 3) != 0.
        pol_sq = tl.load(Coeff + group * 3 + 1)
        tl.store(Coeff + group * 3 + 1, _masked_ratio(conflict, total, pol_sq))
        return
    if CriticReports is not None:
        tl.store(CriticReports + group * 3, tl.sum(tl.load(base + 3 * Tiles, tile < Tiles, 0.), axis=0))
        tl.store(CriticReports + group * 3 + 1, total)
        tl.store(CriticReports + group * 3 + 2, tl.sum(tl.load(base + 4 * Tiles, tile < Tiles, 0.), axis=0))
    if Reports is not None:
        report = Reports + group * 5
        if not PROJECTED:
            pol = tl.sqrt(total)
            diff = tl.sqrt(tl.sum(tl.load(base + Tiles, tile < Tiles, 0.), axis=0))
            dot = tl.sum(tl.load(base + 2 * Tiles, tile < Tiles, 0.), axis=0)
            both = (pol > 1.e-8) & (diff > 1.e-8)
            conflict = (pol > 1.e-8) & (dot < 0.)
            tl.store(Coeff + group * 3, _masked_ratio(conflict, dot, total))
            tl.store(Coeff + group * 3 + 1, total)
            tl.store(Coeff + group * 3 + 2, pol)
            tl.store(report, _masked_ratio(both, dot, pol * diff))
            tl.store(report + 1, (both & conflict).to(tl.float32))
            tl.store(report + 2, _masked_ratio(both, diff, pol))
            tl.store(report + 4, both.to(tl.float32))
        else:
            pol = tl.load(Coeff + group * 3 + 2)
            projected = tl.sqrt(total)
            resolved = tl.sum(tl.load(base + Tiles, tile < Tiles, 0.), axis=0) > 0.
            active = (pol > 1.e-8) & (projected > 0.) & (resolved | (tl.load(Coeff + group * 3) == 0.))
            scale = tl.minimum(1., _masked_ratio(active, Cap * pol, projected))
            tl.store(Coeff + group * 3 + 2, scale)
            both = tl.load(report + 4) != 0.
            tl.store(report + 3, _masked_ratio(both, projected * scale, pol))


def pcgrad(
    policy: torch.Tensor, auxiliary: torch.Tensor | None, critic: torch.Tensor | None,
    cap: float | None, starts: torch.Tensor | None, max_elements: int, report_critic: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Accumulate in FP32, rounding only the final trunk gradient to the input dtype."""
    policy = policy.contiguous()
    auxiliary = None if auxiliary is None else auxiliary.contiguous()
    critic = None if critic is None else critic.contiguous()
    block = 2048
    tiles = max(1, triton.cdiv(max_elements, block))
    groups = 1 if starts is None else starts.numel() - 1
    parts = policy.new_empty((groups, 5, tiles), dtype=torch.float32)
    critic_reports = parts.new_empty((groups, 3)) if report_critic else None
    result = torch.empty_like(policy)
    partial = _pcgrad_tiles[(tiles, groups)]
    reduce = _pcgrad_group[(groups,)]
    size = triton.next_power_of_2(tiles)
    if auxiliary is not None and cap is not None:
        coeff = parts.new_empty((groups, 3))
        reports = parts.new_empty((groups, 5))
        partial(policy, auxiliary, critic if report_critic else None, starts, max_elements, parts, None, None, block)
        reduce(parts, coeff, reports, critic_reports, cap, tiles, size, False)
        partial(policy, auxiliary, None, starts, max_elements, parts, coeff, None, block, REFINE=True, enable_fp_fusion=False)
        reduce(parts, coeff, None, None, cap, tiles, size, False, REFINE=True)
        partial(policy, auxiliary, None, starts, max_elements, parts, coeff, None, block, enable_fp_fusion=False)
        reduce(parts, coeff, reports, None, cap, tiles, size, True)
        partial(policy, auxiliary, critic, starts, max_elements, parts, coeff, result, block, enable_fp_fusion=False)
    else:
        # No projection: gather Critic statistics and write the sum in one pass.
        reports = None
        partial(policy, auxiliary, critic, starts, max_elements, parts, None, result, block)
        reduce(parts, None, None, critic_reports, cap, tiles, size, False)
    critic_report = None
    if critic_reports is not None:
        critic_report = critic_reports[0] if groups == 1 else critic_reports.sum(0)
    return result, reports, critic_report
