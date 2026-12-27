"""Learner fused norms and scatter-add kernels on CUDA."""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _rms_norm_fwd(
    X, Branch, Weight, Residual, Out, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    HAS_BRANCH: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    idx = row.to(tl.int64)[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + idx, mask, 0.).to(tl.float32)
    if HAS_BRANCH:
        x += tl.load(Branch + idx, mask, 0.).to(tl.float32)
        skip = x.to(Residual.dtype.element_ty)
        tl.store(Residual + idx, skip, mask)
        x = skip.to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
    w = tl.load(Weight + col, col < D, 0.).to(tl.float32)
    tl.store(Out + idx, x * scale[:, None] * w[None, :], mask)


@triton.jit
def _rms_norm_add2_fwd(
    X, Branch1, Branch2, Weight, Residual, Out, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    B2_INV=None,
    HAS_B2_IDX: tl.constexpr = False,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    idx = row.to(tl.int64)[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + idx, mask, 0.).to(tl.float32)
    b1 = tl.load(Branch1 + idx, mask, 0.).to(tl.float32)
    if HAS_B2_IDX:
        b2_row = tl.load(B2_INV + row.to(tl.int64), row < N, -1).to(tl.int64)
        b2_mask = (row[:, None] < N) & (b2_row[:, None] >= 0) & (col[None, :] < D)
        b2_idx = tl.where(b2_row >= 0, b2_row, 0)[:, None] * D + col[None, :]
        b2 = tl.load(Branch2 + b2_idx, b2_mask, 0.).to(tl.float32)
    else:
        b2 = tl.load(Branch2 + idx, mask, 0.).to(tl.float32)
    branch = (b1 + b2).to(Branch1.dtype.element_ty).to(tl.float32)
    skip = (x + branch).to(Residual.dtype.element_ty)
    tl.store(Residual + idx, skip, mask)
    x = skip.to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
    w = tl.load(Weight + col, col < D, 0.).to(tl.float32)
    tl.store(Out + idx, x * scale[:, None] * w[None, :], mask)


@triton.jit
def _rms_norm_bwd(
    X, Weight, DR, DN, DX, DB, DW, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    B2_INV=None,
    DB2=None,
    HAS_B2_IDX: tl.constexpr = False,
):
    col = tl.arange(0, BLOCK)
    w = tl.load(Weight + col, col < D, 0.).to(tl.float32)
    dw = tl.full((ROWS, BLOCK), 0., tl.float32)
    for first in range(tl.program_id(0) * ROWS, N, tl.num_programs(0) * ROWS):
        row = first + tl.arange(0, ROWS)
        idx = row.to(tl.int64)[:, None] * D + col[None, :]
        mask = (row[:, None] < N) & (col[None, :] < D)
        x = tl.load(X + idx, mask, 0.).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
        y = x * scale[:, None]
        grad = tl.load(DN + idx, mask, 0.).to(tl.float32)
        weighted = grad * w[None, :]
        dot = tl.sum(weighted * y, axis=1) / D
        dx = scale[:, None] * (weighted - y * dot[:, None])
        if HAS_RESIDUAL:
            dx += tl.load(DR + idx, mask, 0.).to(tl.float32)
        tl.store(DX + idx, dx, mask)
        if DB is not None:
            tl.store(DB + idx, dx, mask)
        if HAS_B2_IDX:
            b2_row = tl.load(B2_INV + row.to(tl.int64), row < N, -1).to(tl.int64)
            b2_mask = (row[:, None] < N) & (b2_row[:, None] >= 0) & (col[None, :] < D)
            b2_idx = tl.where(b2_row >= 0, b2_row, 0)[:, None] * D + col[None, :]
            tl.store(DB2 + b2_idx, dx, b2_mask)
        dw += grad * y
    tl.store(DW + tl.program_id(0).to(tl.int64) * D + col, tl.sum(dw, axis=0), col < D)


def _rms_norm_tile(width: int) -> tuple[int, int, int]:
    block = triton.next_power_of_2(width)
    rows = max(1, min(16, 2048 // block))
    warps = 2 if block <= 64 else (4 if block <= 1024 else 8)
    return block, rows, warps


def _rms_norm_bwd_programs(n: int, rows: int, device: torch.device) -> int:
    if n <= 0:
        return 0
    max_programs = 512
    if device.type == "cuda":
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        max_programs = max(512, sm_count * 4)
    return min(triton.cdiv(n, rows), max_programs)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, branch: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        residual = torch.empty_like(x)
        norm = torch.empty_like(x, dtype=branch.dtype)
        n, width = x.shape
        block, rows, warps = _rms_norm_tile(width)
        if n:
            _rms_norm_fwd[(triton.cdiv(n, rows),)](
                x, branch, weight, residual, norm, eps, n, width, block, rows, True, num_warps=warps,
            )
        if ctx is not None:
            ctx.save_for_backward(residual, weight)
            ctx.tile = block, rows, warps
            ctx.branch_dtype = branch.dtype
            ctx.eps = eps
        return residual, norm

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        dr, dn = grad_outputs
        residual, weight = ctx.saved_tensors
        n, width = residual.shape
        block, rows, warps = ctx.tile
        programs = _rms_norm_bwd_programs(n, rows, residual.device)
        dx = torch.empty_like(residual)
        db = None if dx.dtype == ctx.branch_dtype else torch.empty_like(residual, dtype=ctx.branch_dtype)
        dw = residual.new_empty((programs, width), dtype=torch.float32)
        if n:
            _rms_norm_bwd[(programs,)](
                residual, weight, dr.contiguous(), dn.contiguous(), dx, db, dw, ctx.eps, n, width, block, rows, True,
                num_warps=warps,
            )
        return dx, dx if db is None else db, dw.sum(0).to(weight.dtype), None


def residual_norm(
    x: torch.Tensor, branch: torch.Tensor, layer: torch.nn.RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Store the skip in the stream dtype and compute both RMSNorm reductions in FP32."""
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    x_c, b_c, w_c = x.contiguous(), branch.contiguous(), layer.weight.contiguous()
    if torch.is_grad_enabled() and (x_c.requires_grad or b_c.requires_grad or w_c.requires_grad):
        return _ResidualNorm.apply(x_c, b_c, w_c, eps)
    return _ResidualNorm.forward(None, x_c, b_c, w_c, eps)


class _ResidualNormAdd2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        branch1: torch.Tensor,
        branch2: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        branch2_inv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = torch.empty_like(x)
        norm = torch.empty_like(x, dtype=branch1.dtype)
        n, width = x.shape
        block, rows, warps = _rms_norm_tile(width)
        has_b2_idx = branch2_inv is not None
        if n:
            if has_b2_idx:
                _rms_norm_add2_fwd[(triton.cdiv(n, rows),)](
                    x, branch1, branch2, weight, residual, norm, eps, n, width, block, rows,
                    branch2_inv, True, num_warps=warps,
                )
            else:
                _rms_norm_add2_fwd[(triton.cdiv(n, rows),)](
                    x, branch1, branch2, weight, residual, norm, eps, n, width, block, rows,
                    num_warps=warps,
                )
        if ctx is not None:
            if has_b2_idx:
                ctx.save_for_backward(residual, weight, branch2_inv)
            else:
                ctx.save_for_backward(residual, weight)
            ctx.tile = block, rows, warps
            ctx.branch_dtype = branch1.dtype
            ctx.branch2_rows = branch2.shape[0]
            ctx.has_b2_idx = has_b2_idx
            ctx.eps = eps
        return residual, norm

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, None, None]:
        dr, dn = grad_outputs
        has_b2_idx = bool(getattr(ctx, "has_b2_idx", False))
        if has_b2_idx:
            residual, weight, branch2_inv = ctx.saved_tensors
        else:
            residual, weight = ctx.saved_tensors
            branch2_inv = None
        n, width = residual.shape
        block, rows, warps = ctx.tile
        programs = _rms_norm_bwd_programs(n, rows, residual.device)
        dx = torch.empty_like(residual)
        db = None if dx.dtype == ctx.branch_dtype else torch.empty_like(residual, dtype=ctx.branch_dtype)
        needs_b2 = getattr(ctx, "needs_input_grad", (True, True, True))[2]
        scatter_b2 = has_b2_idx and needs_b2
        db2 = (
            residual.new_empty((ctx.branch2_rows, width), dtype=ctx.branch_dtype)
            if scatter_b2
            else None
        )
        dw = residual.new_empty((programs, width), dtype=torch.float32)
        if n:
            dr_c = torch.zeros_like(residual) if dr is None else dr.contiguous()
            dn_c = torch.zeros_like(residual, dtype=ctx.branch_dtype) if dn is None else dn.contiguous()
            if scatter_b2:
                _rms_norm_bwd[(programs,)](
                    residual, weight, dr_c, dn_c, dx, db, dw, ctx.eps, n, width, block, rows, True,
                    branch2_inv, db2, True, num_warps=warps,
                )
            else:
                _rms_norm_bwd[(programs,)](
                    residual, weight, dr_c, dn_c, dx, db, dw, ctx.eps, n, width, block, rows, True,
                    num_warps=warps,
                )
        branch1_grad = dx if db is None else db
        branch2_grad = db2 if has_b2_idx else branch1_grad
        return dx, branch1_grad, branch2_grad, dw.sum(0).to(weight.dtype), None, None


def residual_norm_add2(
    x: torch.Tensor,
    branch1: torch.Tensor,
    branch2: torch.Tensor,
    layer: torch.nn.RMSNorm,
    *,
    branch2_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse (branch1 + branch2) rounded in branch dtype into residual_norm without extra DRAM traffic.

    When ``branch2_inv`` is provided (1D int32/int64 of length ``x.shape[0]``), row ``r`` adds
    ``branch2[branch2_inv[r]]`` when ``branch2_inv[r] >= 0`` and ``0`` otherwise. Non-negative
    entries must form a bijection onto ``0..branch2.shape[0] - 1`` so backward scatters without
    atomics.
    """
    if branch2_inv is None:
        if x.ndim != 2 or branch1.shape != x.shape or branch2.shape != x.shape:
            raise ValueError(
                f"residual_norm_add2 expects matching 2D shapes, got {tuple(x.shape)}, "
                f"{tuple(branch1.shape)}, {tuple(branch2.shape)}",
            )
    else:
        if (
            x.ndim != 2
            or branch1.shape != x.shape
            or branch2.ndim != 2
            or branch2.shape[1] != x.shape[1]
            or branch2.shape[0] > x.shape[0]
        ):
            raise ValueError(
                f"residual_norm_add2 with branch2_inv expects 2D shapes with matching width and "
                f"branch2.shape[0] <= x.shape[0], got {tuple(x.shape)}, "
                f"{tuple(branch1.shape)}, {tuple(branch2.shape)}",
            )
        if branch2_inv.ndim != 1 or branch2_inv.shape[0] != x.shape[0]:
            raise ValueError(
                f"residual_norm_add2 expects 1D branch2_inv of length {x.shape[0]}, "
                f"got {tuple(branch2_inv.shape)}",
            )
        if branch2_inv.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"residual_norm_add2 requires int32 or int64 branch2_inv, got {branch2_inv.dtype}",
            )
        if branch2_inv.device != x.device:
            raise ValueError(
                f"residual_norm_add2 requires branch2_inv on {x.device}, got {branch2_inv.device}",
            )
    if branch1.dtype != branch2.dtype:
        raise ValueError(
            f"residual_norm_add2 requires matching branch dtypes, got {branch1.dtype} and {branch2.dtype}",
        )
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    x_c, b1_c, b2_c, w_c = x.contiguous(), branch1.contiguous(), branch2.contiguous(), layer.weight.contiguous()
    inv_c = None if branch2_inv is None else branch2_inv.contiguous()
    if torch.is_grad_enabled() and (x_c.requires_grad or b1_c.requires_grad or b2_c.requires_grad or w_c.requires_grad):
        return _ResidualNormAdd2.apply(x_c, b1_c, b2_c, w_c, eps, inv_c)
    return _ResidualNormAdd2.forward(None, x_c, b1_c, b2_c, w_c, eps, inv_c)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        out = torch.empty_like(x, dtype=out_dtype)
        n, width = x.shape
        block, rows, warps = _rms_norm_tile(width)
        if n:
            _rms_norm_fwd[(triton.cdiv(n, rows),)](
                x, x, weight, x, out, eps, n, width, block, rows, False, num_warps=warps,
            )
        if ctx is not None:
            ctx.save_for_backward(x, weight)
            ctx.tile = block, rows, warps
            ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        (dn,) = grad_outputs
        x, weight = ctx.saved_tensors
        n, width = x.shape
        block, rows, warps = ctx.tile
        programs = _rms_norm_bwd_programs(n, rows, x.device)
        dx = torch.empty_like(x)
        dw = x.new_empty((programs, width), dtype=torch.float32)
        if n:
            _rms_norm_bwd[(programs,)](
                x, weight, x, dn.contiguous(), dx, None, dw, ctx.eps, n, width, block, rows, False, num_warps=warps,
            )
        return dx, dw.sum(0).to(weight.dtype), None, None


def rms_norm(
    x: torch.Tensor, layer: torch.nn.RMSNorm, *, out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute RMSNorm in FP32 registers while keeping inputs and outputs in requested dtype."""
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    shape = x.shape
    x_2d = x.contiguous().reshape(-1, shape[-1])
    weight = layer.weight.contiguous()
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad):
        out = _FusedRMSNorm.apply(x_2d, weight, eps, target_dtype)
    else:
        out = _FusedRMSNorm.forward(None, x_2d, weight, eps, target_dtype)
    return out.reshape(shape)


@triton.jit
def _dual_channel_norm_fwd(
    Disc, Num, DiscW, NumW, NumScale, OutW, Out,
    DiscEps, NumEps, OutEps, N,
    D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    HAS_OUT_NORM: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    idx = row.to(tl.int64)[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & col_mask[None, :]

    dw = tl.load(DiscW + col, col_mask, 0.).to(tl.float32)
    nw = tl.load(NumW + col, col_mask, 0.).to(tl.float32)
    ns = tl.load(NumScale + col, col_mask, 0.).to(tl.float32)

    disc = tl.load(Disc + idx, mask, 0.).to(tl.float32)
    d_scale = tl.rsqrt(tl.sum(disc * disc, axis=1) / D + DiscEps)
    dn = disc * d_scale[:, None] * dw[None, :]

    num = tl.load(Num + idx, mask, 0.).to(tl.float32)
    n_scale = tl.rsqrt(tl.sum(num * num, axis=1) / D + NumEps)
    nn = num * n_scale[:, None] * nw[None, :]

    c = dn + nn * ns[None, :]
    if HAS_OUT_NORM:
        ow = tl.load(OutW + col, col_mask, 0.).to(tl.float32)
        o_scale = tl.rsqrt(tl.sum(c * c, axis=1) / D + OutEps)
        out = c * o_scale[:, None] * ow[None, :]
    else:
        out = c
    tl.store(Out + idx, out, mask)


@triton.jit
def _dual_channel_norm_bwd(
    Disc, Num, DiscW, NumW, NumScale, OutW, DOut,
    DDisc, DNum, DDiscW, DNumW, DNumScale, DOutW,
    DiscEps, NumEps, OutEps, N,
    D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    HAS_OUT_NORM: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    dw = tl.load(DiscW + col, col_mask, 0.).to(tl.float32)
    nw = tl.load(NumW + col, col_mask, 0.).to(tl.float32)
    ns = tl.load(NumScale + col, col_mask, 0.).to(tl.float32)
    if HAS_OUT_NORM:
        ow = tl.load(OutW + col, col_mask, 0.).to(tl.float32)
    acc_dw = tl.zeros((BLOCK,), tl.float32)
    acc_nw = tl.zeros((BLOCK,), tl.float32)
    acc_ns = tl.zeros((BLOCK,), tl.float32)
    acc_ow = tl.zeros((BLOCK,), tl.float32)

    for first in range(tl.program_id(0) * ROWS, N, tl.num_programs(0) * ROWS):
        row = first + tl.arange(0, ROWS)
        idx = row.to(tl.int64)[:, None] * D + col[None, :]
        mask = (row[:, None] < N) & col_mask[None, :]

        disc = tl.load(Disc + idx, mask, 0.).to(tl.float32)
        d_scale = tl.rsqrt(tl.sum(disc * disc, axis=1) / D + DiscEps)
        dy = disc * d_scale[:, None]
        dn = dy * dw[None, :]

        num = tl.load(Num + idx, mask, 0.).to(tl.float32)
        n_scale = tl.rsqrt(tl.sum(num * num, axis=1) / D + NumEps)
        ny = num * n_scale[:, None]
        nn = ny * nw[None, :]

        g = tl.load(DOut + idx, mask, 0.).to(tl.float32)
        if HAS_OUT_NORM:
            c = dn + nn * ns[None, :]
            o_scale = tl.rsqrt(tl.sum(c * c, axis=1) / D + OutEps)
            oy = c * o_scale[:, None]
            acc_ow += tl.sum(g * oy, axis=0)
            gw = g * ow[None, :]
            odot = tl.sum(gw * oy, axis=1) / D
            dc = o_scale[:, None] * (gw - oy * odot[:, None])
        else:
            dc = g

        acc_ns += tl.sum(dc * nn, axis=0)
        acc_dw += tl.sum(dc * dy, axis=0)
        dgw = dc * dw[None, :]
        ddot = tl.sum(dgw * dy, axis=1) / D
        d_disc = d_scale[:, None] * (dgw - dy * ddot[:, None])
        tl.store(DDisc + idx, d_disc, mask)

        d_nn = dc * ns[None, :]
        acc_nw += tl.sum(d_nn * ny, axis=0)
        ngw = d_nn * nw[None, :]
        ndot = tl.sum(ngw * ny, axis=1) / D
        d_num = n_scale[:, None] * (ngw - ny * ndot[:, None])
        tl.store(DNum + idx, d_num, mask)

    pid = tl.program_id(0).to(tl.int64) * D + col
    tl.store(DDiscW + pid, acc_dw, col_mask)
    tl.store(DNumW + pid, acc_nw, col_mask)
    tl.store(DNumScale + pid, acc_ns, col_mask)
    if HAS_OUT_NORM:
        tl.store(DOutW + pid, acc_ow, col_mask)


class _DualChannelNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        disc: torch.Tensor,
        num: torch.Tensor,
        disc_w: torch.Tensor,
        num_w: torch.Tensor,
        num_scale: torch.Tensor,
        out_w: torch.Tensor | None,
        disc_eps: float,
        num_eps: float,
        out_eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.empty_like(disc, dtype=out_dtype)
        n, width = disc.shape
        block, rows, warps = _rms_norm_tile(width)
        rows = min(rows, 4)
        has_out = out_w is not None
        out_w_ptr = out_w if out_w is not None else disc_w
        if n and width:
            _dual_channel_norm_fwd[(triton.cdiv(n, rows),)](
                disc, num, disc_w, num_w, num_scale, out_w_ptr, out,
                disc_eps, num_eps, out_eps, n, width, block, rows, has_out,
                num_warps=warps,
            )
        if ctx is not None:
            ctx.save_for_backward(disc, num, disc_w, num_w, num_scale, out_w)
            ctx.tile = block, rows, warps
            ctx.eps = disc_eps, num_eps, out_eps
            ctx.has_out = has_out
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (dout,) = grad_outputs
        disc, num, disc_w, num_w, num_scale, out_w = ctx.saved_tensors
        n, width = disc.shape
        block, rows, warps = ctx.tile
        disc_eps, num_eps, out_eps = ctx.eps
        has_out = ctx.has_out
        programs = _rms_norm_bwd_programs(n, rows, disc.device)
        d_disc = torch.empty_like(disc)
        d_num = torch.empty_like(num)
        d_dw = disc.new_empty((programs, width), dtype=torch.float32)
        d_nw = disc.new_empty((programs, width), dtype=torch.float32)
        d_ns = disc.new_empty((programs, width), dtype=torch.float32)
        d_ow = disc.new_empty((programs, width), dtype=torch.float32) if has_out else d_dw
        out_w_ptr = out_w if out_w is not None else disc_w
        if n and width:
            _dual_channel_norm_bwd[(programs,)](
                disc, num, disc_w, num_w, num_scale, out_w_ptr, dout.contiguous(),
                d_disc, d_num, d_dw, d_nw, d_ns, d_ow,
                disc_eps, num_eps, out_eps, n, width, block, rows, has_out,
                num_warps=warps,
            )
        return (
            d_disc,
            d_num,
            d_dw.sum(0).to(disc_w.dtype),
            d_nw.sum(0).to(num_w.dtype),
            d_ns.sum(0).to(num_scale.dtype),
            d_ow.sum(0).to(out_w.dtype) if has_out and out_w is not None else None,
            None, None, None, None,
        )


def dual_channel_norm(
    disc: torch.Tensor,
    num: torch.Tensor,
    disc_layer: torch.nn.RMSNorm,
    num_layer: torch.nn.RMSNorm,
    num_scale: torch.Tensor,
    out_layer: torch.nn.RMSNorm | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fuse discrete RMSNorm + numeric RMSNorm * scale (+ optional output RMSNorm) in one pass."""
    if disc.shape != num.shape:
        raise ValueError(
            f"dual_channel_norm requires matching shapes, got {tuple(disc.shape)} and {tuple(num.shape)}",
        )
    if disc.ndim < 1:
        raise ValueError(f"dual_channel_norm requires at least 1D inputs, got {tuple(disc.shape)}")
    shape = disc.shape
    width = shape[-1]
    disc_eps = torch.finfo(torch.float32).eps if disc_layer.eps is None else disc_layer.eps
    num_eps = torch.finfo(torch.float32).eps if num_layer.eps is None else num_layer.eps
    out_eps = (
        0.0 if out_layer is None
        else (torch.finfo(torch.float32).eps if out_layer.eps is None else out_layer.eps)
    )
    disc_2d = disc.contiguous().reshape(-1, width)
    num_2d = num.contiguous().reshape(-1, width)
    disc_w = disc_layer.weight.contiguous()
    num_w = num_layer.weight.contiguous()
    scale_c = num_scale.contiguous()
    out_w = None if out_layer is None else out_layer.weight.contiguous()
    target_dtype = disc_2d.dtype if out_dtype is None else out_dtype
    needs_grad = torch.is_grad_enabled() and (
        disc_2d.requires_grad or num_2d.requires_grad or disc_w.requires_grad
        or num_w.requires_grad or scale_c.requires_grad
        or (out_w is not None and out_w.requires_grad)
    )
    if needs_grad:
        out = _DualChannelNorm.apply(
            disc_2d, num_2d, disc_w, num_w, scale_c, out_w, disc_eps, num_eps, out_eps, target_dtype,
        )
    else:
        out = _DualChannelNorm.forward(
            None, disc_2d, num_2d, disc_w, num_w, scale_c, out_w, disc_eps, num_eps, out_eps, target_dtype,
        )
    return out.reshape(shape)


@triton.jit
def _qk_rms_norm_fwd(
    QKV, QWeight, KWeight, Out, QEps, KEps, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    COPY_V: tl.constexpr, OUT_SLOTS: tl.constexpr,
):
    t = tl.program_id(0) * ROWS_T + tl.arange(0, ROWS_T)
    h = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    mask = (t[:, None] < T) & col_mask[None, :]
    in_q_idx = (t.to(tl.int64) * (3 * H) + h)[:, None] * D + col[None, :]
    in_k_idx = in_q_idx + H * D
    out_q_idx = (t.to(tl.int64) * (OUT_SLOTS * H) + h)[:, None] * D + col[None, :]
    out_k_idx = out_q_idx + H * D

    qw = tl.load(QWeight + col, col_mask, 0.).to(tl.float32)
    q = tl.load(QKV + in_q_idx, mask, 0.).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / D + QEps)
    tl.store(Out + out_q_idx, q * q_scale[:, None] * qw[None, :], mask)

    kw = tl.load(KWeight + col, col_mask, 0.).to(tl.float32)
    k = tl.load(QKV + in_k_idx, mask, 0.).to(tl.float32)
    k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / D + KEps)
    tl.store(Out + out_k_idx, k * k_scale[:, None] * kw[None, :], mask)

    if COPY_V:
        v_idx = in_q_idx + 2 * H * D
        v = tl.load(QKV + v_idx, mask, 0.)
        tl.store(Out + v_idx, v, mask)


@triton.jit
def _qk_rms_norm_bwd(
    QKV, QWeight, KWeight, DOut, DQKV, DQW, DKW, QEps, KEps, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    COPY_V: tl.constexpr,
):
    h = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    qw = tl.load(QWeight + col, col_mask, 0.).to(tl.float32)
    kw = tl.load(KWeight + col, col_mask, 0.).to(tl.float32)
    dqw = tl.zeros((BLOCK,), tl.float32)
    dkw = tl.zeros((BLOCK,), tl.float32)
    stride_t = tl.num_programs(0) * ROWS_T
    for first in range(tl.program_id(0) * ROWS_T, T, stride_t):
        t = first + tl.arange(0, ROWS_T)
        mask = (t[:, None] < T) & col_mask[None, :]
        q_idx = (t.to(tl.int64) * (3 * H) + h)[:, None] * D + col[None, :]
        k_idx = q_idx + H * D

        q = tl.load(QKV + q_idx, mask, 0.).to(tl.float32)
        q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / D + QEps)
        q_y = q * q_scale[:, None]
        q_grad = tl.load(DOut + q_idx, mask, 0.).to(tl.float32)
        q_weighted = q_grad * qw[None, :]
        q_dot = tl.sum(q_weighted * q_y, axis=1) / D
        dq = q_scale[:, None] * (q_weighted - q_y * q_dot[:, None])
        tl.store(DQKV + q_idx, dq, mask)
        dqw += tl.sum(q_grad * q_y, axis=0)

        k = tl.load(QKV + k_idx, mask, 0.).to(tl.float32)
        k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / D + KEps)
        k_y = k * k_scale[:, None]
        k_grad = tl.load(DOut + k_idx, mask, 0.).to(tl.float32)
        k_weighted = k_grad * kw[None, :]
        k_dot = tl.sum(k_weighted * k_y, axis=1) / D
        dk = k_scale[:, None] * (k_weighted - k_y * k_dot[:, None])
        tl.store(DQKV + k_idx, dk, mask)
        dkw += tl.sum(k_grad * k_y, axis=0)

        if COPY_V:
            v_idx = q_idx + 2 * H * D
            dv = tl.load(DOut + v_idx, mask, 0.)
            tl.store(DQKV + v_idx, dv, mask)

    out_row = (tl.program_id(0).to(tl.int64) * H + h) * D + col
    tl.store(DQW + out_row, dqw, col_mask)
    tl.store(DKW + out_row, dkw, col_mask)


def _qk_norm_bwd_t_programs(n_rows: int, h_dim: int, rows_t: int, device: torch.device) -> int:
    if n_rows <= 0 or h_dim <= 0:
        return 0
    total_programs = _rms_norm_bwd_programs(n_rows * h_dim, rows_t, device)
    return max(1, min(triton.cdiv(n_rows, rows_t), max(1, total_programs // h_dim)))


def _validate_packed_qkv(qkv: torch.Tensor, *, name: str) -> tuple[int, int, int]:
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError(f"{name} expects [T, 3, H, D], got {tuple(qkv.shape)}")
    if not qkv.is_contiguous():
        raise ValueError(f"{name} requires contiguous QKV tensor")
    t_dim, _, h_dim, d_dim = qkv.shape
    return t_dim, h_dim, d_dim


def _resolve_active_rows(t_dim: int, active: int | None, *, name: str) -> int:
    if active is None:
        return t_dim
    if active < 0 or active > t_dim:
        raise ValueError(f"{name} active rows must be in [0, {t_dim}], got {active}")
    return active


def qk_rms_norm_split_fwd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    active: int | None = None,
) -> torch.Tensor:
    """Normalize Q and K from packed [T, 3, H, D] into [T, 2, H, D] without touching V."""
    t_dim, h_dim, d_dim = _validate_packed_qkv(qkv, name="qk_rms_norm_split_fwd")
    n_rows = _resolve_active_rows(t_dim, active, name="qk_rms_norm_split_fwd")
    qk_out = qkv.new_empty((t_dim, 2, h_dim, d_dim))
    block, rows_t, warps = _rms_norm_tile(d_dim)
    if n_rows and h_dim and d_dim:
        _qk_rms_norm_fwd[(triton.cdiv(n_rows, rows_t), h_dim)](
            qkv, q_weight.contiguous(), k_weight.contiguous(), qk_out, q_eps, k_eps,
            n_rows, h_dim, d_dim, block, rows_t, False, 2, num_warps=warps,
        )
    return qk_out


def qk_rms_norm_inplace_bwd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    dqkv: torch.Tensor,
    q_eps: float,
    k_eps: float,
    active: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update dqkv[:active, :2] in-place for QK-Norm backward without reading or writing dV."""
    t_dim, h_dim, d_dim = _validate_packed_qkv(qkv, name="qk_rms_norm_inplace_bwd")
    if dqkv.shape != qkv.shape:
        raise ValueError(
            f"qk_rms_norm_inplace_bwd expects dqkv shape {tuple(qkv.shape)}, got {tuple(dqkv.shape)}",
        )
    if not dqkv.is_contiguous():
        raise ValueError("qk_rms_norm_inplace_bwd requires contiguous dqkv tensor")
    n_rows = _resolve_active_rows(t_dim, active, name="qk_rms_norm_inplace_bwd")
    block, rows_t, warps = _rms_norm_tile(d_dim)
    t_programs = _qk_norm_bwd_t_programs(n_rows, h_dim, rows_t, qkv.device)
    dqw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
    dkw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
    if t_programs and h_dim and d_dim:
        _qk_rms_norm_bwd[(t_programs, h_dim)](
            qkv, q_weight.contiguous(), k_weight.contiguous(), dqkv, dqkv, dqw, dkw, q_eps, k_eps,
            n_rows, h_dim, d_dim, block, rows_t, False, num_warps=warps,
        )
    return dqw.sum(0).to(q_weight.dtype), dkw.sum(0).to(k_weight.dtype)


class _FusedQKRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        q_eps: float,
        k_eps: float,
        inplace: bool = False,
        active: int | None = None,
    ) -> torch.Tensor:
        t_dim, _, h_dim, d_dim = qkv.shape
        n_rows = _resolve_active_rows(t_dim, active, name="qk_rms_norm")
        use_inplace = inplace and ctx is None
        out = qkv if use_inplace else torch.empty_like(qkv)
        block, rows_t, warps = _rms_norm_tile(d_dim)
        if n_rows and h_dim and d_dim:
            _qk_rms_norm_fwd[(triton.cdiv(n_rows, rows_t), h_dim)](
                qkv, q_weight, k_weight, out, q_eps, k_eps, n_rows, h_dim, d_dim, block, rows_t,
                not use_inplace, 3, num_warps=warps,
            )
        if not use_inplace and n_rows < t_dim:
            out[n_rows:].copy_(qkv[n_rows:])
        if ctx is not None:
            ctx.save_for_backward(qkv, q_weight, k_weight)
            ctx.tile = block, rows_t, warps
            ctx.eps = q_eps, k_eps
            ctx.active = n_rows
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None]:
        (dout,) = grad_outputs
        qkv, q_weight, k_weight = ctx.saved_tensors
        t_dim, _, h_dim, d_dim = qkv.shape
        n_rows = ctx.active
        block, rows_t, warps = ctx.tile
        q_eps, k_eps = ctx.eps
        t_programs = _qk_norm_bwd_t_programs(n_rows, h_dim, rows_t, qkv.device)
        dqkv = torch.empty_like(qkv)
        dqw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
        dkw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
        dout_c = dout.contiguous()
        if t_programs and h_dim and d_dim:
            _qk_rms_norm_bwd[(t_programs, h_dim)](
                qkv, q_weight, k_weight, dout_c, dqkv, dqw, dkw, q_eps, k_eps,
                n_rows, h_dim, d_dim, block, rows_t, True, num_warps=warps,
            )
        if n_rows < t_dim:
            dqkv[n_rows:].copy_(dout_c[n_rows:])
        return dqkv, dqw.sum(0).to(q_weight.dtype), dkw.sum(0).to(k_weight.dtype), None, None, None, None


def qk_rms_norm(
    qkv: torch.Tensor,
    q_layer: torch.nn.RMSNorm,
    k_layer: torch.nn.RMSNorm,
    *,
    inplace: bool = False,
    active: int | None = None,
) -> torch.Tensor:
    """Apply RMSNorm to packed Q and K slots in [T, 3, H, D] while preserving V."""
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError(f"qk_rms_norm expects [T, 3, H, D], got {tuple(qkv.shape)}")
    q_eps = torch.finfo(torch.float32).eps if q_layer.eps is None else q_layer.eps
    k_eps = torch.finfo(torch.float32).eps if k_layer.eps is None else k_layer.eps
    qkv_c = qkv.contiguous()
    q_weight = q_layer.weight.contiguous()
    k_weight = k_layer.weight.contiguous()
    if torch.is_grad_enabled() and (qkv_c.requires_grad or q_weight.requires_grad or k_weight.requires_grad):
        return _FusedQKRMSNorm.apply(qkv_c, q_weight, k_weight, q_eps, k_eps, False, active)
    return _FusedQKRMSNorm.forward(None, qkv_c, q_weight, k_weight, q_eps, k_eps, inplace, active)
