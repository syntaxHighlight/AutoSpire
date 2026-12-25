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
def _rms_norm_bwd(
    X, Weight, DR, DN, DX, DB, DW, Eps, N, D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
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
def _qk_rms_norm_fwd(
    QKV, QWeight, KWeight, Out, QEps, KEps, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    COPY_V: tl.constexpr,
):
    t = tl.program_id(0) * ROWS_T + tl.arange(0, ROWS_T)
    h = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    mask = (t[:, None] < T) & col_mask[None, :]
    q_idx = (t.to(tl.int64) * (3 * H) + h)[:, None] * D + col[None, :]
    k_idx = q_idx + H * D

    qw = tl.load(QWeight + col, col_mask, 0.).to(tl.float32)
    q = tl.load(QKV + q_idx, mask, 0.).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / D + QEps)
    tl.store(Out + q_idx, q * q_scale[:, None] * qw[None, :], mask)

    kw = tl.load(KWeight + col, col_mask, 0.).to(tl.float32)
    k = tl.load(QKV + k_idx, mask, 0.).to(tl.float32)
    k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / D + KEps)
    tl.store(Out + k_idx, k * k_scale[:, None] * kw[None, :], mask)

    if COPY_V:
        v_idx = q_idx + 2 * H * D
        v = tl.load(QKV + v_idx, mask, 0.)
        tl.store(Out + v_idx, v, mask)


@triton.jit
def _qk_rms_norm_bwd(
    QKV, QWeight, KWeight, DOut, DQKV, DQW, DKW, QEps, KEps, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
):
    h = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    col_mask = col < D
    qw = tl.load(QWeight + col, col_mask, 0.).to(tl.float32)
    kw = tl.load(KWeight + col, col_mask, 0.).to(tl.float32)
    dqw = tl.full((ROWS_T, BLOCK), 0., tl.float32)
    dkw = tl.full((ROWS_T, BLOCK), 0., tl.float32)
    stride_t = tl.num_programs(0) * ROWS_T
    for first in range(tl.program_id(0) * ROWS_T, T, stride_t):
        t = first + tl.arange(0, ROWS_T)
        mask = (t[:, None] < T) & col_mask[None, :]
        q_idx = (t.to(tl.int64) * (3 * H) + h)[:, None] * D + col[None, :]
        k_idx = q_idx + H * D
        v_idx = q_idx + 2 * H * D

        q = tl.load(QKV + q_idx, mask, 0.).to(tl.float32)
        q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / D + QEps)
        q_y = q * q_scale[:, None]
        q_grad = tl.load(DOut + q_idx, mask, 0.).to(tl.float32)
        q_weighted = q_grad * qw[None, :]
        q_dot = tl.sum(q_weighted * q_y, axis=1) / D
        dq = q_scale[:, None] * (q_weighted - q_y * q_dot[:, None])
        tl.store(DQKV + q_idx, dq, mask)
        dqw += q_grad * q_y

        k = tl.load(QKV + k_idx, mask, 0.).to(tl.float32)
        k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / D + KEps)
        k_y = k * k_scale[:, None]
        k_grad = tl.load(DOut + k_idx, mask, 0.).to(tl.float32)
        k_weighted = k_grad * kw[None, :]
        k_dot = tl.sum(k_weighted * k_y, axis=1) / D
        dk = k_scale[:, None] * (k_weighted - k_y * k_dot[:, None])
        tl.store(DQKV + k_idx, dk, mask)
        dkw += k_grad * k_y

        dv = tl.load(DOut + v_idx, mask, 0.)
        tl.store(DQKV + v_idx, dv, mask)

    out_row = (tl.program_id(0).to(tl.int64) * H + h) * D + col
    tl.store(DQW + out_row, tl.sum(dqw, axis=0), col_mask)
    tl.store(DKW + out_row, tl.sum(dkw, axis=0), col_mask)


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
    ) -> torch.Tensor:
        use_inplace = inplace and ctx is None
        out = qkv if use_inplace else torch.empty_like(qkv)
        t_dim, _, h_dim, d_dim = qkv.shape
        block, rows_t, warps = _rms_norm_tile(d_dim)
        if t_dim and h_dim and d_dim:
            _qk_rms_norm_fwd[(triton.cdiv(t_dim, rows_t), h_dim)](
                qkv, q_weight, k_weight, out, q_eps, k_eps, t_dim, h_dim, d_dim, block, rows_t,
                not use_inplace, num_warps=warps,
            )
        if ctx is not None:
            ctx.save_for_backward(qkv, q_weight, k_weight)
            ctx.tile = block, rows_t, warps
            ctx.eps = q_eps, k_eps
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        (dout,) = grad_outputs
        qkv, q_weight, k_weight = ctx.saved_tensors
        t_dim, _, h_dim, d_dim = qkv.shape
        block, rows_t, warps = ctx.tile
        q_eps, k_eps = ctx.eps
        total_programs = _rms_norm_bwd_programs(t_dim * h_dim, rows_t, qkv.device)
        t_programs = max(1, min(triton.cdiv(t_dim, rows_t), max(1, total_programs // max(1, h_dim)))) if t_dim else 0
        dqkv = torch.empty_like(qkv)
        dqw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
        dkw = qkv.new_empty((t_programs * h_dim, d_dim), dtype=torch.float32)
        if t_programs and h_dim and d_dim:
            _qk_rms_norm_bwd[(t_programs, h_dim)](
                qkv, q_weight, k_weight, dout.contiguous(), dqkv, dqw, dkw, q_eps, k_eps,
                t_dim, h_dim, d_dim, block, rows_t, num_warps=warps,
            )
        return dqkv, dqw.sum(0).to(q_weight.dtype), dkw.sum(0).to(k_weight.dtype), None, None, None


def qk_rms_norm(
    qkv: torch.Tensor,
    q_layer: torch.nn.RMSNorm,
    k_layer: torch.nn.RMSNorm,
    *,
    inplace: bool = False,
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
        return _FusedQKRMSNorm.apply(qkv_c, q_weight, k_weight, q_eps, k_eps, False)
    return _FusedQKRMSNorm.forward(None, qkv_c, q_weight, k_weight, q_eps, k_eps, inplace)
