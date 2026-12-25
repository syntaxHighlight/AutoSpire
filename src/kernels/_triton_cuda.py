"""CUDA-tuned Triton kernels for SwiGLU, grouped linear, and minGRU affine scan."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from kernels.torch_device import pack_indices_to_device
from kernels.torch_scene_attention import PackedAttention, PackedSelfAttention


@triton.jit
def _swiglu_kernel(X, Y, DX, M, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    src = rows64[:, None] * (2 * D) + cols64[None, :]
    idx = rows64[:, None] * D + cols64[None, :]
    gate = tl.load(X + src, mask, 0.).to(tl.float32)
    up = tl.load(X + src + D, mask, 0.).to(tl.float32)
    sig = tl.sigmoid(gate)
    # Keep both BF16 roundings from silu(gate) * up and its product rule.
    silu = (gate * sig).to(tl.bfloat16).to(tl.float32)
    if DX is None:
        tl.store(Y + idx, silu * up, mask)
    else:
        dy = tl.load(Y + idx, mask, 0.).to(tl.float32)
        product = (dy * up).to(tl.bfloat16).to(tl.float32)
        tl.store(DX + src, product * sig * (1. + gate * (1. - sig)), mask)
        tl.store(DX + src + D, dy * silu, mask)


def _swiglu_config(
    width: int, *, backward: bool, sm_major: int | None = None,
) -> tuple[int, int, int]:
    _ = sm_major
    if width <= 256:
        cols = triton.next_power_of_2(width)
        return 1024 // cols, cols, 4
    # Keep both halves of wide FFN rows (672/960/1024) in a single CTA across SM89/SM90/SM120:
    # splitting 1024-wide rows into 512-wide chunks regressed SM120 by +6.3% on round-3072.
    if width <= 1024:
        return (1 if backward else 2), 1024, 8
    # For H > 1024 (e.g. 1280, 1536, 2048), avoid wasting most of a trailing 1024-wide CTA.
    cols = 512 if width % 512 == 0 else (256 if width % 256 == 0 else 1024)
    if cols == 256:
        return (2 if backward else 4), 256, 4
    if cols == 512:
        return (1 if backward else 2), 512, 4
    return (1 if backward else 2), 1024, 8


def _launch_swiglu(x: torch.Tensor, y: torch.Tensor, dx: torch.Tensor | None) -> None:
    if not y.numel():
        return
    width = y.shape[-1]
    count = y.numel() // width
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else None
    rows, cols, warps = _swiglu_config(width, backward=dx is not None, sm_major=sm_major)
    grid = (triton.cdiv(count, rows), triton.cdiv(width, cols))
    _swiglu_kernel[grid](x, y, dx, count, width, rows, cols, num_warps=warps)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if ctx is not None:
            ctx.save_for_backward(x)
        result = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        _launch_swiglu(x, result, None)
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        (dy,) = grad_outputs
        dx = torch.empty_like(x)
        _launch_swiglu(x, dy.contiguous(), dx)
        return dx


def swiglu(projected: torch.Tensor) -> torch.Tensor:
    if projected.dtype != torch.bfloat16 or projected.shape[-1] % 2:
        raise ValueError("SwiGLU requires concatenated BF16 gate and up projections")
    x = projected.contiguous()
    return _SwiGLU.apply(x) if torch.is_grad_enabled() else _SwiGLU.forward(None, x)


@triton.jit
def _linear_swiglu(
    X, Weight, Bias, Projected, Out, M, K: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SAVE_PROJ: tl.constexpr,
    HAS_BIAS: tl.constexpr = True,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    gate = tl.full((BM, BN), 0., tl.float32)
    up = tl.full((BM, BN), 0., tl.float32)
    for block in range(K // BK):
        k = (block * BK + tl.arange(0, BK)).to(tl.int64)
        x = tl.load(X + rows64[:, None] * K + k[None, :], rows[:, None] < M, 0.)
        w = cols64[None, :] * K + k[:, None]
        gate = tl.dot(x, tl.load(Weight + w, cols[None, :] < D, 0.), gate)
        up = tl.dot(x, tl.load(Weight + w + D * K, cols[None, :] < D, 0.), up)

    # Match the bias and SiLU roundings of separate BF16 addmm and SwiGLU.
    # The backward pass needs both halves, but forward never reloads them.
    if HAS_BIAS:
        g = (gate + tl.load(Bias + cols64, cols < D, 0.)[None, :]).to(tl.bfloat16)
        u = (up + tl.load(Bias + cols64 + D, cols < D, 0.)[None, :]).to(tl.bfloat16)
    else:
        g = gate.to(tl.bfloat16)
        u = up.to(tl.bfloat16)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    if SAVE_PROJ:
        pos = rows64[:, None] * (D * 2) + cols64[None, :]
        tl.store(Projected + pos, g, mask)
        tl.store(Projected + pos + D, u, mask)
    value = g.to(tl.float32)
    silu = (value * tl.sigmoid(value)).to(tl.bfloat16)
    tl.store(Out + rows64[:, None] * D + cols64[None, :], silu * u, mask)


@triton.jit
def _swiglu_projection_bwd(
    Grad, Weight, Projected, DZ, DB, M, K: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr = True,
):
    # Fuse the input gradient of the output projection with the SwiGLU
    # derivative. Each tile also contributes one FP32 bias partial per column.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    acc = tl.full((BM, BN), 0., tl.float32)
    for block in range(K // BK):
        k = (block * BK + tl.arange(0, BK)).to(tl.int64)
        grad = tl.load(Grad + rows64[:, None] * K + k[None, :], rows[:, None] < M, 0.)
        w = tl.load(Weight + k[:, None] * D + cols64[None, :], cols[None, :] < D, 0.)
        acc = tl.dot(grad, w, acc)

    pos = rows64[:, None] * (D * 2) + cols64[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    gate = tl.load(Projected + pos, mask, 0.).to(tl.float32)
    up = tl.load(Projected + pos + D, mask, 0.).to(tl.float32)
    dy = acc.to(tl.bfloat16).to(tl.float32)
    sig = tl.sigmoid(gate)
    product = (dy * up).to(tl.bfloat16).to(tl.float32)
    dg = (product * sig * (1. + gate * (1. - sig))).to(tl.bfloat16)
    du = (dy * (gate * sig).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(DZ + pos, dg, mask)
    tl.store(DZ + pos + D, du, mask)
    if HAS_BIAS:
        partial = DB + tl.program_id(0).to(tl.int64) * (D * 2) + cols64
        tl.store(partial, tl.sum(dg.to(tl.float32), axis=0), cols < D)
        tl.store(partial + D, tl.sum(du.to(tl.float32), axis=0), cols < D)


class _TrainingFFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, wi, bi, wo, bo):
        rows, width = x.shape
        hidden = wi.shape[0] // 2
        projected = x.new_empty((rows, 2 * hidden))
        out = x.new_empty((rows, hidden))
        has_bi = bi is not None
        if rows > 0 and hidden > 0:
            grid = (triton.cdiv(rows, 64), triton.cdiv(hidden, 64))
            _linear_swiglu[grid](
                x, wi, bi if has_bi else x, projected, out, rows, width, hidden, 64, 64, 64, True, has_bi,
                num_warps=4, num_stages=2,
            )
        ctx.has_bi = has_bi
        ctx.has_bo = bo is not None
        ctx.save_for_backward(x, wi, wo, projected, out)
        return torch.nn.functional.linear(out, wo, bo)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> tuple[torch.Tensor | None, ...]:
        x, wi, wo, projected, out = ctx.saved_tensors
        dy = grads[0].contiguous()
        rows, width = dy.shape
        hidden = wo.shape[1]
        dz = torch.empty_like(projected)
        has_bi = ctx.has_bi
        if rows > 0 and hidden > 0:
            bm, bn, stages = (64, 128, 2) if rows > 36864 else (128, 32, 3)
            grid = (triton.cdiv(rows, bm), triton.cdiv(hidden, bn))
            db = dy.new_empty((grid[0], 2 * hidden), dtype=torch.float32) if has_bi else dy
            _swiglu_projection_bwd[grid](
                dy, wo, projected, dz, db, rows, width, hidden, bm, bn, 32, has_bi,
                num_warps=4, num_stages=stages,
            )
            dbi = db.sum(0).to(dy.dtype) if has_bi else None
        else:
            dbi = dy.new_zeros((2 * hidden,)) if has_bi else None
        dbo = dy.sum(0) if ctx.has_bo else None
        return dz @ wi, dz.T @ x, dbi, dy.T @ out, dbo


def training_ffn(
    x: torch.Tensor,
    wi: torch.Tensor,
    bi: torch.Tensor | None,
    wo: torch.Tensor,
    bo: torch.Tensor | None,
) -> torch.Tensor:
    return _TrainingFFN.apply(x, wi, bi, wo, bo)


def triton_linear_swiglu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused inference linear + SwiGLU for non-expert BF16 FFN layers."""
    rows, width = x.shape
    if weight.shape[0] % 2 or width % 32:
        raise ValueError("triton_linear_swiglu requires even output width and K divisible by 32")
    hidden = weight.shape[0] // 2
    out = x.new_empty((rows, hidden))
    if rows == 0 or hidden == 0:
        return out
    has_bias = bias is not None
    bias_ptr = bias if bias is not None else x
    grid = (triton.cdiv(rows, 64), triton.cdiv(hidden, 64))
    _linear_swiglu[grid](
        x, weight, bias_ptr, out, out, rows, width, hidden, 64, 64, 32, False, has_bias,
        num_warps=4, num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 1. MinGRU affine scan with FP32 carry and FP32 adjoint
# ---------------------------------------------------------------------------

@triton.jit
def _trace_affine_fwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr, final_ptr, saved_ptr, keep_ptr,
    T, D,
    BLOCK_D: tl.constexpr, INTERLEAVED: tl.constexpr = False,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D
    s_idx = pid_b * D + offs_d
    h = tl.load(s_ptr + s_idx, mask=mask, other=0.0)
    base = pid_b * T * D + offs_d
    for t in range(T):
        idx = base + t * D
        proj_idx = 2 * idx - offs_d if INTERLEAVED else idx
        g = tl.load(g_ptr + proj_idx, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + proj_idx, mask=mask, other=0.0).to(tl.float32)
        a = tl.sigmoid(-g)
        z = tl.sigmoid(g)
        p = tl.where(c >= 0.0, c + 0.5, tl.sigmoid(c))
        h = z * p + a * h
        if keep_ptr is not None:
            k = tl.load(keep_ptr + pid_b * T + t)
            h = h * k
        tl.store(h_ptr + idx, h, mask=mask)
        if saved_ptr is not None:
            tl.store(saved_ptr + idx, h, mask=mask)
    if final_ptr is not None:
        tl.store(final_ptr + s_idx, h, mask=mask)


@triton.jit
def _trace_affine_bwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr, dh_ptr, dfinal_ptr,
    dg_ptr, dc_ptr, ds_ptr, keep_ptr,
    T, D,
    BLOCK_D: tl.constexpr, INTERLEAVED: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D
    s_idx = pid_b * D + offs_d
    adj = tl.zeros([BLOCK_D], dtype=tl.float32)
    if dfinal_ptr is not None:
        adj = tl.load(dfinal_ptr + s_idx, mask=mask, other=0.0)
    base = pid_b * T * D + offs_d
    for rev in range(T):
        t = T - 1 - rev
        idx = base + t * D
        proj_idx = 2 * idx - offs_d if INTERLEAVED else idx
        g = tl.load(g_ptr + proj_idx, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + proj_idx, mask=mask, other=0.0).to(tl.float32)
        if t == 0:
            prev = tl.load(s_ptr + s_idx, mask=mask, other=0.0)
        else:
            prev = tl.load(h_ptr + idx - D, mask=mask, other=0.0).to(tl.float32)
        a = tl.sigmoid(-g)
        z = tl.sigmoid(g)
        sig_c = tl.sigmoid(c)
        pos = c >= 0.0
        p = tl.where(pos, c + 0.5, sig_c)
        if dh_ptr is not None:
            adj += tl.load(dh_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if keep_ptr is not None:
            k = tl.load(keep_ptr + pid_b * T + t)
            adj = adj * k
        dg = adj * z * a * (p - prev)
        dc = adj * z * tl.where(pos, 1.0, sig_c * (1.0 - sig_c))
        tl.store(dg_ptr + idx, dg, mask=mask)
        tl.store(dc_ptr + idx, dc, mask=mask)
        adj = adj * a
    tl.store(ds_ptr + s_idx, adj, mask=mask)


class _TritonAffineScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
        keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, width = gate.shape
        # The two chunks of a fused gate/candidate projection share one row stride.
        interleaved = gate.stride() == candidate.stride() == (steps * 2 * width, 2 * width, 1)
        g, c = (gate, candidate) if interleaved else (gate.contiguous(), candidate.contiguous())
        s = state.contiguous()
        k = keep.contiguous() if keep is not None else None
        hidden = g.new_empty(g.shape)
        final = torch.empty_like(s)
        # The gate VJP subtracts the previous carry from the candidate. Saving
        # a rounded carry can cancel a small but representable derivative.
        saved = g.new_empty(g.shape, dtype=torch.float32) if ctx is not None and g.dtype == torch.bfloat16 else None
        block_d = 128
        _trace_affine_fwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, final, saved, k, steps, width, BLOCK_D=block_d, INTERLEAVED=interleaved,
        )
        if ctx is not None:
            ctx.interleaved = interleaved
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(g, c, s, hidden if saved is None else saved, k)
        return hidden, final

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        grad_output, grad_final = grad_outputs
        g, c, s, hidden, k = ctx.saved_tensors
        dh = grad_output.contiguous() if grad_output is not None else None
        dfinal = grad_final.contiguous() if grad_final is not None else None
        batch, steps, width = g.shape
        dg = g.new_empty(g.shape)
        dc = c.new_empty(c.shape)
        ds = torch.empty_like(s)
        block_d = 128
        _trace_affine_bwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, dh, dfinal, dg, dc, ds, k, steps, width, BLOCK_D=block_d, INTERLEAVED=ctx.interleaved,
        )
        return dg, dc, ds, None


def triton_affine_scan(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    *, keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.is_grad_enabled() or not (gate.requires_grad or candidate.requires_grad or state.requires_grad):
        return _TritonAffineScan.forward(None, gate, candidate, state, keep)
    return _TritonAffineScan.apply(gate, candidate, state, keep)


@triton.jit
def _grouped_linear_tile(
    X, W, BIAS, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr = True,
):
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    expert64 = expert.to(tl.int64)
    w_base = W + expert64 * stride_wg
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        a = tl.load(
            X + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
            mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0,
        )
        b = tl.load(
            w_base + offs_k64[:, None] * stride_wk + offs_n64[None, :] * stride_wn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0,
        )
        acc = tl.dot(a, b, acc)
    if HAS_BIAS:
        bias = tl.load(BIAS + expert64 * stride_bg + offs_n64 * stride_bn, mask=offs_n < N, other=0.0)
        return acc + bias[None, :]
    return acc


@triton.jit
def _triton_grouped_linear_fwd(
    X, W, BIAS, GROUP_IDS, EXPERT_IDS, OUT,
    M, K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SWIGLU: tl.constexpr = False,
    HAS_BIAS: tl.constexpr = True,
):
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    first = tl.load(GROUP_IDS + m_start)
    last = tl.load(GROUP_IDS + tl.minimum(m_start + BLOCK_M, M) - 1)

    # Only tiles crossing a character boundary need additional products.
    if SWIGLU:
        out = _grouped_linear_swiglu_tile(
            X, W, BIAS, tl.load(EXPERT_IDS + first), offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
            BLOCK_M, BLOCK_N, BLOCK_K, HAS_BIAS,
        )
    else:
        out = _grouped_linear_tile(
            X, W, BIAS, tl.load(EXPERT_IDS + first), offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
            BLOCK_M, BLOCK_N, BLOCK_K, HAS_BIAS,
        )
    if first != last:
        row_g = tl.load(GROUP_IDS + offs_m, mask=m_mask, other=-1)
        for g in range(first + 1, last + 1):
            if SWIGLU:
                tile = _grouped_linear_swiglu_tile(
                    X, W, BIAS, tl.load(EXPERT_IDS + g), offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
                    BLOCK_M, BLOCK_N, BLOCK_K, HAS_BIAS,
                )
            else:
                tile = _grouped_linear_tile(
                    X, W, BIAS, tl.load(EXPERT_IDS + g), offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
                    BLOCK_M, BLOCK_N, BLOCK_K, HAS_BIAS,
                )
            out = tl.where((row_g == g)[:, None], tile, out)
    tl.store(
        OUT + offs_m.to(tl.int64)[:, None] * N + offs_n.to(tl.int64)[None, :],
        out,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


def _grouped_linear_config(m: int, k: int, n: int, *, sm_major: int = 8) -> tuple[int, int, int, int, int]:
    # SM90/SM120 benefit from BLOCK_K=64 + 3-4 stage pipelining when K is divisible by 64,
    # plus smaller (32, 64) tiles on short Actor buckets to saturate wide SM counts.
    if sm_major >= 9 and k % 64 == 0:
        if n > k:
            return 64, 128, 64, 4, 3
        if m <= 1024 and n <= 512:
            return 32, 64, 64, 4, 4
        if n <= 384:
            return 64, 64, 64, 4, 3
        return 64, 128, 64, 4, 3
    # L4 BF16 Actor buckets, measured with both one and six active experts.
    if n > k:
        return 64, 128, 32, 4, 2
    return 64, 64, (64 if m < 2048 else 32), 4, 2


def triton_grouped_linear(
    x: torch.Tensor,
    w_t: torch.Tensor,
    bias: torch.Tensor | None,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Select the frozen weight and optional bias at expert_ids[group_ids[m]] for each row m.

    Assumes ``group_ids`` is monotonically non-decreasing (rows sorted by character).
    Pass strides through so the frozen [expert, output, input] storage can be
    transposed as a view without materializing another weight table at replay.
    """
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    out = x.new_empty((m_dim, n_dim))
    if m_dim == 0 or n_dim == 0:
        return out
    if bias is not None:
        bias_ptr, bias_strides, has_bias = bias, bias.stride(), True
    else:
        bias_ptr, bias_strides, has_bias = x, (0, 0), False
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    block_m, block_n, block_k, warps, stages = _grouped_linear_config(m_dim, k_dim, n_dim, sm_major=sm_major)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, bias_ptr, group_ids, expert_ids, out,
        m_dim, k_dim, n_dim, *x.stride(), *w_t.stride(), *bias_strides,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, HAS_BIAS=has_bias,
        num_warps=warps, num_stages=stages,
    )
    return out


@triton.jit
def _grouped_linear_swiglu_tile(
    X, W, BIAS, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, D: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr = True,
):
    gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    expert64 = expert.to(tl.int64)
    w_base = W + expert64 * stride_wg
    n_mask = offs_n < D
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        k_mask = offs_k < K
        a = tl.load(
            X + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        )
        w_off = offs_k64[:, None] * stride_wk + offs_n64[None, :] * stride_wn
        bg = tl.load(w_base + w_off, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        bu = tl.load(w_base + w_off + D * stride_wn, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        gate = tl.dot(a, bg, gate)
        up = tl.dot(a, bu, up)
    if HAS_BIAS:
        b_base = BIAS + expert64 * stride_bg
        bg_bias = tl.load(b_base + offs_n64 * stride_bn, mask=n_mask, other=0.0)
        bu_bias = tl.load(b_base + (offs_n64 + D) * stride_bn, mask=n_mask, other=0.0)
        g = (gate + bg_bias[None, :]).to(tl.bfloat16)
        u = (up + bu_bias[None, :]).to(tl.bfloat16)
    else:
        g = gate.to(tl.bfloat16)
        u = up.to(tl.bfloat16)
    gv = g.to(tl.float32)
    silu = (gv * tl.sigmoid(gv)).to(tl.bfloat16)
    return silu * u


def triton_grouped_linear_swiglu(
    x: torch.Tensor,
    w_t: torch.Tensor,
    bias: torch.Tensor | None,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Fused grouped linear + SwiGLU for Actor inference, avoiding the [M, 2*D] DRAM round-trip."""
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    if n_dim % 2:
        raise ValueError("triton_grouped_linear_swiglu requires even output width (gate + up)")
    d_dim = n_dim // 2
    out = x.new_empty((m_dim, d_dim))
    if m_dim == 0 or d_dim == 0:
        return out
    if bias is not None:
        bias_ptr, bias_strides, has_bias = bias, bias.stride(), True
    else:
        bias_ptr, bias_strides, has_bias = x, (0, 0), False
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    if sm_major >= 9 and k_dim % 64 == 0:
        block_m, block_n, block_k = (64, 64, 64)
    else:
        block_m, block_n, block_k = (64, 128, 32) if m_dim <= 1024 else (64, 64, 32)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(d_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, bias_ptr, group_ids, expert_ids, out,
        m_dim, k_dim, d_dim, *x.stride(), *w_t.stride(), *bias_strides,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SWIGLU=True, HAS_BIAS=has_bias,
        num_warps=4, num_stages=3,
    )
    return out


def _next_pow2_ge16(value: int) -> int:
    n = 16
    while n < value:
        n <<= 1
    return n




@triton.jit
def _triton_scene_attn_fwd(
    Q, K, V, Out, LSE,
    Q_OFFSETS, K_OFFSETS, TILE_SCENE, TILE_START,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    scene = tl.load(TILE_SCENE + tile_id)
    k_begin = tl.load(K_OFFSETS + scene)
    k_end = tl.load(K_OFFSETS + scene + 1)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    offs_d64 = offs_d.to(tl.int64)
    q_mask = offs_m < q_end
    d_mask = offs_d < HEAD_DIM
    q_ptrs = Q + offs_m64[:, None] * stride_qt + head_id * stride_qh + offs_d64[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for k_start in range(k_begin, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        k_mask = offs_n < k_end
        k_ptrs = K + offs_n64[:, None] * stride_kt + head_id * stride_kh + offs_d64[None, :] * stride_kd
        v_ptrs = V + offs_n64[:, None] * stride_vt + head_id * stride_vh + offs_d64[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        else:
            qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(k_mask[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if IS_FP32:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out_val = tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0).to(Q.dtype.element_ty)
    o_ptrs = Out + offs_m64[:, None] * stride_ot + head_id * stride_oh + offs_d64[None, :] * stride_od
    tl.store(o_ptrs, out_val, mask=q_mask[:, None] & d_mask[None, :])
    lse_val = m_i + tl.log(l_i)
    tl.store(LSE + offs_m64 * stride_lt + head_id * stride_lh, lse_val, mask=q_mask)


@triton.jit
def _triton_scene_attn_bwd_dq(
    Q, K, V, DO, OUT, LSE, DELTA, DQ,
    Q_OFFSETS, K_OFFSETS, TILE_SCENE, TILE_START,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
    stride_dqt, stride_dqh, stride_dqd,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    scene = tl.load(TILE_SCENE + tile_id)
    k_begin = tl.load(K_OFFSETS + scene)
    k_end = tl.load(K_OFFSETS + scene + 1)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    offs_d64 = offs_d.to(tl.int64)
    q_mask = offs_m < q_end
    d_mask = offs_d < HEAD_DIM
    q = tl.load(Q + offs_m64[:, None] * stride_qt + head_id * stride_qh + offs_d64[None, :] * stride_qd,
                mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    do = tl.load(DO + offs_m64[:, None] * stride_dot + head_id * stride_doh + offs_d64[None, :] * stride_dod,
                 mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    lse = tl.load(LSE + offs_m64 * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
    # This program owns all D lanes of each Q row. Reuse DO here and publish
    # the FP32 row reductions once for the subsequent dK/dV launch.
    out = tl.load(OUT + offs_m64[:, None] * stride_ot + head_id * stride_oh + offs_d64[None, :] * stride_od,
                  mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    delta = tl.sum(out.to(tl.float32) * do.to(tl.float32), axis=1)
    tl.store(DELTA + offs_m64 * stride_lt + head_id * stride_lh, delta, mask=q_mask)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    for k_start in range(k_begin, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        k_mask = offs_n < k_end
        k = tl.load(K + offs_n64[:, None] * stride_kt + head_id * stride_kh + offs_d64[None, :] * stride_kd,
                    mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(V + offs_n64[:, None] * stride_vt + head_id * stride_vh + offs_d64[None, :] * stride_vd,
                    mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dp = tl.dot(do, tl.trans(v))
        p = tl.where(k_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * sm_scale
        if IS_FP32:
            dq += tl.dot(ds, k, input_precision="ieee")
        else:
            dq += tl.dot(ds.to(k.dtype), k)

    tl.store(
        DQ + offs_m64[:, None] * stride_dqt + head_id * stride_dqh + offs_d64[None, :] * stride_dqd,
        dq.to(DQ.dtype.element_ty),
        mask=q_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _triton_scene_attn_bwd_dkv(
    Q, K, V, DO, LSE, DELTA, DK, DV,
    Q_OFFSETS, K_OFFSETS, TILE_SCENE, TILE_START,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
    stride_lt, stride_lh,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    scene = tl.load(TILE_SCENE + tile_id)
    q_begin = tl.load(Q_OFFSETS + scene)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    k_end = tl.load(K_OFFSETS + scene + 1)
    k_start = tl.load(TILE_START + tile_id)

    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_n64 = offs_n.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    offs_d64 = offs_d.to(tl.int64)
    k_mask = offs_n < k_end
    d_mask = offs_d < HEAD_DIM
    k = tl.load(K + offs_n64[:, None] * stride_kt + head_id * stride_kh + offs_d64[None, :] * stride_kd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)
    v = tl.load(V + offs_n64[:, None] * stride_vt + head_id * stride_vh + offs_d64[None, :] * stride_vd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for q_start in range(q_begin, q_end, BLOCK_M):
        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_m64 = offs_m.to(tl.int64)
        q_mask = offs_m < q_end
        q = tl.load(Q + offs_m64[:, None] * stride_qt + head_id * stride_qh + offs_d64[None, :] * stride_qd,
                    mask=q_mask[:, None] & d_mask[None, :], other=0.0)
        do = tl.load(DO + offs_m64[:, None] * stride_dot + head_id * stride_doh + offs_d64[None, :] * stride_dod,
                     mask=q_mask[:, None] & d_mask[None, :], other=0.0)
        lse = tl.load(LSE + offs_m64 * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
        delta = tl.load(DELTA + offs_m64 * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dp = tl.dot(do, tl.trans(v))
        p = tl.where(q_mask[:, None] & k_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * sm_scale
        if IS_FP32:
            dv += tl.dot(tl.trans(p), do, input_precision="ieee")
            dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
        else:
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    tl.store(
        DK + offs_n64[:, None] * stride_dkt + head_id * stride_dkh + offs_d64[None, :] * stride_dkd,
        dk.to(DK.dtype.element_ty),
        mask=k_mask[:, None] & d_mask[None, :],
    )
    tl.store(
        DV + offs_n64[:, None] * stride_dvt + head_id * stride_dvh + offs_d64[None, :] * stride_dvd,
        dv.to(DV.dtype.element_ty),
        mask=k_mask[:, None] & d_mask[None, :],
    )


def _unit_inner_stride(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


class AttentionTile(NamedTuple):
    rows: int = 32
    columns: int = 32
    warps: int = 4
    stages: int = 3


_LEARNER_TILE = AttentionTile()
_SM90_BF16_LEARNER_TILE = AttentionTile(rows=64, columns=64, warps=4, stages=3)
_SM90_BF16_SHORT_QUERY_TILE = AttentionTile(rows=32, columns=64, warps=4, stages=3)


def _learner_attention_tile(
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    head_dim: int | None = None,
    max_query_len: int | None = None,
    max_key_len: int | None = None,
) -> AttentionTile:
    # On AutoSpire's ragged scenes (mostly 25-55 tokens) and SM120's 99 KiB/SM
    # shared-memory cap, 64x64 regressed scene_attn by +0.34s (+42% on bwd_dkv)
    # compared to 32x32. Keep 32x32 by default across GPUs; keep the tile-table
    # plumbing and FP32 head_dim>=128 stage clamp intact.
    _ = (device, dtype, head_dim, max_query_len, max_key_len)
    return _LEARNER_TILE


def _max_span_length(starts: tuple[int, ...]) -> int:
    if len(starts) < 2:
        return 0
    return int(np.diff(np.asarray(starts, dtype=np.int32)).max())


def _resolve_bound_tile(
    default_tile: AttentionTile,
    *,
    fixed_tile: bool,
    dtype: torch.dtype,
    head_dim: int,
) -> AttentionTile:
    if fixed_tile or default_tile == _LEARNER_TILE:
        return default_tile
    if dtype == torch.bfloat16 and head_dim <= 64:
        return default_tile
    return _LEARNER_TILE


def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_rows, heads, head_dim = q.shape
    out = torch.zeros_like(q) if padded else torch.empty_like(q)
    lse = torch.empty((total_rows, heads), dtype=torch.float32, device=q.device)
    if tile_count:
        block_d = _next_pow2_ge16(head_dim)
        is_fp32 = q.dtype == torch.float32
        fwd_stages = min(tile.stages, 2) if is_fp32 and block_d >= 128 else tile.stages
        _triton_scene_attn_fwd[(tile_count, heads)](
            q, k, v, out, lse, q_offsets, k_offsets, q_scene, q_start,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(), *lse.stride(),
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=fwd_stages,
            BLOCK_D=block_d, IS_FP32=is_fp32,
        )
    return out, lse


def _tiled_backward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grad_output: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor,
    q_scene: torch.Tensor, q_start: torch.Tensor, k_scene: torch.Tensor, k_start: torch.Tensor,
    tile: AttentionTile,
) -> None:
    do = _unit_inner_stride(grad_output.to(q.dtype))
    _, heads, head_dim = q.shape
    delta = torch.empty_like(lse)
    block_d = _next_pow2_ge16(head_dim)
    is_fp32 = q.dtype == torch.float32
    bwd_stages = min(tile.stages, 2) if is_fp32 and block_d >= 128 else tile.stages
    sm_scale = head_dim ** -0.5
    strides = (*q.stride(), *k.stride(), *v.stride(), *do.stride())
    if q_scene.numel():
        _triton_scene_attn_bwd_dq[(q_scene.numel(), heads)](
            q, k, v, do, out, lse, delta, dq, q_offsets, k_offsets, q_scene, q_start,
            *strides, *out.stride(), *lse.stride(), *dq.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=bwd_stages,
            BLOCK_D=block_d, IS_FP32=is_fp32,
        )
    if k_scene.numel():
        dkv_warps = max(tile.warps, 8) if tile.rows >= 64 and tile.columns >= 64 and block_d >= 64 else tile.warps
        _triton_scene_attn_bwd_dkv[(k_scene.numel(), heads)](
            q, k, v, do, lse, delta, dk, dv, q_offsets, k_offsets, k_scene, k_start,
            *strides, *lse.stride(), *dk.stride(), *dv.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=dkv_warps, num_stages=bwd_stages,
            BLOCK_D=block_d, IS_FP32=is_fp32,
        )


class _TritonSceneAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, qkv: torch.Tensor, offsets: torch.Tensor,
        q_scene: torch.Tensor, q_start: torch.Tensor, k_scene: torch.Tensor, k_start: torch.Tensor,
        active: int, tile: AttentionTile,
    ) -> torch.Tensor:
        ctx.padded = qkv.shape[0] > active
        ctx.tile = tile
        out, lse = _tiled_forward(
            *qkv.unbind(1), offsets, offsets, q_scene, q_start, tile, tile_count=q_scene.numel(), padded=ctx.padded,
        )
        ctx.save_for_backward(qkv, out, lse, offsets, q_scene, q_start, k_scene, k_start)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        qkv, out, lse, offsets, q_scene, q_start, k_scene, k_start = ctx.saved_tensors
        # The two launches own disjoint columns of each projected row. Keep the
        # views inside this autograd node so the linear VJP receives one buffer.
        dqkv = torch.zeros_like(qkv) if ctx.padded else torch.empty_like(qkv)
        _tiled_backward(
            *qkv.unbind(1), grad_output, out, lse, *dqkv.unbind(1),
            offsets, offsets, q_scene, q_start, k_scene, k_start, ctx.tile,
        )
        return dqkv, None, None, None, None, None, None, None


class _TritonSceneAttentionQKNormFn(torch.autograd.Function):
    """Fused QK-Norm + PackedSceneAttention avoiding V copy in fwd and dV copy in bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        q_eps: float,
        k_eps: float,
        offsets: torch.Tensor,
        q_scene: torch.Tensor,
        q_start: torch.Tensor,
        k_scene: torch.Tensor,
        k_start: torch.Tensor,
        active: int,
        tile: AttentionTile,
    ) -> torch.Tensor:
        from kernels._triton_learner import qk_rms_norm_split_fwd

        ctx.padded = qkv.shape[0] > active
        ctx.tile = tile
        ctx.eps = (q_eps, k_eps)
        qk = qk_rms_norm_split_fwd(qkv, q_weight, k_weight, q_eps, k_eps)
        q, k = qk.unbind(1)
        v = qkv[:, 2]
        out, lse = _tiled_forward(
            q, k, v, offsets, offsets, q_scene, q_start, tile, tile_count=q_scene.numel(), padded=ctx.padded,
        )
        ctx.save_for_backward(qkv, qk, q_weight, k_weight, out, lse, offsets, q_scene, q_start, k_scene, k_start)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        from kernels._triton_learner import qk_rms_norm_inplace_bwd

        (grad_output,) = grad_outputs
        qkv, qk, q_weight, k_weight, out, lse, offsets, q_scene, q_start, k_scene, k_start = ctx.saved_tensors
        q_eps, k_eps = ctx.eps
        dqkv = torch.zeros_like(qkv) if ctx.padded else torch.empty_like(qkv)
        _tiled_backward(
            qk[:, 0], qk[:, 1], qkv[:, 2], grad_output, out, lse, *dqkv.unbind(1),
            offsets, offsets, q_scene, q_start, k_scene, k_start, ctx.tile,
        )
        dqw, dkw = qk_rms_norm_inplace_bwd(qkv, q_weight, k_weight, dqkv, q_eps, k_eps)
        return dqkv, dqw, dkw, None, None, None, None, None, None, None, None, None


class _TritonTiledReadoutFn(torch.autograd.Function):
    """Readout can query a different number of rows from the key/value span."""

    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        q_offsets: torch.Tensor, k_offsets: torch.Tensor,
        q_scene: torch.Tensor, q_start: torch.Tensor, k_scene: torch.Tensor, k_start: torch.Tensor,
        active_queries: int, active_keys: int, tile: AttentionTile,
    ) -> torch.Tensor:
        q, k, v = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
        ctx.padded_queries = q.shape[0] > active_queries
        ctx.padded_keys = k.shape[0] > active_keys
        ctx.tile = tile
        out, lse = _tiled_forward(
            q, k, v, q_offsets, k_offsets, q_scene, q_start, tile, tile_count=q_scene.numel(), padded=ctx.padded_queries,
        )
        ctx.save_for_backward(q, k, v, out, lse, q_offsets, k_offsets, q_scene, q_start, k_scene, k_start)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        q, k, v, out, lse, q_offsets, k_offsets, q_scene, q_start, k_scene, k_start = ctx.saved_tensors
        dq = torch.zeros_like(q) if ctx.padded_queries else torch.empty_like(q)
        dk = torch.zeros_like(k) if ctx.padded_keys else torch.empty_like(k)
        dv = torch.zeros_like(v) if ctx.padded_keys else torch.empty_like(v)
        _tiled_backward(
            q, k, v, grad_output, out, lse, dq, dk, dv,
            q_offsets, k_offsets, q_scene, q_start, k_scene, k_start, ctx.tile,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def _build_tile_table(starts: tuple[int, ...], block: int) -> tuple[NDArray_i32, NDArray_i32]:
    starts_arr = np.asarray(starts, dtype=np.int32)
    lengths = np.diff(starts_arr)
    tiles_per_scene = (lengths + (block - 1)) // block
    total_tiles = int(tiles_per_scene.sum())
    if total_tiles == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    tile_scene = np.repeat(np.arange(lengths.size, dtype=np.int32), tiles_per_scene)
    tile_base = np.repeat(np.cumsum(tiles_per_scene, dtype=np.int32) - tiles_per_scene, tiles_per_scene)
    local_tile = np.arange(total_tiles, dtype=np.int32) - tile_base
    tile_start = starts_arr[tile_scene] + local_tile * block
    return tile_scene, tile_start


type NDArray_i32 = np.ndarray[Any, np.dtype[np.int32]]


def prepare_tiled_self_attention(
    starts: tuple[int, ...], *, device: torch.device, tile: AttentionTile | None = None,
) -> Callable[[], PackedSelfAttention]:
    """Share offsets and, for square tiles, tile indices across all QKV projections."""
    fixed_tile = tile is not None
    if tile is None:
        max_len = _max_span_length(starts)
        default_tile = _learner_attention_tile(device, max_query_len=max_len, max_key_len=max_len)
    else:
        default_tile = tile
    indices: tuple[NDArray_i32, ...] = (np.asarray(starts, dtype=np.int32), *_build_tile_table(starts, default_tile.rows))
    if default_tile.rows != default_tile.columns:
        indices = (*indices, *_build_tile_table(starts, default_tile.columns))

    def bind() -> PackedSelfAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        offsets, q_scene, q_start = parts[:3]
        k_scene, k_start = (q_scene, q_start) if default_tile.rows == default_tile.columns else parts[3:]
        bound_tables: dict[AttentionTile, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {
            default_tile: (q_scene, q_start, k_scene, k_start),
        }

        def attend(
            qkv: torch.Tensor,
            q_norm: torch.nn.RMSNorm | None = None,
            k_norm: torch.nn.RMSNorm | None = None,
        ) -> torch.Tensor:
            active_tile = _resolve_bound_tile(
                default_tile, fixed_tile=fixed_tile, dtype=qkv.dtype, head_dim=qkv.shape[-1],
            )
            tables = bound_tables.get(active_tile)
            if tables is None:
                extra: tuple[NDArray_i32, ...] = _build_tile_table(starts, active_tile.rows)
                if active_tile.rows != active_tile.columns:
                    extra = (*extra, *_build_tile_table(starts, active_tile.columns))
                extra_parts = pack_indices_to_device(extra, qkv.device, dtype=torch.int32)
                aq_scene, aq_start = extra_parts[:2]
                ak_scene, ak_start = (
                    (aq_scene, aq_start) if active_tile.rows == active_tile.columns else extra_parts[2:]
                )
                tables = (aq_scene, aq_start, ak_scene, ak_start)
                bound_tables[active_tile] = tables
            aq_scene, aq_start, ak_scene, ak_start = tables
            if q_norm is not None and k_norm is not None:
                q_eps = torch.finfo(torch.float32).eps if q_norm.eps is None else q_norm.eps
                k_eps = torch.finfo(torch.float32).eps if k_norm.eps is None else k_norm.eps
                qkv_c = qkv.contiguous()
                qw = q_norm.weight.contiguous()
                kw = k_norm.weight.contiguous()
                if torch.is_grad_enabled() and (qkv_c.requires_grad or qw.requires_grad or kw.requires_grad):
                    return _TritonSceneAttentionQKNormFn.apply(
                        qkv_c, qw, kw, q_eps, k_eps, offsets, aq_scene, aq_start, ak_scene, ak_start,
                        starts[-1], active_tile,
                    )
                from kernels._triton_learner import qk_rms_norm

                qkv_normed = qk_rms_norm(qkv_c, q_norm, k_norm, inplace=True)
                padded = qkv_normed.shape[0] > starts[-1]
                out, _ = _tiled_forward(
                    *qkv_normed.unbind(1), offsets, offsets, aq_scene, aq_start, active_tile,
                    tile_count=aq_scene.numel(), padded=padded,
                )
                return out
            return _TritonSceneAttentionFn.apply(
                qkv, offsets, aq_scene, aq_start, ak_scene, ak_start, starts[-1], active_tile,
            )

        attend.supports_qk_norm = True  # type: ignore[attr-defined]
        return attend

    return bind


def prepare_tiled_attention(
    query_starts: tuple[int, ...], key_starts: tuple[int, ...], *, device: torch.device,
    tile: AttentionTile | None = None,
) -> Callable[[], PackedAttention]:
    """Build host tiles now, deferring transfer to the thread owning the device stream."""
    fixed_tile = tile is not None
    if tile is None:
        default_tile = _learner_attention_tile(
            device, max_query_len=_max_span_length(query_starts), max_key_len=_max_span_length(key_starts),
        )
    else:
        default_tile = tile
    shared = query_starts is key_starts and default_tile.rows == default_tile.columns
    indices: tuple[NDArray_i32, ...] = (
        np.asarray(query_starts, dtype=np.int32), *_build_tile_table(query_starts, default_tile.rows),
    )
    if not shared:
        indices = (
            *indices, np.asarray(key_starts, dtype=np.int32), *_build_tile_table(key_starts, default_tile.columns),
        )

    def bind() -> PackedAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        q_offsets, q_scene, q_start = parts[:3]
        k_offsets, k_scene, k_start = parts[:3] if shared else parts[3:]
        bound_tables: dict[AttentionTile, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {
            default_tile: (q_scene, q_start, k_scene, k_start),
        }

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            active_tile = _resolve_bound_tile(
                default_tile, fixed_tile=fixed_tile, dtype=q.dtype, head_dim=q.shape[-1],
            )
            tables = bound_tables.get(active_tile)
            if tables is None:
                reuse_k = query_starts is key_starts and active_tile.rows == active_tile.columns
                extra: tuple[NDArray_i32, ...] = _build_tile_table(query_starts, active_tile.rows)
                if not reuse_k:
                    extra = (*extra, *_build_tile_table(key_starts, active_tile.columns))
                extra_parts = pack_indices_to_device(extra, q.device, dtype=torch.int32)
                aq_scene, aq_start = extra_parts[:2]
                ak_scene, ak_start = (aq_scene, aq_start) if reuse_k else extra_parts[2:]
                tables = (aq_scene, aq_start, ak_scene, ak_start)
                bound_tables[active_tile] = tables
            aq_scene, aq_start, ak_scene, ak_start = tables
            return _TritonTiledReadoutFn.apply(
                q, k, v, q_offsets, k_offsets, aq_scene, aq_start, ak_scene, ak_start,
                query_starts[-1], key_starts[-1], active_tile,
            )

        return attend

    return bind


