"""CUDA-tuned Triton kernels for packed varlen attention, segmented readout, and minGRU affine scan."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from kernels.torch_device import pack_indices_to_device
from kernels.torch_scene_attention import PackedAttention, PackedSelfAttention

_READOUT_BLOCK_K = 32


@triton.jit
def _swiglu_kernel(X, Y, DX, M, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    src = rows[:, None] * (2 * D) + cols[None, :]
    idx = rows[:, None] * D + cols[None, :]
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


def _swiglu_config(width: int, *, backward: bool) -> tuple[int, int, int]:
    # On L4, keep both halves of a 672-wide row in the same CTA. Splitting
    # the row across three CTAs revisits the same cache lines much later.
    if width > 256:
        return (1 if backward else 2), 1024, 8
    cols = triton.next_power_of_2(width)
    return 1024 // cols, cols, 4


def _launch_swiglu(x: torch.Tensor, y: torch.Tensor, dx: torch.Tensor | None) -> None:
    if not y.numel():
        return
    width = y.shape[-1]
    count = y.numel() // width
    rows, cols, warps = _swiglu_config(width, backward=dx is not None)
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
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    gate = tl.full((BM, BN), 0., tl.float32)
    up = tl.full((BM, BN), 0., tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.)
        w = cols[None, :] * K + k[:, None]
        gate = tl.dot(x, tl.load(Weight + w, cols[None, :] < D, 0.), gate)
        up = tl.dot(x, tl.load(Weight + w + D * K, cols[None, :] < D, 0.), up)

    # Match the bias and SiLU roundings of separate BF16 addmm and SwiGLU.
    # The backward pass needs both halves, but forward never reloads them.
    g = (gate + tl.load(Bias + cols, cols < D, 0.)[None, :]).to(tl.bfloat16)
    u = (up + tl.load(Bias + cols + D, cols < D, 0.)[None, :]).to(tl.bfloat16)
    pos = rows[:, None] * D * 2 + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    tl.store(Projected + pos, g, mask)
    tl.store(Projected + pos + D, u, mask)
    value = g.to(tl.float32)
    silu = (value * tl.sigmoid(value)).to(tl.bfloat16)
    tl.store(Out + rows[:, None] * D + cols[None, :], silu * u, mask)


@triton.jit
def _swiglu_projection_bwd(
    Grad, Weight, Projected, DZ, DB, M, K: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Fuse the input gradient of the output projection with the SwiGLU
    # derivative. Each tile also contributes one FP32 bias partial per column.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        grad = tl.load(Grad + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.)
        w = tl.load(Weight + k[:, None] * D + cols[None, :], cols[None, :] < D, 0.)
        acc = tl.dot(grad, w, acc)

    pos = rows[:, None] * D * 2 + cols[None, :]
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
    partial = DB + tl.program_id(0) * D * 2 + cols
    tl.store(partial, tl.sum(dg.to(tl.float32), axis=0), cols < D)
    tl.store(partial + D, tl.sum(du.to(tl.float32), axis=0), cols < D)


class _TrainingFFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, wi, bi, wo, bo):
        rows, width = x.shape
        hidden = wi.shape[0] // 2
        projected = x.new_empty((rows, 2 * hidden))
        out = x.new_empty((rows, hidden))
        grid = (triton.cdiv(rows, 128), triton.cdiv(hidden, 64))
        _linear_swiglu[grid](x, wi, bi, projected, out, rows, width, hidden, 128, 64, 32, num_warps=8, num_stages=3)
        ctx.save_for_backward(x, wi, wo, projected, out)
        return torch.nn.functional.linear(out, wo, bo)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> tuple[torch.Tensor, ...]:
        x, wi, wo, projected, out = ctx.saved_tensors
        dy = grads[0].contiguous()
        rows, width = dy.shape
        hidden = wo.shape[1]
        grid = (triton.cdiv(rows, 128), triton.cdiv(hidden, 32))
        dz = torch.empty_like(projected)
        db = dy.new_empty((grid[0], 2 * hidden), dtype=torch.float32)
        _swiglu_projection_bwd[grid](
            dy, wo, projected, dz, db, rows, width, hidden, 128, 32, 32, num_warps=4, num_stages=3,
        )
        return dz @ wi, dz.T @ x, db.sum(0).to(dy.dtype), dy.T @ out, dy.sum(0)


def training_ffn(
    x: torch.Tensor, wi: torch.Tensor, bi: torch.Tensor, wo: torch.Tensor, bo: torch.Tensor,
) -> torch.Tensor:
    return _TrainingFFN.apply(x, wi, bi, wo, bo)


def _next_pow2_ge16(value: int) -> int:
    n = 16
    while n < value:
        n <<= 1
    return n


# ---------------------------------------------------------------------------
# 1. MinGRU affine scan with FP32 carry and FP32 adjoint
# ---------------------------------------------------------------------------

@triton.jit
def _trace_affine_fwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr, final_ptr, saved_ptr,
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
        tl.store(h_ptr + idx, h, mask=mask)
        if saved_ptr is not None:
            tl.store(saved_ptr + idx, h, mask=mask)
    if final_ptr is not None:
        tl.store(final_ptr + s_idx, h, mask=mask)


def advance_interleaved(projected: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Scan [batch, time, gate | candidate] directly without materializing either half."""
    if projected.dtype != torch.float32 or initial.dtype != torch.float32:
        raise ValueError("interleaved scan requires float32 projections and carry")
    batch, steps, twice_width = projected.shape
    if twice_width % 2 or initial.shape != (batch, twice_width // 2):
        raise ValueError("interleaved projection shape must match the carry")
    width = twice_width // 2
    hidden = projected.new_empty((batch, steps, width), dtype=torch.float32)
    if not hidden.numel():
        return hidden
    projected = projected.contiguous()
    _trace_affine_fwd_kernel[(batch, triton.cdiv(width, 128))](
        projected, projected[..., width:], initial.contiguous(), hidden, None, None,
        steps, width, BLOCK_D=128, INTERLEAVED=True,
    )
    return hidden


@triton.jit
def _trace_affine_bwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr, dh_ptr, dfinal_ptr,
    dg_ptr, dc_ptr, ds_ptr,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, width = gate.shape
        # The two chunks of a fused gate/candidate projection share one row stride.
        interleaved = gate.stride() == candidate.stride() == (steps * 2 * width, 2 * width, 1)
        g, c = (gate, candidate) if interleaved else (gate.contiguous(), candidate.contiguous())
        s = state.contiguous()
        hidden = g.new_empty(g.shape)
        final = torch.empty_like(s)
        # The gate VJP subtracts the previous carry from the candidate. Saving
        # a rounded carry can cancel a small but representable derivative.
        saved = g.new_empty(g.shape, dtype=torch.float32) if ctx is not None and g.dtype == torch.bfloat16 else None
        block_d = 128
        _trace_affine_fwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, final, saved, steps, width, BLOCK_D=block_d, INTERLEAVED=interleaved,
        )
        if ctx is not None:
            ctx.interleaved = interleaved
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(g, c, s, hidden if saved is None else saved)
        return hidden, final

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        grad_output, grad_final = grad_outputs
        g, c, s, hidden = ctx.saved_tensors
        dh = grad_output.contiguous() if grad_output is not None else None
        dfinal = grad_final.contiguous() if grad_final is not None else None
        batch, steps, width = g.shape
        dg = g.new_empty(g.shape)
        dc = c.new_empty(c.shape)
        ds = torch.empty_like(s)
        block_d = 128
        _trace_affine_bwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, dh, dfinal, dg, dc, ds, steps, width, BLOCK_D=block_d, INTERLEAVED=ctx.interleaved,
        )
        return dg, dc, ds


def triton_affine_scan(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.is_grad_enabled() or not (gate.requires_grad or candidate.requires_grad or state.requires_grad):
        return _TritonAffineScan.forward(None, gate, candidate, state)
    return _TritonAffineScan.apply(gate, candidate, state)


# ---------------------------------------------------------------------------
# 2. Packed varlen self-attention and readout (zero-atomic bwd)
# ---------------------------------------------------------------------------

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
    head_id = tl.program_id(1)
    scene = tl.load(TILE_SCENE + tile_id)
    k_begin = tl.load(K_OFFSETS + scene)
    k_end = tl.load(K_OFFSETS + scene + 1)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < q_end
    d_mask = offs_d < HEAD_DIM
    q_ptrs = Q + offs_m[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for k_start in range(k_begin, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < k_end
        k_ptrs = K + offs_n[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd
        v_ptrs = V + offs_n[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd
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
    o_ptrs = Out + offs_m[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out_val, mask=q_mask[:, None] & d_mask[None, :])
    lse_val = m_i + tl.log(l_i)
    tl.store(LSE + offs_m * stride_lt + head_id * stride_lh, lse_val, mask=q_mask)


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
    head_id = tl.program_id(1)
    scene = tl.load(TILE_SCENE + tile_id)
    k_begin = tl.load(K_OFFSETS + scene)
    k_end = tl.load(K_OFFSETS + scene + 1)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < q_end
    d_mask = offs_d < HEAD_DIM
    q = tl.load(Q + offs_m[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd,
                mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    do = tl.load(DO + offs_m[:, None] * stride_dot + head_id * stride_doh + offs_d[None, :] * stride_dod,
                 mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    lse = tl.load(LSE + offs_m * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
    # This program owns all D lanes of each Q row. Reuse DO here and publish
    # the FP32 row reductions once for the subsequent dK/dV launch.
    out = tl.load(OUT + offs_m[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od,
                  mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    delta = tl.sum(out.to(tl.float32) * do.to(tl.float32), axis=1)
    tl.store(DELTA + offs_m * stride_lt + head_id * stride_lh, delta, mask=q_mask)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    for k_start in range(k_begin, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < k_end
        k = tl.load(K + offs_n[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
                    mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(V + offs_n[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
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
        DQ + offs_m[:, None] * stride_dqt + head_id * stride_dqh + offs_d[None, :] * stride_dqd,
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
    head_id = tl.program_id(1)
    scene = tl.load(TILE_SCENE + tile_id)
    q_begin = tl.load(Q_OFFSETS + scene)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    k_end = tl.load(K_OFFSETS + scene + 1)
    k_start = tl.load(TILE_START + tile_id)

    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    k_mask = offs_n < k_end
    d_mask = offs_d < HEAD_DIM
    k = tl.load(K + offs_n[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)
    v = tl.load(V + offs_n[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for q_start in range(q_begin, q_end, BLOCK_M):
        offs_m = q_start + tl.arange(0, BLOCK_M)
        q_mask = offs_m < q_end
        q = tl.load(Q + offs_m[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd,
                    mask=q_mask[:, None] & d_mask[None, :], other=0.0)
        do = tl.load(DO + offs_m[:, None] * stride_dot + head_id * stride_doh + offs_d[None, :] * stride_dod,
                     mask=q_mask[:, None] & d_mask[None, :], other=0.0)
        lse = tl.load(LSE + offs_m * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
        delta = tl.load(DELTA + offs_m * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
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
        DK + offs_n[:, None] * stride_dkt + head_id * stride_dkh + offs_d[None, :] * stride_dkd,
        dk.to(DK.dtype.element_ty),
        mask=k_mask[:, None] & d_mask[None, :],
    )
    tl.store(
        DV + offs_n[:, None] * stride_dvt + head_id * stride_dvh + offs_d[None, :] * stride_dvd,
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


def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_rows, heads, head_dim = q.shape
    out = torch.zeros_like(q) if padded else torch.empty_like(q)
    lse = torch.empty((total_rows, heads), dtype=torch.float32, device=q.device)
    if tile_count:
        _triton_scene_attn_fwd[(tile_count, heads)](
            q, k, v, out, lse, q_offsets, k_offsets, q_scene, q_start,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(), *lse.stride(),
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=tile.stages,
            BLOCK_D=_next_pow2_ge16(head_dim), IS_FP32=q.dtype == torch.float32,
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
    sm_scale = head_dim ** -0.5
    strides = (*q.stride(), *k.stride(), *v.stride(), *do.stride())
    if q_scene.numel():
        _triton_scene_attn_bwd_dq[(q_scene.numel(), heads)](
            q, k, v, do, out, lse, delta, dq, q_offsets, k_offsets, q_scene, q_start,
            *strides, *out.stride(), *lse.stride(), *dq.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=tile.stages,
            BLOCK_D=block_d, IS_FP32=is_fp32,
        )
    if k_scene.numel():
        _triton_scene_attn_bwd_dkv[(k_scene.numel(), heads)](
            q, k, v, do, lse, delta, dk, dv, q_offsets, k_offsets, k_scene, k_start,
            *strides, *lse.stride(), *dk.stride(), *dv.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=tile.stages,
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
    starts: tuple[int, ...], *, device: torch.device, tile: AttentionTile = _LEARNER_TILE,
) -> Callable[[], PackedSelfAttention]:
    """Share offsets and, for square tiles, tile indices across all QKV projections."""
    indices = (np.asarray(starts, dtype=np.int32), *_build_tile_table(starts, tile.rows))
    if tile.rows != tile.columns:
        indices = (*indices, *_build_tile_table(starts, tile.columns))

    def bind() -> PackedSelfAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        offsets, q_scene, q_start = parts[:3]
        k_scene, k_start = (q_scene, q_start) if tile.rows == tile.columns else parts[3:]

        def attend(qkv: torch.Tensor) -> torch.Tensor:
            return _TritonSceneAttentionFn.apply(qkv, offsets, q_scene, q_start, k_scene, k_start, starts[-1], tile)

        return attend

    return bind


def prepare_tiled_attention(
    query_starts: tuple[int, ...], key_starts: tuple[int, ...], *, device: torch.device,
    tile: AttentionTile = _LEARNER_TILE,
) -> Callable[[], PackedAttention]:
    """Build host tiles now, deferring transfer to the thread owning the device stream."""
    shared = query_starts is key_starts and tile.rows == tile.columns
    indices = (np.asarray(query_starts, dtype=np.int32), *_build_tile_table(query_starts, tile.rows))
    if not shared:
        indices = (*indices, np.asarray(key_starts, dtype=np.int32), *_build_tile_table(key_starts, tile.columns))

    def bind() -> PackedAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        q_offsets, q_scene, q_start = parts[:3]
        k_offsets, k_scene, k_start = parts[:3] if shared else parts[3:]

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return _TritonTiledReadoutFn.apply(
                q, k, v, q_offsets, k_offsets, q_scene, q_start, k_scene, k_start, query_starts[-1], key_starts[-1], tile,
            )

        return attend

    return bind


def triton_scene_attention_static(
    offsets: torch.Tensor,
    tile_scene: torch.Tensor,
    tile_start: torch.Tensor,
    tile_cap: int,
) -> PackedSelfAttention:
    """CUDA Graph inference over fixed-capacity index buffers, including padding."""

    def attend(qkv: torch.Tensor) -> torch.Tensor:
        out, _ = _tiled_forward(
            *qkv.unbind(1), offsets, offsets, tile_scene, tile_start, _LEARNER_TILE, tile_count=tile_cap, padded=True,
        )
        return out

    return attend


# ---------------------------------------------------------------------------
# 3. Thin segmented readout cross-attention (1 program per (query, head), zero-atomic bwd)
# ---------------------------------------------------------------------------

@triton.jit
def _triton_seg_readout_fwd(
    Q, K, V, Out, LSE,
    KEY_OFFSETS, QUERY_SCENE,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    UNIFORM_QUERIES: tl.constexpr,
):
    q_idx = tl.program_id(0)
    head_id = tl.program_id(1)
    if QUERY_SCENE is None:
        scene = q_idx // UNIFORM_QUERIES
    else:
        scene = tl.load(QUERY_SCENE + q_idx)
    k_start = tl.load(KEY_OFFSETS + scene)
    k_end = tl.load(KEY_OFFSETS + scene + 1)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q_vec = tl.load(Q + q_idx * stride_qt + head_id * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

    m_i = tl.full([], -float("inf"), dtype=tl.float32)
    l_i = tl.full([], 0.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for k_pos in range(k_start, k_end, BLOCK_K):
        offs_k = k_pos + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        k_blk = tl.load(
            K + offs_k[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
            mask=k_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            V + offs_k[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
            mask=k_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1) * sm_scale
        scores = tl.where(k_mask, scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.where(k_mask, tl.exp(scores - m_ij), 0.0)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        m_i = m_ij

    out_vec = tl.where(l_i > 0.0, acc / l_i, 0.0).to(Out.dtype.element_ty)
    tl.store(Out + q_idx * stride_ot + head_id * stride_oh + offs_d * stride_od, out_vec, mask=d_mask)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), 0.0)
    tl.store(LSE + q_idx * stride_lt + head_id * stride_lh, lse_val)


@triton.jit
def _triton_seg_readout_bwd_dq(
    Q, K, V, DO, OUT, LSE, DELTA, DQ,
    KEY_OFFSETS, QUERY_SCENE,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
    stride_dqt, stride_dqh, stride_dqd,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    q_idx = tl.program_id(0)
    head_id = tl.program_id(1)
    scene = tl.load(QUERY_SCENE + q_idx)
    k_start = tl.load(KEY_OFFSETS + scene)
    k_end = tl.load(KEY_OFFSETS + scene + 1)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q_vec = tl.load(Q + q_idx * stride_qt + head_id * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
    do_vec = tl.load(DO + q_idx * stride_dot + head_id * stride_doh + offs_d * stride_dod, mask=d_mask, other=0.0).to(tl.float32)
    lse_val = tl.load(LSE + q_idx * stride_lt + head_id * stride_lh)
    out_vec = tl.load(OUT + q_idx * stride_ot + head_id * stride_oh + offs_d * stride_od, mask=d_mask, other=0.0)
    delta_val = tl.sum(out_vec.to(tl.float32) * do_vec, axis=0)
    tl.store(DELTA + q_idx * stride_lt + head_id * stride_lh, delta_val)

    dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for k_pos in range(k_start, k_end, BLOCK_K):
        offs_k = k_pos + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        k_blk = tl.load(
            K + offs_k[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
            mask=k_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            V + offs_k[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
            mask=k_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1) * sm_scale
        p = tl.where(k_mask, tl.exp(scores - lse_val), 0.0)
        dp = tl.sum(v_blk * do_vec[None, :], axis=1)
        ds = p * (dp - delta_val) * sm_scale
        dq_acc += tl.sum(ds[:, None] * k_blk, axis=0)

    tl.store(DQ + q_idx * stride_dqt + head_id * stride_dqh + offs_d * stride_dqd, dq_acc.to(DQ.dtype.element_ty), mask=d_mask)


@triton.jit
def _triton_seg_readout_bwd_dkv(
    Q, K, V, DO, LSE, DELTA, DK, DV,
    KEY_OFFSETS, QUERY_OFFSETS, TILE_SCENE, TILE_START,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
    stride_lt, stride_lh,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1)
    scene = tl.load(TILE_SCENE + tile_id)
    k_end = tl.load(KEY_OFFSETS + scene + 1)
    k_start = tl.load(TILE_START + tile_id)
    q_start = tl.load(QUERY_OFFSETS + scene)
    q_end = tl.load(QUERY_OFFSETS + scene + 1)

    offs_k = k_start + tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    k_mask = offs_k < k_end
    d_mask = offs_d < HEAD_DIM
    k_blk = tl.load(
        K + offs_k[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
        mask=k_mask[:, None] & d_mask[None, :], other=0.0,
    ).to(tl.float32)
    v_blk = tl.load(
        V + offs_k[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
        mask=k_mask[:, None] & d_mask[None, :], other=0.0,
    ).to(tl.float32)

    dk = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)

    for q_pos in range(q_start, q_end):
        q_vec = tl.load(Q + q_pos * stride_qt + head_id * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
        do_vec = tl.load(DO + q_pos * stride_dot + head_id * stride_doh + offs_d * stride_dod, mask=d_mask, other=0.0).to(tl.float32)
        lse_val = tl.load(LSE + q_pos * stride_lt + head_id * stride_lh)
        delta_val = tl.load(DELTA + q_pos * stride_lt + head_id * stride_lh)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1) * sm_scale
        p = tl.where(k_mask, tl.exp(scores - lse_val), 0.0)
        dp = tl.sum(v_blk * do_vec[None, :], axis=1)
        ds = p * (dp - delta_val) * sm_scale
        dv += p[:, None] * do_vec[None, :]
        dk += ds[:, None] * q_vec[None, :]

    tl.store(
        DK + offs_k[:, None] * stride_dkt + head_id * stride_dkh + offs_d[None, :] * stride_dkd,
        dk.to(DK.dtype.element_ty),
        mask=k_mask[:, None] & d_mask[None, :],
    )
    tl.store(
        DV + offs_k[:, None] * stride_dvt + head_id * stride_dvh + offs_d[None, :] * stride_dvd,
        dv.to(DV.dtype.element_ty),
        mask=k_mask[:, None] & d_mask[None, :],
    )


def segmented_readout_forward(
    qc: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, key_offsets: torch.Tensor, query_scene: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept device-resident offsets so inference graphs need no per-batch host transfers."""
    n_queries, heads, head_dim = qc.shape
    out = torch.empty_like(qc)
    lse = torch.empty((n_queries, heads), dtype=torch.float32, device=qc.device)
    block_d = _next_pow2_ge16(head_dim)
    if n_queries > 0:
        _triton_seg_readout_fwd[(n_queries, heads)](
            qc, kc, vc, out, lse, key_offsets, query_scene,
            qc.stride(0), qc.stride(1), qc.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_K=_READOUT_BLOCK_K, BLOCK_D=block_d,
            UNIFORM_QUERIES=n_queries // (len(key_offsets) - 1) if query_scene is None else 0,
        )
    return out, lse


class _TritonSegmentedReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        key_offsets: torch.Tensor, query_offsets: torch.Tensor, query_scene: torch.Tensor,
        tile_scene: torch.Tensor, tile_start: torch.Tensor,
        active_keys: int, n_k_tiles: int,
    ) -> torch.Tensor:
        qc, kc, vc = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
        out, lse = segmented_readout_forward(qc, kc, vc, key_offsets, query_scene)
        ctx.save_for_backward(qc, kc, vc, out, lse, key_offsets, query_offsets, query_scene, tile_scene, tile_start)
        ctx.active_keys = active_keys
        ctx.n_k_tiles = n_k_tiles
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        qc, kc, vc, out, lse, key_offsets, query_offsets, query_scene, tile_scene, tile_start = ctx.saved_tensors
        do = _unit_inner_stride(grad_output.to(qc.dtype))
        n_queries, heads, head_dim = qc.shape
        active_keys = ctx.active_keys
        n_k_tiles = ctx.n_k_tiles
        dq = torch.empty_like(qc)
        if kc.shape[0] > active_keys:
            dk = torch.zeros_like(kc)
            dv = torch.zeros_like(vc)
        else:
            dk = torch.empty_like(kc)
            dv = torch.empty_like(vc)
        delta = torch.empty_like(lse)
        block_d = _next_pow2_ge16(head_dim)
        sm_scale = head_dim ** -0.5
        if n_queries > 0:
            _triton_seg_readout_bwd_dq[(n_queries, heads)](
                qc, kc, vc, do, out, lse, delta, dq, key_offsets, query_scene,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                do.stride(0), do.stride(1), do.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1),
                dq.stride(0), dq.stride(1), dq.stride(2),
                sm_scale,
                HEAD_DIM=head_dim, BLOCK_K=_READOUT_BLOCK_K, BLOCK_D=block_d,
            )
        if n_k_tiles > 0:
            _triton_seg_readout_bwd_dkv[(n_k_tiles, heads)](
                qc, kc, vc, do, lse, delta, dk, dv, key_offsets, query_offsets, tile_scene, tile_start,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                do.stride(0), do.stride(1), do.stride(2),
                lse.stride(0), lse.stride(1),
                dk.stride(0), dk.stride(1), dk.stride(2),
                dv.stride(0), dv.stride(1), dv.stride(2),
                sm_scale,
                HEAD_DIM=head_dim, BLOCK_K=_READOUT_BLOCK_K, BLOCK_D=block_d,
            )
        return dq, dk, dv, None, None, None, None, None, None, None


def prepare_segmented_readout(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> Callable[[], PackedAttention]:
    """Use the vector kernel for small Critic/history queries and 2D tiles for larger spans."""
    active_keys = key_starts[-1]
    query_offsets = np.asarray(query_starts, dtype=np.int32)
    query_lengths = np.diff(query_offsets)
    if query_lengths.max(initial=0) > 4:
        return prepare_tiled_attention(query_starts, key_starts, device=device)
    query_scene = np.repeat(np.arange(query_lengths.size, dtype=np.int32), query_lengths)
    tiles = _build_tile_table(key_starts, _READOUT_BLOCK_K)
    indices = (np.asarray(key_starts, dtype=np.int32), query_offsets, query_scene, *tiles)

    def bind() -> PackedAttention:
        key_off, query_off, scenes, tile_scene, tile_start = pack_indices_to_device(indices, device, dtype=torch.int32)

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return _TritonSegmentedReadoutFn.apply(
                q, k, v, key_off, query_off, scenes, tile_scene, tile_start, active_keys, len(tile_scene),
            )

        return attend

    return bind


@triton.jit
def _grouped_linear_tile(
    X, W, BIAS, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    w_base = W + expert * stride_wg
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        a = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0,
        )
        b = tl.load(
            w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0,
        )
        acc = tl.dot(a, b, acc)
    bias = tl.load(BIAS + expert * stride_bg + offs_n * stride_bn, mask=offs_n < N, other=0.0)
    return acc + bias[None, :]


@triton.jit
def _triton_grouped_linear_fwd(
    X, W, BIAS, GROUP_IDS, EXPERT_IDS, OUT,
    M, K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    first = tl.load(GROUP_IDS + m_start)
    last = tl.load(GROUP_IDS + tl.minimum(m_start + BLOCK_M, M) - 1)

    # Only tiles crossing a character boundary need additional products.
    out = _grouped_linear_tile(
        X, W, BIAS, tl.load(EXPERT_IDS + first), offs_m, offs_n, m_mask,
        K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
        BLOCK_M, BLOCK_N, BLOCK_K,
    )
    if first != last:
        row_g = tl.load(GROUP_IDS + offs_m, mask=m_mask, other=-1)
        for g in range(first + 1, last + 1):
            tile = _grouped_linear_tile(
                X, W, BIAS, tl.load(EXPERT_IDS + g), offs_m, offs_n, m_mask,
                K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn, stride_bg, stride_bn,
                BLOCK_M, BLOCK_N, BLOCK_K,
            )
            out = tl.where((row_g == g)[:, None], tile, out)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=m_mask[:, None] & (offs_n[None, :] < N))


def _grouped_linear_config(m: int, k: int, n: int) -> tuple[int, int, int]:
    # L4 BF16 Actor buckets, measured with both one and six active experts.
    if n > k:
        return 64, 128, 32
    return 64, 64, 64 if m < 2048 else 32


def triton_grouped_linear(
    x: torch.Tensor,
    w_t: torch.Tensor,
    bias: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Select the frozen weight and bias at expert_ids[group_ids[m]] for each row m.

    Assumes ``group_ids`` is monotonically non-decreasing (rows sorted by character).
    Pass strides through so the frozen [expert, output, input] storage can be
    transposed as a view without materializing another weight table at replay.
    """
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    out = x.new_empty((m_dim, n_dim))
    if m_dim == 0 or n_dim == 0:
        return out
    block_m, block_n, block_k = _grouped_linear_config(m_dim, k_dim, n_dim)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, bias, group_ids, expert_ids, out,
        m_dim, k_dim, n_dim, *x.stride(), *w_t.stride(), *bias.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out
