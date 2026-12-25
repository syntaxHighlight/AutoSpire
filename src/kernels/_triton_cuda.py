"""CUDA-tuned Triton kernels for SwiGLU, grouped linear, and packed scene attention."""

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


def _swiglu_config(width: int, *, backward: bool) -> tuple[int, int, int]:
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
def _grouped_linear_tile(
    X, W, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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
    return acc


@triton.jit
def _triton_grouped_linear_fwd(
    X, W, GROUP_IDS, EXPERT_IDS, OUT,
    M, K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SWIGLU: tl.constexpr = False,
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
            X, W, tl.load(EXPERT_IDS + first), offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
    else:
        out = _grouped_linear_tile(
            X, W, tl.load(EXPERT_IDS + first), offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
    if first != last:
        row_g = tl.load(GROUP_IDS + offs_m, mask=m_mask, other=-1)
        for g in range(first + 1, last + 1):
            if SWIGLU:
                tile = _grouped_linear_swiglu_tile(
                    X, W, tl.load(EXPERT_IDS + g), offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                    BLOCK_M, BLOCK_N, BLOCK_K,
                )
            else:
                tile = _grouped_linear_tile(
                    X, W, tl.load(EXPERT_IDS + g), offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                    BLOCK_M, BLOCK_N, BLOCK_K,
                )
            out = tl.where((row_g == g)[:, None], tile, out)
    tl.store(
        OUT + offs_m.to(tl.int64)[:, None] * N + offs_n.to(tl.int64)[None, :],
        out,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


def _grouped_linear_config(
    m: int, k: int, n: int, *, sm_major: int = 8, dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int]:
    # SM90/SM120 benefit from BLOCK_K=64 + 3-4 stage pipelining for BF16 when K is divisible by 64,
    # plus smaller (32, 64) tiles on short Actor buckets to saturate wide SM counts.
    if dtype == torch.bfloat16 and sm_major >= 9 and k % 64 == 0:
        if n > k:
            return 64, 128, 64, 4, 3
        if m <= 1024 and n <= 512:
            return 32, 64, 64, 4, 4
        if n <= 384:
            return 64, 64, 64, 4, 3
        return 64, 128, 64, 4, 3
    # L4 BF16 Actor buckets (and non-BF16 inputs), measured with both one and six active experts.
    if n > k:
        return 64, 128, 32, 4, 2
    return 64, 64, (64 if m < 2048 and dtype == torch.bfloat16 else 32), 4, 2


def triton_grouped_linear(
    x: torch.Tensor,
    w_t: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Select the frozen weight at expert_ids[group_ids[m]] for each row m.

    Assumes ``group_ids`` is monotonically non-decreasing (rows sorted by character).
    Pass strides through so the frozen [expert, output, input] storage can be
    transposed as a view without materializing another weight table at replay.
    """
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    out = x.new_empty((m_dim, n_dim))
    if m_dim == 0 or n_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    block_m, block_n, block_k, warps, stages = _grouped_linear_config(
        m_dim, k_dim, n_dim, sm_major=sm_major, dtype=x.dtype,
    )
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, group_ids.contiguous(), expert_ids.contiguous(), out,
        m_dim, k_dim, n_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=warps, num_stages=stages,
    )
    return out


@triton.jit
def _grouped_linear_swiglu_tile(
    X, W, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, D: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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
    g = gate.to(tl.bfloat16)
    u = up.to(tl.bfloat16)
    gv = g.to(tl.float32)
    silu = (gv * tl.sigmoid(gv)).to(tl.bfloat16)
    return silu * u


def triton_grouped_linear_swiglu(
    x: torch.Tensor,
    w_t: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Fused grouped linear + SwiGLU for Actor inference, avoiding the [M, 2*D] DRAM round-trip."""
    if x.dtype != torch.bfloat16:
        raise ValueError("triton_grouped_linear_swiglu requires bfloat16 inputs")
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    if n_dim % 2:
        raise ValueError("triton_grouped_linear_swiglu requires even output width (gate + up)")
    d_dim = n_dim // 2
    out = x.new_empty((m_dim, d_dim))
    if m_dim == 0 or d_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    if sm_major >= 9 and k_dim % 64 == 0:
        block_m, block_n, block_k = (64, 64, 64)
    else:
        block_m, block_n, block_k = (64, 128, 32) if m_dim <= 1024 else (64, 64, 32)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(d_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, group_ids.contiguous(), expert_ids.contiguous(), out,
        m_dim, k_dim, d_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SWIGLU=True,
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
        ctx.active = active
        ctx.tile = tile
        ctx.eps = (q_eps, k_eps)
        qk = qk_rms_norm_split_fwd(qkv, q_weight, k_weight, q_eps, k_eps, active=active)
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
        dqw, dkw = qk_rms_norm_inplace_bwd(qkv, q_weight, k_weight, dqkv, q_eps, k_eps, active=ctx.active)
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
    active_tile = _LEARNER_TILE if tile is None else tile
    indices: tuple[NDArray_i32, ...] = (
        np.asarray(starts, dtype=np.int32),
        *_build_tile_table(starts, active_tile.rows),
    )
    if active_tile.rows != active_tile.columns:
        indices = (*indices, *_build_tile_table(starts, active_tile.columns))

    def bind() -> PackedSelfAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        offsets, q_scene, q_start = parts[:3]
        k_scene, k_start = (q_scene, q_start) if active_tile.rows == active_tile.columns else parts[3:]

        def attend(
            qkv: torch.Tensor,
            q_norm: torch.nn.RMSNorm | None = None,
            k_norm: torch.nn.RMSNorm | None = None,
            *,
            inplace: bool = False,
        ) -> torch.Tensor:
            if (q_norm is None) != (k_norm is None):
                raise ValueError("q_norm and k_norm must both be provided or both be None")
            active = starts[-1]
            if q_norm is not None and k_norm is not None:
                q_eps = torch.finfo(torch.float32).eps if q_norm.eps is None else q_norm.eps
                k_eps = torch.finfo(torch.float32).eps if k_norm.eps is None else k_norm.eps
                qkv_c = qkv.contiguous()
                qw = q_norm.weight.contiguous()
                kw = k_norm.weight.contiguous()
                if torch.is_grad_enabled() and (qkv_c.requires_grad or qw.requires_grad or kw.requires_grad):
                    return _TritonSceneAttentionQKNormFn.apply(
                        qkv_c, qw, kw, q_eps, k_eps, offsets, q_scene, q_start, k_scene, k_start,
                        active, active_tile,
                    )
                padded = qkv_c.shape[0] > active
                if inplace:
                    from kernels._triton_learner import qk_rms_norm

                    qkv_normed = qk_rms_norm(qkv_c, q_norm, k_norm, inplace=True, active=active)
                    q, k, v = qkv_normed.unbind(1)
                else:
                    from kernels._triton_learner import qk_rms_norm_split_fwd

                    qk = qk_rms_norm_split_fwd(qkv_c, qw, kw, q_eps, k_eps, active=active)
                    q, k = qk.unbind(1)
                    v = qkv_c[:, 2]
                out, _ = _tiled_forward(
                    q, k, v, offsets, offsets, q_scene, q_start, active_tile,
                    tile_count=q_scene.numel(), padded=padded,
                )
                return out
            return _TritonSceneAttentionFn.apply(
                qkv, offsets, q_scene, q_start, k_scene, k_start, active, active_tile,
            )

        return attend

    return bind


def prepare_tiled_attention(
    query_starts: tuple[int, ...], key_starts: tuple[int, ...], *, device: torch.device,
    tile: AttentionTile | None = None,
) -> Callable[[], PackedAttention]:
    """Build host tiles now, deferring transfer to the thread owning the device stream."""
    active_tile = _LEARNER_TILE if tile is None else tile
    shared = query_starts is key_starts and active_tile.rows == active_tile.columns
    indices: tuple[NDArray_i32, ...] = (
        np.asarray(query_starts, dtype=np.int32),
        *_build_tile_table(query_starts, active_tile.rows),
    )
    if not shared:
        indices = (
            *indices,
            np.asarray(key_starts, dtype=np.int32),
            *_build_tile_table(key_starts, active_tile.columns),
        )

    def bind() -> PackedAttention:
        parts = pack_indices_to_device(indices, device, dtype=torch.int32)
        q_offsets, q_scene, q_start = parts[:3]
        k_offsets, k_scene, k_start = parts[:3] if shared else parts[3:]

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return _TritonTiledReadoutFn.apply(
                q, k, v, q_offsets, k_offsets, q_scene, q_start, k_scene, k_start,
                query_starts[-1], key_starts[-1], active_tile,
            )

        return attend

    return bind


