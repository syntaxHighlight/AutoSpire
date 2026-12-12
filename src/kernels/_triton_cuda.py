"""CUDA-tuned Triton kernels for packed varlen self-attention, thin segmented readout, and minGRU affine scan."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from kernels.torch_device import pack_indices_to_device

type PackedAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

_ATTN_BLOCK_M = 32
_ATTN_BLOCK_N = 32
_READOUT_BLOCK_K = 32
_MAX_TRITON_HEAD_DIM = 64


def triton_kernels_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"


def _next_pow2_ge16(value: int) -> int:
    n = 16
    while n < value:
        n <<= 1
    return n


# ---------------------------------------------------------------------------
# 1. MinGRU FP32 affine scan (vectorized BLOCK_D=128 coalesced warps)
# ---------------------------------------------------------------------------

@triton.jit
def _trace_affine_fwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr,
    T, D,
    BLOCK_D: tl.constexpr,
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
        g = tl.load(g_ptr + idx, mask=mask, other=0.0)
        c = tl.load(c_ptr + idx, mask=mask, other=0.0)
        a = tl.sigmoid(-g)
        z = tl.sigmoid(g)
        p = tl.where(c >= 0.0, c + 0.5, tl.sigmoid(c))
        h = z * p + a * h
        tl.store(h_ptr + idx, h, mask=mask)


@triton.jit
def _trace_affine_bwd_kernel(
    g_ptr, c_ptr, s_ptr, h_ptr, dh_ptr,
    dg_ptr, dc_ptr, ds_ptr,
    T, D,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D
    s_idx = pid_b * D + offs_d
    adj = tl.zeros([BLOCK_D], dtype=tl.float32)
    base = pid_b * T * D + offs_d
    for rev in range(T):
        t = T - 1 - rev
        idx = base + t * D
        g = tl.load(g_ptr + idx, mask=mask, other=0.0)
        c = tl.load(c_ptr + idx, mask=mask, other=0.0)
        dh = tl.load(dh_ptr + idx, mask=mask, other=0.0)
        prev = tl.load(s_ptr + s_idx, mask=mask, other=0.0) if t == 0 else tl.load(h_ptr + idx - D, mask=mask, other=0.0)
        a = tl.sigmoid(-g)
        z = tl.sigmoid(g)
        sig_c = tl.sigmoid(c)
        pos = c >= 0.0
        p = tl.where(pos, c + 0.5, sig_c)
        adj = adj + dh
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
    ) -> torch.Tensor:
        g = gate.contiguous()
        c = candidate.contiguous()
        s = state.contiguous()
        batch, steps, width = g.shape
        hidden = torch.empty_like(g)
        block_d = 128
        _trace_affine_fwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, steps, width, BLOCK_D=block_d,
        )
        ctx.save_for_backward(g, c, s, hidden)
        return hidden

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (grad_output,) = grad_outputs
        g, c, s, hidden = ctx.saved_tensors
        dh = grad_output.to(torch.float32).contiguous()
        batch, steps, width = g.shape
        dg = torch.empty_like(g)
        dc = torch.empty_like(c)
        ds = torch.empty_like(s)
        block_d = 128
        _trace_affine_bwd_kernel[(batch, triton.cdiv(width, block_d))](
            g, c, s, hidden, dh, dg, dc, ds, steps, width, BLOCK_D=block_d,
        )
        return dg, dc, ds


def triton_affine_scan(gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    result = _TritonAffineScan.apply(gate, candidate, state)
    assert isinstance(result, torch.Tensor)
    return result


# ---------------------------------------------------------------------------
# 2. Packed varlen self-attention (32x32 Tensor Core tiles, zero-atomic bwd)
# ---------------------------------------------------------------------------

@triton.jit
def _triton_scene_attn_fwd(
    Q, K, V, Out, LSE,
    OFFSETS, TILE_SCENE, TILE_START,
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
    s_start = tl.load(OFFSETS + scene)
    s_end = tl.load(OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < s_end
    d_mask = offs_d < HEAD_DIM
    q_ptrs = Q + offs_m[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for k_start in range(s_start, s_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < s_end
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

    out_val = (acc / l_i[:, None]).to(Q.dtype.element_ty)
    o_ptrs = Out + offs_m[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out_val, mask=q_mask[:, None] & d_mask[None, :])
    lse_val = m_i + tl.log(l_i)
    tl.store(LSE + offs_m * stride_lt + head_id * stride_lh, lse_val, mask=q_mask)


@triton.jit
def _triton_scene_attn_bwd_dq(
    Q, K, V, DO, LSE, DELTA, DQ,
    OFFSETS, TILE_SCENE, TILE_START,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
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
    s_start = tl.load(OFFSETS + scene)
    s_end = tl.load(OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < s_end
    d_mask = offs_d < HEAD_DIM
    q = tl.load(Q + offs_m[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd,
                mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    do = tl.load(DO + offs_m[:, None] * stride_dot + head_id * stride_doh + offs_d[None, :] * stride_dod,
                 mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    lse = tl.load(LSE + offs_m * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)
    delta = tl.load(DELTA + offs_m * stride_lt + head_id * stride_lh, mask=q_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    for k_start in range(s_start, s_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < s_end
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
    OFFSETS, TILE_SCENE, TILE_START,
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
    s_start = tl.load(OFFSETS + scene)
    s_end = tl.load(OFFSETS + scene + 1)
    k_start = tl.load(TILE_START + tile_id)

    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    k_mask = offs_n < s_end
    d_mask = offs_d < HEAD_DIM
    k = tl.load(K + offs_n[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)
    v = tl.load(V + offs_n[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd,
                mask=k_mask[:, None] & d_mask[None, :], other=0.0)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for q_start in range(s_start, s_end, BLOCK_M):
        offs_m = q_start + tl.arange(0, BLOCK_M)
        q_mask = offs_m < s_end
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


class _TritonSceneAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        offsets: torch.Tensor, tile_scene: torch.Tensor, tile_start: torch.Tensor,
        active_rows: int, n_tiles: int,
    ) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        total_rows, heads, head_dim = qc.shape
        out = torch.zeros_like(qc) if total_rows > active_rows else torch.empty_like(qc)
        lse = torch.empty((total_rows, heads), dtype=torch.float32, device=qc.device)
        block_d = _next_pow2_ge16(head_dim)
        is_fp32 = qc.dtype == torch.float32
        if n_tiles > 0:
            _triton_scene_attn_fwd[(n_tiles, heads)](
                qc, kc, vc, out, lse, offsets, tile_scene, tile_start,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1),
                head_dim ** -0.5,
                HEAD_DIM=head_dim, BLOCK_M=_ATTN_BLOCK_M, BLOCK_N=_ATTN_BLOCK_N,
                BLOCK_D=block_d, IS_FP32=is_fp32,
            )
        ctx.save_for_backward(qc, kc, vc, out, lse, offsets, tile_scene, tile_start)
        ctx.active_rows = active_rows
        ctx.n_tiles = n_tiles
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        qc, kc, vc, out, lse, offsets, tile_scene, tile_start = ctx.saved_tensors
        do = grad_output.to(qc.dtype).contiguous()
        total_rows, heads, head_dim = qc.shape
        active_rows = ctx.active_rows
        n_tiles = ctx.n_tiles
        if total_rows > active_rows:
            dq = torch.zeros_like(qc)
            dk = torch.zeros_like(kc)
            dv = torch.zeros_like(vc)
        else:
            dq = torch.empty_like(qc)
            dk = torch.empty_like(kc)
            dv = torch.empty_like(vc)
        if n_tiles > 0:
            delta = (out.float() * do.float()).sum(dim=-1).contiguous()
            block_d = _next_pow2_ge16(head_dim)
            is_fp32 = qc.dtype == torch.float32
            sm_scale = head_dim ** -0.5
            _triton_scene_attn_bwd_dq[(n_tiles, heads)](
                qc, kc, vc, do, lse, delta, dq, offsets, tile_scene, tile_start,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                do.stride(0), do.stride(1), do.stride(2),
                lse.stride(0), lse.stride(1),
                dq.stride(0), dq.stride(1), dq.stride(2),
                sm_scale,
                HEAD_DIM=head_dim, BLOCK_M=_ATTN_BLOCK_M, BLOCK_N=_ATTN_BLOCK_N,
                BLOCK_D=block_d, IS_FP32=is_fp32,
            )
            _triton_scene_attn_bwd_dkv[(n_tiles, heads)](
                qc, kc, vc, do, lse, delta, dk, dv, offsets, tile_scene, tile_start,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                do.stride(0), do.stride(1), do.stride(2),
                lse.stride(0), lse.stride(1),
                dk.stride(0), dk.stride(1), dk.stride(2),
                dv.stride(0), dv.stride(1), dv.stride(2),
                sm_scale,
                HEAD_DIM=head_dim, BLOCK_M=_ATTN_BLOCK_M, BLOCK_N=_ATTN_BLOCK_N,
                BLOCK_D=block_d, IS_FP32=is_fp32,
            )
        return dq, dk, dv, None, None, None, None, None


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


def triton_scene_attention(starts: tuple[int, ...], *, device: torch.device) -> PackedAttention:
    """Build single-kernel CUDA varlen self-attention reusing one tile table across all layers."""
    active_rows = starts[-1]
    if active_rows == 0:
        return lambda q, k, v: torch.zeros_like(q)
    tile_scene_np, tile_start_np = _build_tile_table(starts, _ATTN_BLOCK_M)
    n_tiles = int(tile_scene_np.size)
    offsets_t, tile_scene_t, tile_start_t = pack_indices_to_device(
        (np.asarray(starts, dtype=np.int32), tile_scene_np, tile_start_np),
        device, dtype=torch.int32,
    )

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        result = _TritonSceneAttentionFn.apply(
            q, k, v, offsets_t, tile_scene_t, tile_start_t, active_rows, n_tiles,
        )
        assert isinstance(result, torch.Tensor)
        return result

    return attend


def triton_scene_attention_static(
    offsets: torch.Tensor,
    tile_scene: torch.Tensor,
    tile_start: torch.Tensor,
    tile_cap: int,
) -> PackedAttention:
    """Build a CUDA Graph-safe inference Triton varlen self-attention closure over static index buffers."""

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        total_rows, heads, head_dim = qc.shape
        out = torch.zeros_like(qc)
        lse = torch.empty((total_rows, heads), dtype=torch.float32, device=qc.device)
        block_d = _next_pow2_ge16(head_dim)
        is_fp32 = qc.dtype == torch.float32
        _triton_scene_attn_fwd[(tile_cap, heads)](
            qc, kc, vc, out, lse, offsets, tile_scene, tile_start,
            qc.stride(0), qc.stride(1), qc.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_M=_ATTN_BLOCK_M, BLOCK_N=_ATTN_BLOCK_N,
            BLOCK_D=block_d, IS_FP32=is_fp32,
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
):
    q_idx = tl.program_id(0)
    head_id = tl.program_id(1)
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
    Q, K, V, DO, LSE, DELTA, DQ,
    KEY_OFFSETS, QUERY_SCENE,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_dot, stride_doh, stride_dod,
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
    delta_val = tl.load(DELTA + q_idx * stride_lt + head_id * stride_lh)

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


class _TritonSegmentedReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        key_offsets: torch.Tensor, query_offsets: torch.Tensor, query_scene: torch.Tensor,
        tile_scene: torch.Tensor, tile_start: torch.Tensor,
        active_keys: int, n_k_tiles: int,
    ) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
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
            )
        ctx.save_for_backward(qc, kc, vc, out, lse, key_offsets, query_offsets, query_scene, tile_scene, tile_start)
        ctx.active_keys = active_keys
        ctx.n_k_tiles = n_k_tiles
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        qc, kc, vc, out, lse, key_offsets, query_offsets, query_scene, tile_scene, tile_start = ctx.saved_tensors
        do = grad_output.to(qc.dtype).contiguous()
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
        delta = (out.float() * do.float()).sum(dim=-1).contiguous()
        block_d = _next_pow2_ge16(head_dim)
        sm_scale = head_dim ** -0.5
        if n_queries > 0:
            _triton_seg_readout_bwd_dq[(n_queries, heads)](
                qc, kc, vc, do, lse, delta, dq, key_offsets, query_scene,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                do.stride(0), do.stride(1), do.stride(2),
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


def triton_segmented_readout(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> PackedAttention:
    """Build single-kernel CUDA varlen thin readout cross-attention (works for any Q >= 1, D <= 64)."""
    active_keys = key_starts[-1]
    query_lengths = np.diff(np.asarray(query_starts, dtype=np.int32))
    query_scene_np = np.repeat(np.arange(query_lengths.size, dtype=np.int32), query_lengths)
    tile_scene_np, tile_start_np = _build_tile_table(key_starts, _READOUT_BLOCK_K)
    n_k_tiles = int(tile_scene_np.size)
    key_off_t, query_off_t, query_scene_t, tile_scene_t, tile_start_t = pack_indices_to_device(
        (
            np.asarray(key_starts, dtype=np.int32),
            np.asarray(query_starts, dtype=np.int32),
            query_scene_np,
            tile_scene_np,
            tile_start_np,
        ),
        device, dtype=torch.int32,
    )

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        result = _TritonSegmentedReadoutFn.apply(
            q, k, v, key_off_t, query_off_t, query_scene_t, tile_scene_t, tile_start_t, active_keys, n_k_tiles,
        )
        assert isinstance(result, torch.Tensor)
        return result

    return attend


@triton.jit
def _triton_grouped_linear_fwd(
    X, W, BIAS, GROUP_IDS, OUT,
    M, K, N,
    stride_xm, stride_xk,
    stride_wg, stride_wk, stride_wn,
    stride_bg, stride_bn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    g_first = tl.load(GROUP_IDS + m_start)
    last_m = tl.minimum(m_start + BLOCK_M, M) - 1
    g_last = tl.load(GROUP_IDS + last_m)

    if g_first == g_last:
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        w_base = W + g_first * stride_wg
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :], other=0.0,
            )
            b = tl.load(
                w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=k_mask[:, None] & n_mask[None, :], other=0.0,
            )
            acc += tl.dot(a, b)
        b_vec = tl.load(BIAS + g_first * stride_bg + offs_n * stride_bn, mask=n_mask, other=0.0)
        out = acc + b_vec[None, :]
    else:
        row_g = tl.load(GROUP_IDS + offs_m, mask=m_mask, other=-1)
        out = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for g in range(g_first, g_last + 1):
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            w_base = W + g * stride_wg
            for k_start in range(0, K, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                k_mask = offs_k < K
                a = tl.load(
                    X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0,
                )
                b = tl.load(
                    w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0,
                )
                acc += tl.dot(a, b)
            b_vec = tl.load(BIAS + g * stride_bg + offs_n * stride_bn, mask=n_mask, other=0.0)
            out = tl.where((row_g == g)[:, None], acc + b_vec[None, :], out)

    tl.store(
        OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out.to(OUT.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def triton_grouped_linear(
    x: torch.Tensor,
    w_t: torch.Tensor,
    bias: torch.Tensor,
    group_ids: torch.Tensor,
) -> torch.Tensor:
    """CUDA-Graph-safe grouped linear: y[m] = x[m] @ w_t[group_ids[m]] + bias[group_ids[m]].

    Assumes ``group_ids`` is monotonically non-decreasing (rows sorted by character).
    """
    xc = x.contiguous()
    wc = w_t.contiguous()
    bc = bias.contiguous()
    gc = group_ids.contiguous()
    m_dim, k_dim = xc.shape
    n_dim = wc.shape[2]
    out = torch.empty((m_dim, n_dim), dtype=xc.dtype, device=xc.device)
    if m_dim == 0 or n_dim == 0:
        return out
    block_m, block_n, block_k = 32, 64, 64
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        xc, wc, bc, gc, out,
        m_dim, k_dim, n_dim,
        xc.stride(0), xc.stride(1),
        wc.stride(0), wc.stride(1), wc.stride(2),
        bc.stride(0), bc.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out
