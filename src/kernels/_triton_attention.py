"""CUDA-tuned Triton kernels for tiled packed scene attention."""

from __future__ import annotations

import os
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal, NamedTuple, overload

import numpy as np
import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from kernels.torch_device import pack_indices_to_device
from kernels.torch_scene_attention import PackedAttention, PackedSelfAttention

type NDArray_i32 = np.ndarray[Any, np.dtype[np.int32]]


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
    STORE_LSE: tl.constexpr = True,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    scene = tl.load(TILE_SCENE + tile_id)
    k_begin = tl.load(K_OFFSETS + scene)
    k_end = tl.load(K_OFFSETS + scene + 1)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    q_start = tl.load(TILE_START + tile_id)
    if q_start >= q_end:
        return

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
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(k_mask[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out_val = tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0).to(Q.dtype.element_ty)
    o_ptrs = Out + offs_m64[:, None] * stride_ot + head_id * stride_oh + offs_d64[None, :] * stride_od
    tl.store(o_ptrs, out_val, mask=q_mask[:, None] & d_mask[None, :])
    if STORE_LSE:
        lse_val = m_i + tl.log(l_i)
        tl.store(LSE + offs_m64 * stride_lt + head_id * stride_lh, lse_val, mask=q_mask)


# These four packed metadata views change alignment with every scene count.
# The kernels only load scalar indices from them.
_SCALAR_INDICES = ("Q_OFFSETS", "K_OFFSETS", "TILE_SCENE", "TILE_START")


@triton.jit(do_not_specialize_on_alignment=_SCALAR_INDICES)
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
    DK=None, DV=None,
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
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        dp = tl.dot(do, tl.trans(v))
        p = tl.where(q_mask[:, None] & k_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * sm_scale
        dq += tl.dot(ds.to(k.dtype), k)
        if DK is not None:  # noqa: SIM102 - specialize away absent pointers before the device branch
            # For a single square self tile this CTA owns all three gradients.
            # Reuse p and ds while they are still in registers.
            if k_end - k_begin <= BLOCK_N:
                dv = tl.dot(tl.trans(p.to(do.dtype)), do)
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q)
                idx = offs_n64[:, None] * stride_dqt + head_id * stride_dqh + offs_d64[None, :] * stride_dqd
                tl.store(DK + idx, dk, mask=k_mask[:, None] & d_mask[None, :])
                tl.store(DV + idx, dv, mask=k_mask[:, None] & d_mask[None, :])

    tl.store(
        DQ + offs_m64[:, None] * stride_dqt + head_id * stride_dqh + offs_d64[None, :] * stride_dqd,
        dq.to(DQ.dtype.element_ty),
        mask=q_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize_on_alignment=_SCALAR_INDICES)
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
    SKIP_SINGLE: tl.constexpr = False,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1).to(tl.int64)
    scene = tl.load(TILE_SCENE + tile_id)
    q_begin = tl.load(Q_OFFSETS + scene)
    q_end = tl.load(Q_OFFSETS + scene + 1)
    k_end = tl.load(K_OFFSETS + scene + 1)
    if SKIP_SINGLE:  # noqa: SIM102 - compile-time specialization around a device branch
        if q_end - q_begin <= BLOCK_M:
            return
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
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        dp = tl.dot(do, tl.trans(v))
        p = tl.where(q_mask[:, None] & k_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * sm_scale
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
_SHORT_QUERY_TILE = AttentionTile(rows=16, columns=64, warps=4, stages=3)


@overload
def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool, store_lse: Literal[True] = ...,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool, store_lse: Literal[False],
) -> tuple[torch.Tensor, None]: ...


@overload
def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool, store_lse: bool = ...,
) -> tuple[torch.Tensor, torch.Tensor | None]: ...


def _tiled_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor, q_scene: torch.Tensor, q_start: torch.Tensor,
    tile: AttentionTile, *, tile_count: int, padded: bool, store_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Triton scene attention requires bfloat16 or float16, got {q.dtype}")
    total_rows, heads, head_dim = q.shape
    out = torch.zeros_like(q) if padded else torch.empty_like(q)
    lse = torch.empty((total_rows, heads), dtype=torch.float32, device=q.device) if store_lse else None
    if tile_count:
        block_d = _next_pow2_ge16(head_dim)
        lse_arg = out if lse is None else lse
        stride_lt, stride_lh = (0, 0) if lse is None else lse.stride()
        _triton_scene_attn_fwd[(tile_count, heads)](
            q, k, v, out, lse_arg, q_offsets, k_offsets, q_scene, q_start,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(), stride_lt, stride_lh,
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=tile.stages,
            BLOCK_D=block_d, STORE_LSE=store_lse,
        )
    return out, lse


def _tiled_backward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grad_output: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor,
    q_scene: torch.Tensor, q_start: torch.Tensor, k_scene: torch.Tensor, k_start: torch.Tensor,
    tile: AttentionTile, *, packed_self: bool = False,
) -> None:
    do = _unit_inner_stride(grad_output.to(q.dtype))
    _, heads, head_dim = q.shape
    delta = torch.empty_like(lse)
    block_d = _next_pow2_ge16(head_dim)
    sm_scale = head_dim ** -0.5
    strides = (*q.stride(), *k.stride(), *v.stride(), *do.stride())
    # Only packed self-attention guarantees identical offsets and dQ/dK/dV strides.
    single = packed_self and head_dim == 64 and tile.rows == tile.columns == 32
    if q_scene.numel():
        _triton_scene_attn_bwd_dq[(q_scene.numel(), heads)](
            q, k, v, do, out, lse, delta, dq, q_offsets, k_offsets, q_scene, q_start,
            *strides, *out.stride(), *lse.stride(), *dq.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=tile.warps, num_stages=tile.stages,
            BLOCK_D=block_d, DK=dk if single else None, DV=dv if single else None,
        )
    if k_scene.numel():
        dkv_warps = max(tile.warps, 8) if tile.rows >= 64 and tile.columns >= 64 and block_d >= 64 else tile.warps
        _triton_scene_attn_bwd_dkv[(k_scene.numel(), heads)](
            q, k, v, do, lse, delta, dk, dv, q_offsets, k_offsets, k_scene, k_start,
            *strides, *lse.stride(), *dk.stride(), *dv.stride(), sm_scale,
            HEAD_DIM=head_dim, BLOCK_M=tile.rows, BLOCK_N=tile.columns,
            num_warps=dkv_warps, num_stages=tile.stages,
            BLOCK_D=block_d, SKIP_SINGLE=single,
        )


class _TritonSceneAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, qkv: torch.Tensor, offsets: torch.Tensor,
        q_scene: torch.Tensor, q_start: torch.Tensor, k_scene: torch.Tensor, k_start: torch.Tensor,
        active: int, tile: AttentionTile,
    ) -> torch.Tensor:
        need_grad = bool(ctx.needs_input_grad[0])
        ctx.padded = qkv.shape[0] > active
        ctx.tile = tile
        out, lse = _tiled_forward(
            *qkv.unbind(1), offsets, offsets, q_scene, q_start, tile,
            tile_count=q_scene.numel(), padded=ctx.padded, store_lse=need_grad,
        )
        if need_grad:
            ctx.save_for_backward(qkv, out, lse, offsets, q_scene, q_start, k_scene, k_start)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None, None, None, None, None, None]:
        (grad_output,) = grad_outputs
        qkv, out, lse, offsets, q_scene, q_start, k_scene, k_start = ctx.saved_tensors
        # Keep the views inside this autograd node so the linear VJP receives one buffer.
        dqkv = torch.zeros_like(qkv) if ctx.padded else torch.empty_like(qkv)
        _tiled_backward(
            *qkv.unbind(1), grad_output, out, lse, *dqkv.unbind(1),
            offsets, offsets, q_scene, q_start, k_scene, k_start, ctx.tile, packed_self=True,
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

        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        ctx.padded = qkv.shape[0] > active
        ctx.active = active
        ctx.tile = tile
        ctx.eps = (q_eps, k_eps)
        qk = qk_rms_norm_split_fwd(qkv, q_weight, k_weight, q_eps, k_eps, active=active)
        q, k = qk.unbind(1)
        v = qkv[:, 2]
        out, lse = _tiled_forward(
            q, k, v, offsets, offsets, q_scene, q_start, tile,
            tile_count=q_scene.numel(), padded=ctx.padded, store_lse=need_grad,
        )
        if need_grad:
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
            offsets, offsets, q_scene, q_start, k_scene, k_start, ctx.tile, packed_self=True,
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
        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        q, k, v = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
        ctx.padded_queries = q.shape[0] > active_queries
        ctx.padded_keys = k.shape[0] > active_keys
        ctx.tile = tile
        out, lse = _tiled_forward(
            q, k, v, q_offsets, k_offsets, q_scene, q_start, tile,
            tile_count=q_scene.numel(), padded=ctx.padded_queries, store_lse=need_grad,
        )
        if need_grad:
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


def _bind_static_self_attention(
    offsets: torch.Tensor, capacity: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the learner's tile order once per Actor replay from live CUDA offsets."""
    block = _LEARNER_TILE.rows
    sizes = (offsets.diff() + block - 1) // block
    ends = sizes.cumsum(0, dtype=torch.int32)
    # Sum of floor((length + block - 1) / block) cannot exceed this bound.
    # Spare tiles start past the final scene and are masked by its end offset.
    limit = (capacity + len(sizes) * (block - 1)) // block
    ids = torch.arange(limit, device=offsets.device, dtype=torch.int32)
    scene = torch.searchsorted(ends, ids, right=True, out_int32=True).clamp_max_(len(sizes) - 1)
    local = ids - (ends - sizes).index_select(0, scene)
    start = offsets.index_select(0, scene) + local * block

    def attend(qkv: torch.Tensor) -> torch.Tensor:
        out, _ = _tiled_forward(
            *qkv.unbind(1), offsets, offsets, scene, start, _LEARNER_TILE,
            tile_count=limit, padded=True, store_lse=False,
        )
        return out

    return attend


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
                    tile_count=q_scene.numel(), padded=padded, store_lse=False,
                )
                return out
            if torch.is_grad_enabled() and qkv.requires_grad:
                return _TritonSceneAttentionFn.apply(
                    qkv, offsets, q_scene, q_start, k_scene, k_start, active, active_tile,
                )
            out, _ = _tiled_forward(
                *qkv.unbind(1), offsets, offsets, q_scene, q_start, active_tile,
                tile_count=q_scene.numel(), padded=qkv.shape[0] > active, store_lse=False,
            )
            return out

        return attend

    return bind


@triton.jit
def _triton_q1_readout_fwd(
    Q, K, V, Out, LSE,
    Q_OFFSETS, K_OFFSETS,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    scene = tl.program_id(0)
    head = tl.program_id(1)
    q_start = tl.load(Q_OFFSETS + scene)
    q_stop = tl.load(Q_OFFSETS + scene + 1)
    if q_start >= q_stop:
        return
    k_start = tl.load(K_OFFSETS + scene)
    k_stop = tl.load(K_OFFSETS + scene + 1)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q_row = q_start.to(tl.int64)
    head64 = head.to(tl.int64)
    q_vec = tl.load(Q + q_row * stride_qt + head64 * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(
        tl.float32,
    )

    m_i = tl.full((), -float("inf"), tl.float32)
    l_i = tl.full((), 0.0, tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    k_base_h = K + head64 * stride_kh
    v_base_h = V + head64 * stride_vh
    k_pos = k_start
    while k_pos < k_stop:
        offs_n = k_pos + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_stop
        offs_n64 = offs_n.to(tl.int64)
        k_blk = tl.load(
            k_base_h + offs_n64[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
        scores = tl.where(n_mask, scores, -float("inf"))
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(n_mask & (m_new > -float("inf")), tl.exp(scores - m_new), 0.0)
        v_blk = tl.load(
            v_base_h + offs_n64[:, None] * stride_vt + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
        k_pos += BLOCK_N

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_vec = (acc * inv_l).to(Out.dtype.element_ty)
    tl.store(Out + q_row * stride_ot + head64 * stride_oh + offs_d * stride_od, out_vec, mask=d_mask)
    if STORE_LSE:
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), 0.0)
        tl.store(LSE + q_row * stride_lt + head64 * stride_lh, lse_val)


@triton.jit
def _triton_q1_readout_bwd(
    Q, K, V, Out, DO, LSE,
    DQ, DK, DV,
    Q_OFFSETS, K_OFFSETS,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    stride_dot, stride_doh, stride_dod,
    stride_lt, stride_lh,
    stride_dqt, stride_dqh, stride_dqd,
    stride_dkt, stride_dkh, stride_dkd,
    stride_dvt, stride_dvh, stride_dvd,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    scene = tl.program_id(0)
    head = tl.program_id(1)
    q_start = tl.load(Q_OFFSETS + scene)
    q_stop = tl.load(Q_OFFSETS + scene + 1)
    if q_start >= q_stop:
        return
    k_start = tl.load(K_OFFSETS + scene)
    k_stop = tl.load(K_OFFSETS + scene + 1)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q_row = q_start.to(tl.int64)
    head64 = head.to(tl.int64)

    q_vec = tl.load(Q + q_row * stride_qt + head64 * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(
        tl.float32,
    )
    o_vec = tl.load(Out + q_row * stride_ot + head64 * stride_oh + offs_d * stride_od, mask=d_mask, other=0.0).to(
        tl.float32,
    )
    do_vec = tl.load(DO + q_row * stride_dot + head64 * stride_doh + offs_d * stride_dod, mask=d_mask, other=0.0).to(
        tl.float32,
    )
    lse = tl.load(LSE + q_row * stride_lt + head64 * stride_lh)
    delta = tl.sum(o_vec * do_vec, axis=0)
    dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    k_base_h = K + head64 * stride_kh
    v_base_h = V + head64 * stride_vh
    dk_base_h = DK + head64 * stride_dkh
    dv_base_h = DV + head64 * stride_dvh
    k_pos = k_start
    while k_pos < k_stop:
        offs_n = k_pos + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_stop
        offs_n64 = offs_n.to(tl.int64)
        k_blk = tl.load(
            k_base_h + offs_n64[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            v_base_h + offs_n64[:, None] * stride_vt + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
        p = tl.where(n_mask, tl.exp(scores - lse), 0.0)
        dv_blk = (p[:, None] * do_vec[None, :]).to(DV.dtype.element_ty)
        tl.store(
            dv_base_h + offs_n64[:, None] * stride_dvt + offs_d[None, :] * stride_dvd,
            dv_blk,
            mask=n_mask[:, None] & d_mask[None, :],
        )
        dp = tl.sum(v_blk * do_vec[None, :], axis=1)
        ds = p * (dp - delta) * scale
        dk_blk = (ds[:, None] * q_vec[None, :]).to(DK.dtype.element_ty)
        tl.store(
            dk_base_h + offs_n64[:, None] * stride_dkt + offs_d[None, :] * stride_dkd,
            dk_blk,
            mask=n_mask[:, None] & d_mask[None, :],
        )
        dq_acc += tl.sum(ds[:, None] * k_blk, axis=0)
        k_pos += BLOCK_N

    tl.store(
        DQ + q_row * stride_dqt + head64 * stride_dqh + offs_d * stride_dqd,
        dq_acc.to(DQ.dtype.element_ty),
        mask=d_mask,
    )


def _q1_readout_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_offsets: torch.Tensor, k_offsets: torch.Tensor,
    num_scenes: int, *, padded: bool, store_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Triton Q=1 readout requires bfloat16 or float16, got {q.dtype}")
    total_rows, heads, head_dim = q.shape
    out = torch.zeros_like(q) if padded else torch.empty_like(q)
    lse = torch.empty((total_rows, heads), dtype=torch.float32, device=q.device) if store_lse else None
    if num_scenes > 0:
        block_d = _next_pow2_ge16(head_dim)
        lse_arg = out if lse is None else lse
        stride_lt, stride_lh = (0, 0) if lse is None else lse.stride()
        _triton_q1_readout_fwd[(num_scenes, heads)](
            q, k, v, out, lse_arg, q_offsets, k_offsets,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(), stride_lt, stride_lh,
            head_dim ** -0.5,
            HEAD_DIM=head_dim, BLOCK_N=32, BLOCK_D=block_d, STORE_LSE=store_lse,
            num_warps=2, num_stages=2,
        )
    return out, lse


class _TritonQ1ReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        q_offsets: torch.Tensor, k_offsets: torch.Tensor,
        num_scenes: int, q_active: int,
    ) -> torch.Tensor:
        q_in, k_in, v_in = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
        out, lse = _q1_readout_forward(
            q_in, k_in, v_in, q_offsets, k_offsets,
            num_scenes, padded=q_in.shape[0] > q_active, store_lse=True,
        )
        assert lse is not None
        ctx.save_for_backward(q_in, k_in, v_in, out, lse, q_offsets, k_offsets)
        ctx.num_scenes = num_scenes
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None]:
        (grad_output,) = grad_outputs
        q, k, v, out, lse, q_offsets, k_offsets = ctx.saved_tensors
        do = _unit_inner_stride(grad_output)
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        num_scenes: int = ctx.num_scenes
        if num_scenes > 0:
            _, heads, head_dim = q.shape
            block_d = _next_pow2_ge16(head_dim)
            _triton_q1_readout_bwd[(num_scenes, heads)](
                q, k, v, out, do, lse, dq, dk, dv, q_offsets, k_offsets,
                *q.stride(), *k.stride(), *v.stride(), *out.stride(), *do.stride(), *lse.stride(),
                *dq.stride(), *dk.stride(), *dv.stride(),
                head_dim ** -0.5,
                HEAD_DIM=head_dim, BLOCK_N=32, BLOCK_D=block_d,
                num_warps=2, num_stages=2,
            )
        return dq, dk, dv, None, None, None, None


def prepare_tiled_attention(
    query_starts: tuple[int, ...], key_starts: tuple[int, ...], *, device: torch.device,
    tile: AttentionTile | None = None,
) -> Callable[[], PackedAttention]:
    """Build host tiles now, deferring transfer to the thread owning the device stream."""
    max_q = max((b - a for a, b in pairwise(query_starts)), default=0)
    if tile is None and max_q == 1 and os.environ.get("AUTOSPIRE_Q1_READOUT_KERNEL", "1") != "0":
        num_scenes = len(query_starts) - 1
        q_active = query_starts[-1]
        q_arr = np.asarray(query_starts, dtype=np.int32)
        k_arr = np.asarray(key_starts, dtype=np.int32)

        def bind_q1() -> PackedAttention:
            q_offsets, k_offsets = pack_indices_to_device((q_arr, k_arr), device, dtype=torch.int32)

            def attend_q1(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                    out = _TritonQ1ReadoutFn.apply(q, k, v, q_offsets, k_offsets, num_scenes, q_active)
                    assert isinstance(out, torch.Tensor)
                    return out
                q_in, k_in, v_in = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
                out, _ = _q1_readout_forward(
                    q_in, k_in, v_in, q_offsets, k_offsets,
                    num_scenes, padded=q_in.shape[0] > q_active, store_lse=False,
                )
                return out

            return attend_q1

        return bind_q1

    if tile is None:
        active_tile = _SHORT_QUERY_TILE if 0 < max_q <= 16 else _LEARNER_TILE
    else:
        active_tile = tile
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
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                return _TritonTiledReadoutFn.apply(
                    q, k, v, q_offsets, k_offsets, q_scene, q_start, k_scene, k_start,
                    query_starts[-1], key_starts[-1], active_tile,
                )
            q_in, k_in, v_in = _unit_inner_stride(q), _unit_inner_stride(k), _unit_inner_stride(v)
            out, _ = _tiled_forward(
                q_in, k_in, v_in, q_offsets, k_offsets, q_scene, q_start, active_tile,
                tile_count=q_scene.numel(), padded=q_in.shape[0] > query_starts[-1], store_lse=False,
            )
            return out

        return attend

    return bind
