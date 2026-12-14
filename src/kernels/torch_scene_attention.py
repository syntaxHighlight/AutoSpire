"""Noncausal packed scene attention and thin readout for MPS (Metal shaders), CUDA, and CPU."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from itertools import pairwise
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from kernels._metal_resources import metal_source
from kernels.torch_device import pack_indices_to_device, to_device

type PackedAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
_MAX_SEGMENTED_QUERIES = 4


def _cuda_triton_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"


# ---------------------------------------------------------------------------
# Preserved Metal shaders via torch.mps.compile_shader (32x32 SIMD tiles & readout)
# ---------------------------------------------------------------------------

def _metal_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat"
    if dtype == torch.float32:
        return "float"
    raise ValueError(f"Unsupported Metal attention dtype: {dtype}")


@cache
def _tiled_attention_library(heads: int, head_width: int, dtype_name: str) -> Any:
    header = metal_source("SceneAttention.h")
    fwd_body = metal_source("SceneAttentionForward.metal")
    bwd_body = metal_source("SceneAttentionBackward.metal")
    source = f"""
{header}
constexpr constant uint H = {heads};
constexpr constant uint D = {head_width};
using Grad = {dtype_name};

kernel void scene_attn_fwd(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* tiles [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* lse [[buffer(6)]],
    constant uint& T_in [[buffer(7)]],
    constant uint& B_in [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
    const uint q_shape[1] = {{T_in}};
    const uint offsets_shape[1] = {{B_in + 1}};
{fwd_body}
}}

kernel void scene_attn_bwd_q(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* tiles [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device const float* dout [[buffer(6)]],
    device const float* delta [[buffer(7)]],
    device {dtype_name}* grad1 [[buffer(8)]],
    device {dtype_name}* grad2 [[buffer(9)]],
    constant uint& T_in [[buffer(10)]],
    constant uint& B_in [[buffer(11)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
    constexpr bool KV = false;
    const uint q_shape[1] = {{T_in}};
    const uint offsets_shape[1] = {{B_in + 1}};
{bwd_body}
}}

kernel void scene_attn_bwd_kv(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* tiles [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device const float* dout [[buffer(6)]],
    device const float* delta [[buffer(7)]],
    device {dtype_name}* grad1 [[buffer(8)]],
    device {dtype_name}* grad2 [[buffer(9)]],
    constant uint& T_in [[buffer(10)]],
    constant uint& B_in [[buffer(11)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
    constexpr bool KV = true;
    const uint q_shape[1] = {{T_in}};
    const uint offsets_shape[1] = {{B_in + 1}};
{bwd_body}
}}
"""
    return torch.mps.compile_shader(source)


_SEGMENTED_QUERY_RANGE = r'''
    constexpr uint max_queries = Q == 0 ? 4 : Q;
    const uint first = Q == 0 ? uint(query_offsets[scene]) : scene * Q;
    const uint count = Q == 0 ? uint(query_offsets[scene + 1]) - first : Q;
    const uint row = first * H + head;
'''


@cache
def _segmented_readout_library(heads: int, head_width: int, query_mode: int, dtype_name: str) -> Any:
    source = f"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constexpr constant uint H = {heads};
constexpr constant uint D = {head_width};
constexpr constant uint Q = {query_mode};

kernel void seg_readout_fwd(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* query_offsets [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* lse [[buffer(6)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]]) {{
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y;
    uint scene = item / H, head = item % H;
{_SEGMENTED_QUERY_RANGE}
    constexpr uint blocks = (D + 31) / 32;
    float queries[max_queries][blocks], accum[max_queries][blocks] = {{}};
    float maximum[max_queries], denominator[max_queries] = {{}};
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {{
        if (i >= count) break;
        maximum[i] = -INFINITY;
        for (uint d = lane; d < D; d += 32)
            queries[i][d / 32] = float(q[(row + i * H) * D + d]);
    }}
    for (uint entity = uint(offsets[scene]); entity < uint(offsets[scene + 1]); ++entity) {{
        const uint base = (entity * H + head) * D;
        float dot[max_queries] = {{}};
        for (uint d = lane; d < D; d += 32) {{
            const float key = float(k[base + d]);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {{
                if (i >= count) break;
                dot[i] += queries[i][d / 32] * key;
            }}
        }}
        float carry[max_queries], weight[max_queries];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < max_queries; ++i) {{
            if (i >= count) break;
            float score = simd_sum(dot[i]) * rsqrt(float(D));
            float next = max(maximum[i], score);
            carry[i] = exp(maximum[i] - next);
            weight[i] = exp(score - next);
            denominator[i] = carry[i] * denominator[i] + weight[i];
            maximum[i] = next;
        }}
        for (uint d = lane; d < D; d += 32) {{
            const float value = float(v[base + d]);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {{
                if (i >= count) break;
                accum[i][d / 32] = carry[i] * accum[i][d / 32] + weight[i] * value;
            }}
        }}
    }}
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {{
        if (i >= count) break;
        const uint query_row = row + i * H;
        for (uint d = lane; d < D; d += 32)
            out[query_row * D + d] = accum[i][d / 32] / denominator[i];
        if (lane == 0) lse[query_row] = maximum[i] + log(denominator[i]);
    }}
}}

kernel void seg_readout_dq(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* query_offsets [[buffer(4)]],
    device const float* out [[buffer(5)]],
    device const float* lse [[buffer(6)]],
    device const float* cotangent [[buffer(7)]],
    device float* dq [[buffer(8)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]]) {{
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y;
    uint scene = item / H, head = item % H;
{_SEGMENTED_QUERY_RANGE}
    constexpr uint blocks = (D + 31) / 32;
    float queries[max_queries][blocks], dout[max_queries][blocks], accum[max_queries][blocks] = {{}};
    float delta[max_queries], log_sum[max_queries];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {{
        if (i >= count) break;
        const uint query_row = row + i * H;
        float dot = 0.0f;
        for (uint d = lane; d < D; d += 32) {{
            const uint index = query_row * D + d;
            queries[i][d / 32] = float(q[index]);
            dout[i][d / 32] = float(cotangent[index]);
            dot += dout[i][d / 32] * out[index];
        }}
        delta[i] = simd_sum(dot);
        log_sum[i] = lse[query_row];
    }}
    for (uint entity = uint(offsets[scene]); entity < uint(offsets[scene + 1]); ++entity) {{
        const uint base = (entity * H + head) * D;
        float keys[blocks], dot[max_queries] = {{}}, dp[max_queries] = {{}};
        for (uint d = lane; d < D; d += 32) {{
            const float key = float(k[base + d]), value = float(v[base + d]);
            keys[d / 32] = key;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {{
                if (i >= count) break;
                dot[i] += queries[i][d / 32] * key;
                dp[i] += dout[i][d / 32] * value;
            }}
        }}
        #pragma clang loop unroll(full)
        for (uint i = 0; i < max_queries; ++i) {{
            if (i >= count) break;
            float probability = exp(simd_sum(dot[i]) * rsqrt(float(D)) - log_sum[i]);
            float dz = probability * (simd_sum(dp[i]) - delta[i]) * rsqrt(float(D));
            for (uint d = lane; d < D; d += 32)
                accum[i][d / 32] += dz * keys[d / 32];
        }}
    }}
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {{
        if (i >= count) break;
        for (uint d = lane; d < D; d += 32)
            dq[(row + i * H) * D + d] = accum[i][d / 32];
    }}
}}

kernel void seg_readout_dkv(
    device const {dtype_name}* q [[buffer(0)]],
    device const {dtype_name}* k [[buffer(1)]],
    device const {dtype_name}* v [[buffer(2)]],
    device const int* offsets [[buffer(3)]],
    device const int* query_offsets [[buffer(4)]],
    device const float* out [[buffer(5)]],
    device const float* lse [[buffer(6)]],
    device const float* cotangent [[buffer(7)]],
    device float* dk [[buffer(8)]],
    device float* dv [[buffer(9)]],
    constant uint& B [[buffer(10)]],
    uint2 thread_position_in_grid [[thread_position_in_grid]]) {{
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y, entity = item / H, head = item % H;
    uint scene = 0, upper = B;
    while (scene < upper) {{
        uint middle = scene + (upper - scene) / 2;
        if (entity >= uint(offsets[middle + 1])) scene = middle + 1;
        else upper = middle;
    }}
    if (scene == B) {{
        for (uint d = lane; d < D; d += 32) {{
            dk[item * D + d] = 0;
            dv[item * D + d] = 0;
        }}
        return;
    }}
{_SEGMENTED_QUERY_RANGE}
    constexpr uint blocks = (D + 31) / 32;
    float keys[blocks], values[blocks], dkeys[blocks] = {{}}, dvalues[blocks] = {{}};
    for (uint d = lane; d < D; d += 32) {{
        keys[d / 32] = float(k[item * D + d]);
        values[d / 32] = float(v[item * D + d]);
    }}
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {{
        if (i >= count) break;
        const uint query_row = row + i * H;
        float queries[blocks], dout[blocks], dot = 0.0f, dp = 0.0f, delta = 0.0f;
        for (uint d = lane; d < D; d += 32) {{
            const uint index = query_row * D + d;
            queries[d / 32] = float(q[index]);
            dout[d / 32] = float(cotangent[index]);
            dot += queries[d / 32] * keys[d / 32];
            dp += dout[d / 32] * values[d / 32];
            delta += dout[d / 32] * out[index];
        }}
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[query_row]);
        float dz = probability * (simd_sum(dp) - simd_sum(delta)) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32) {{
            dkeys[d / 32] += dz * queries[d / 32];
            dvalues[d / 32] += probability * dout[d / 32];
        }}
    }}
    for (uint d = lane; d < D; d += 32) {{
        dk[item * D + d] = dkeys[d / 32];
        dv[item * D + d] = dvalues[d / 32];
    }}
}}
"""
    return torch.mps.compile_shader(source)


def _tile_prefix(rows: int, offsets: torch.Tensor) -> torch.Tensor:
    tail = torch.full((1,), rows, dtype=torch.int32, device=offsets.device) - offsets[-1:]
    lengths = torch.cat([offsets[1:] - offsets[:-1], tail])
    zero = torch.zeros((1,), dtype=torch.int32, device=offsets.device)
    return torch.cat([zero, torch.cumsum((lengths + 31) // 32, dim=0, dtype=torch.int32)])


class _MPSTiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        offsets: torch.Tensor, tiles: torch.Tensor,
    ) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        off = offsets.to(dtype=torch.int32).contiguous()
        rows, heads, head_width = qc.shape
        batch = off.numel() - 1
        out = torch.empty(qc.shape, dtype=torch.float32, device=qc.device)
        lse = torch.empty(qc.shape[:-1], dtype=torch.float32, device=qc.device)
        grid_x = 128 * ((rows + 31) // 32 + batch)
        lib = _tiled_attention_library(heads, head_width, _metal_dtype_name(qc.dtype))
        lib.scene_attn_fwd(
            qc, kc, vc, off, tiles, out, lse, rows, batch,
            threads=(grid_x, heads, 1), group_size=(128, 1, 1),
        )
        ctx.save_for_backward(qc, kc, vc, off, tiles, out, lse)
        return out.to(qc.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        (grad_output,) = grad_outputs
        qc, kc, vc, off, tiles, out, lse = ctx.saved_tensors
        dout = grad_output.to(torch.float32).contiguous()
        delta = (out * dout).sum(dim=-1).contiguous()
        rows, heads, head_width = qc.shape
        batch = off.numel() - 1
        grid_x = 128 * ((rows + 31) // 32 + batch)
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dv = torch.empty_like(vc)
        unused = torch.empty((1,), dtype=qc.dtype, device=qc.device)
        lib = _tiled_attention_library(heads, head_width, _metal_dtype_name(qc.dtype))
        lib.scene_attn_bwd_q(
            qc, kc, vc, off, tiles, lse, dout, delta, dq, unused, rows, batch,
            threads=(grid_x, heads, 1), group_size=(128, 1, 1),
        )
        lib.scene_attn_bwd_kv(
            qc, kc, vc, off, tiles, lse, dout, delta, dk, dv, rows, batch,
            threads=(grid_x, heads, 1), group_size=(128, 1, 1),
        )
        return dq, dk, dv, None, None


class _MPSSegmentedReadout(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        offsets: torch.Tensor, query_offsets: torch.Tensor, q_mode: int,
    ) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        off = offsets.to(dtype=torch.int32).contiguous()
        q_off = query_offsets.to(dtype=torch.int32).contiguous()
        _, heads, head_width = qc.shape
        batch = off.numel() - 1
        out = torch.empty(qc.shape, dtype=torch.float32, device=qc.device)
        lse = torch.empty(qc.shape[:-1], dtype=torch.float32, device=qc.device)
        lib = _segmented_readout_library(heads, head_width, q_mode, _metal_dtype_name(qc.dtype))
        lib.seg_readout_fwd(
            qc, kc, vc, off, q_off, out, lse,
            threads=(32, batch * heads), group_size=(32, 1),
        )
        ctx.save_for_backward(qc, kc, vc, off, q_off, out, lse)
        ctx.q_mode = q_mode
        return out.to(qc.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        (grad_output,) = grad_outputs
        qc, kc, vc, off, q_off, out, lse = ctx.saved_tensors
        cotangent = grad_output.to(torch.float32).contiguous()
        _, heads, head_width = qc.shape
        batch = off.numel() - 1
        dq = torch.empty(qc.shape, dtype=torch.float32, device=qc.device)
        dk = torch.empty(kc.shape, dtype=torch.float32, device=kc.device)
        dv = torch.empty(vc.shape, dtype=torch.float32, device=vc.device)
        lib = _segmented_readout_library(heads, head_width, ctx.q_mode, _metal_dtype_name(qc.dtype))
        lib.seg_readout_dq(
            qc, kc, vc, off, q_off, out, lse, cotangent, dq,
            threads=(32, batch * heads), group_size=(32, 1),
        )
        lib.seg_readout_dkv(
            qc, kc, vc, off, q_off, out, lse, cotangent, dk, dv, batch,
            threads=(32, kc.shape[0] * heads), group_size=(32, 1),
        )
        return dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype), None, None, None


# ---------------------------------------------------------------------------
# Portable / CUDA packed attention & readout
# ---------------------------------------------------------------------------

def _tiled_mps_attention(offsets: torch.Tensor) -> PackedAttention:
    off = offsets.to(dtype=torch.int32).contiguous()
    tile_cache: dict[int, torch.Tensor] = {}

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        rows = q.shape[0]
        if not rows:
            return q
        tiles = tile_cache.get(rows)
        if tiles is None:
            tiles = _tile_prefix(rows, off).contiguous()
            tile_cache[rows] = tiles
        result = _MPSTiledAttention.apply(q, k, v, off, tiles)
        assert isinstance(result, torch.Tensor)
        return result

    return attend


def _native_scene_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, starts: tuple[int, ...],
) -> torch.Tensor:
    outputs = []
    scale = q.shape[-1] ** -0.5
    for start, stop in pairwise(starts):
        if start != stop:
            qi, ki, vi = (t[start:stop].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            res = F.scaled_dot_product_attention(qi, ki, vi, scale=scale)
            outputs.append(res[0].transpose(0, 1))
    packed = torch.cat(outputs, dim=0) if outputs else q[:0]
    pad = q.shape[0] - starts[-1]
    return F.pad(packed, (0, 0, 0, 0, 0, pad)) if pad else packed


def _padded_attention_rows(
    starts: tuple[int, ...], width: int, members: tuple[int, ...] | None, device: torch.device,
) -> tuple[torch.Tensor | slice, NDArray[np.bool_] | None]:
    if members is None and (len(starts) - 1) * width == starts[-1]:
        return slice(starts[-1]), None

    offsets = np.asarray(starts, dtype=np.int64)
    lengths = np.diff(offsets)
    offsets = offsets[:-1]
    if members is not None:
        indices = np.asarray(members, dtype=np.int64)
        offsets, lengths = offsets[indices], lengths[indices]
        if np.all(lengths == width):
            if members[-1] - members[0] + 1 == len(members):
                return slice(starts[members[0]], starts[members[-1] + 1]), None
            return to_device(offsets[:, None] + np.arange(width, dtype=np.int64), device, dtype=torch.long), None

    local = np.arange(width, dtype=np.int64)[None, :]
    valid = local < lengths[:, None]
    positions = offsets[:, None] + np.minimum(local, lengths[:, None] - 1)
    return to_device(positions, device, dtype=torch.long), valid


def _padded_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int, *,
    device: torch.device, members: tuple[int, ...] | None = None,
) -> PackedAttention:
    if members is None:
        scenes = len(key_starts) - 1
        longest_key = max(stop - start for start, stop in pairwise(key_starts))
    else:
        scenes = len(members)
        longest_key = max(key_starts[i + 1] - key_starts[i] for i in members)
    key_positions, valid_keys = _padded_attention_rows(key_starts, longest_key, members, device)
    if key_starts == query_starts:
        query_positions, valid_queries = key_positions, valid_keys
    else:
        query_positions, valid_queries = _padded_attention_rows(query_starts, longest_query, members, device)
    if valid_keys is None:
        mask = None
    elif device.type == "mps":
        # Float additive mask avoids MPS bool-mask SDPA conversion overhead (~2x faster).
        float_mask = np.where(valid_keys, 0.0, -float("inf")).astype(np.float32)
        mask = to_device(float_mask, device, dtype=torch.float32)[:, None, None, :]
    else:
        mask = to_device(valid_keys, device, dtype=torch.bool)[:, None, None, :]
    readout = (
        None if valid_queries is None
        else to_device(np.flatnonzero(valid_queries).astype(np.int64), device, dtype=torch.long)
    )

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        heads, head_dim = q.shape[1], q.shape[2]
        qb = q[query_positions].reshape(scenes, longest_query, heads, head_dim).transpose(1, 2)
        kb = k[key_positions].reshape(scenes, longest_key, heads, head_dim).transpose(1, 2)
        vb = v[key_positions].reshape(scenes, longest_key, heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qb, kb, vb, attn_mask=mask, scale=head_dim ** -0.5,
        ).transpose(1, 2).reshape(-1, heads, head_dim)
        return out if readout is None else out[readout]

    return attend


def _bucketed_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
    buckets: tuple[tuple[int, ...], ...], *, device: torch.device,
) -> PackedAttention:
    query_sizes = tuple(stop - start for start, stop in pairwise(query_starts))
    attentions = tuple(
        _padded_scene_attention(
            key_starts, query_starts, max(query_sizes[i] for i in members), device=device, members=members,
        )
        for members in buckets
    )
    if len(attentions) == 1:
        return attentions[0]
    restore = None
    if any(left[-1] >= right[0] for left, right in pairwise(buckets)):
        original_rows = np.empty(query_starts[-1], dtype=np.int64)
        cursor = 0
        for members in buckets:
            for i in members:
                stop = cursor + query_sizes[i]
                original_rows[query_starts[i]:query_starts[i + 1]] = np.arange(cursor, stop, dtype=np.int64)
                cursor = stop
        restore = to_device(original_rows, device, dtype=torch.long)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed = torch.cat([attention(q, k, v) for attention in attentions], dim=0)
        return packed if restore is None else packed[restore]

    return attend


def _bucketed_self_attention(starts: tuple[int, ...], *, device: torch.device) -> PackedAttention:
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for scene, (start, stop) in enumerate(pairwise(starts)):
        length = stop - start
        if length:
            groups[(length - 1).bit_length()].append(scene)
    if not groups:
        return lambda q, k, v: torch.zeros_like(q)
    buckets = tuple(tuple(members) for members in groups.values())
    attention = _bucketed_scene_attention(starts, starts, buckets, device=device)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed = attention(q, k, v)
        pad = q.shape[0] - starts[-1]
        return F.pad(packed, (0, 0, 0, 0, 0, pad)) if pad else packed

    return attend


def _readout_buckets(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int, *, device: torch.device,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    scenes = len(key_starts) - 1
    if device.type == "cpu" or (device.type == "mps" and scenes * longest_query == query_starts[-1]):
        return None
    sizes = np.column_stack((np.diff(key_starts), np.diff(query_starts)))
    padded_keys = scenes * int(sizes[:, 0].max())
    best_score = 1.5
    best_split: tuple[NDArray[np.intp], int] | None = None
    for axis in (0, 1):
        order = np.argsort(sizes[:, axis], kind="stable")
        ordered = sizes[order]
        boundaries = np.flatnonzero(ordered[:-1, axis] != ordered[1:, axis])
        if not boundaries.size:
            continue
        left = np.maximum.accumulate(ordered, axis=0)[boundaries]
        right = np.maximum.accumulate(ordered[::-1], axis=0)[::-1][boundaries + 1]
        cuts = boundaries + 1
        left_keys = cuts * left[:, 0]
        right_keys = (scenes - cuts) * right[:, 0]
        scores = (left_keys * (1 + left[:, 1] / longest_query)
                  + right_keys * (1 + right[:, 1] / longest_query)) / padded_keys
        candidate = int(scores.argmin())
        if scores[candidate] <= best_score:
            best_score = float(scores[candidate])
            best_split = order, int(cuts[candidate])
    if best_split is None:
        return None
    order, cut = best_split
    first = tuple(sorted(order[:cut].tolist()))
    second = tuple(sorted(order[cut:].tolist()))
    return (first, second) if first[0] == 0 else (second, first)


@dataclass(frozen=True, slots=True)
class PackedSceneAttention:
    """Attend independently within each packed scene over matching [T, H, D] Q/K/V."""

    _static_starts: tuple[int, ...] | None
    _device: torch.device
    _use_triton: bool = False
    _prepared: Callable[[], PackedAttention] | None = None

    @staticmethod
    def uses_triton(*, head_width: int, dtype: torch.dtype, device: torch.device) -> bool:
        return (device.type == "cuda" and torch.cuda.is_available()
                and 1 <= head_width <= 64 and dtype in (torch.bfloat16, torch.float32)
                and _cuda_triton_enabled())

    @classmethod
    def for_layout(
        cls, starts: tuple[int, ...], *, head_width: int, dtype: torch.dtype, device: torch.device,
    ) -> PackedSceneAttention:
        if (device.type == "mps" and torch.backends.mps.is_available()
                and head_width in range(8, 65, 8) and dtype in (torch.bfloat16, torch.float32)):
            return cls(None, device)
        if cls.uses_triton(head_width=head_width, dtype=dtype, device=device):
            if (head_width == 32 and dtype == torch.bfloat16 and starts[-1]
                    and torch.cuda.get_device_capability(device) == (8, 9)):
                from kernels._triton_cuda import AttentionTile, prepare_tiled_attention

                # L4 forward + VJP sweep. Keep the 32-key reduction order.
                prepared = prepare_tiled_attention(starts, starts, device=device, tile=AttentionTile(64, 32, 2, 2))
                return cls(starts, device, _use_triton=True, _prepared=prepared)
            return cls(starts, device, _use_triton=True)
        return cls(starts, device)

    def prepare(self) -> PackedSceneAttention:
        if not self._use_triton or self._prepared is not None:
            return self
        from kernels._triton_cuda import prepare_tiled_attention
        starts = self._static_starts
        assert starts is not None
        return PackedSceneAttention(starts, self._device, True, prepare_tiled_attention(starts, starts, device=self._device))

    def bind(self, offsets: torch.Tensor) -> PackedAttention:
        if self._prepared is not None:
            return self._prepared()
        if self._static_starts is None:
            return _tiled_mps_attention(offsets)
        if self._device.type == "cuda":
            if self._use_triton:
                from kernels._triton_cuda import triton_scene_attention
                return triton_scene_attention(self._static_starts, device=self._device)
            return _bucketed_self_attention(self._static_starts, device=self._device)
        return partial(_native_scene_attention, starts=self._static_starts)


def packed_scene_readout_uses_padding(max_queries: int, *, device: torch.device | None = None) -> bool:
    if device is None:
        return True
    if device.type == "mps" and torch.backends.mps.is_available():
        return max_queries > _MAX_SEGMENTED_QUERIES
    return not (device.type == "cuda" and torch.cuda.is_available() and _cuda_triton_enabled())


def prepare_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> Callable[[], PackedAttention]:
    if device.type == "cuda" and torch.cuda.is_available() and _cuda_triton_enabled():
        from kernels._triton_cuda import prepare_segmented_readout
        return prepare_segmented_readout(key_starts, query_starts, device=device)
    return partial(packed_scene_readout_attention, key_starts, query_starts, device=device)


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> PackedAttention:
    """Attend from selected packed rows to each scene's full key/value span."""
    longest_query = max(stop - start for start, stop in pairwise(query_starts))
    if packed_scene_readout_uses_padding(longest_query, device=device):
        buckets = _readout_buckets(key_starts, query_starts, longest_query, device=device)
        if buckets is not None:
            return _bucketed_scene_attention(key_starts, query_starts, buckets, device=device)
        return _padded_scene_attention(key_starts, query_starts, longest_query, device=device)

    if device.type == "cuda":
        return prepare_readout_attention(key_starts, query_starts, device=device)()

    uniform = all(stop - start == longest_query for start, stop in pairwise(query_starts))
    q_mode = longest_query if uniform else 0
    offsets, query_offsets = pack_indices_to_device((key_starts, query_starts), device, dtype=torch.int32)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        result = _MPSSegmentedReadout.apply(q, k, v, offsets, query_offsets, q_mode)
        assert isinstance(result, torch.Tensor)
        return result

    return attend
