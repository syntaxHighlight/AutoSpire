"""Packed Scene readout for up to two queries per segment, with a first-order VJP.

Q is [total query, head, width], K/V are [total entity, head, width].
Each SIMD group owns one scene/head in the forward and query backward, or one
entity/head in the K/V backward. Softmax and gradient accumulation use FP32.
"""

from collections.abc import Callable
from functools import cache
from typing import Protocol, cast

import mlx.core as mx


class _MetalKernel(Protocol):
    def __call__(self, *, inputs: list[mx.array], template: list[tuple[str, int]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype]
                 ) -> list[mx.array]: ...


_Primals = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Primals, _Outputs, _Outputs], _Primals]


class _SegmentedFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 query_offsets: mx.array) -> _Outputs: ...
    def vjp(self, function: _VJP) -> _VJP: ...


# Q is a compile-time query count for uniform segments, or zero for ragged 1/2.
_QUERY_RANGE = r'''
    constexpr uint max_queries = Q == 1 ? 1 : 2;
    const uint first = Q == 0 ? query_offsets[scene] : scene * Q;
    const uint count = Q == 0 ? query_offsets[scene + 1] - first : Q;
    // Each query is H rows apart, including in the ragged layout.
    const uint row = first * H + head;
'''
_INPUTS = ['q', 'k', 'v', 'offsets', 'query_offsets']
_BACKWARD_INPUTS = [*_INPUTS, 'out', 'lse', 'cotangent']


@cache
def _forward_kernel() -> _MetalKernel:
    return cast(_MetalKernel, mx.fast.metal_kernel(
        name='scene_segmented_attention_forward', input_names=_INPUTS,
        output_names=['out', 'lse'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y;
    uint scene = item / H, head = item % H;
''' + _QUERY_RANGE + r'''
    constexpr uint blocks = (D + 31) / 32;
    float queries[max_queries][blocks], accum[max_queries][blocks] = {};
    float maximum[max_queries], denominator[max_queries] = {};
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {
        if (i >= count) break;
        maximum[i] = -INFINITY;
        for (uint d = lane; d < D; d += 32)
            queries[i][d / 32] = float(q[(row + i * H) * D + d]);
    }
    for (uint entity = offsets[scene]; entity < offsets[scene + 1]; ++entity) {
        const uint base = (entity * H + head) * D;
        float dot[max_queries] = {};
        for (uint d = lane; d < D; d += 32) {
            const float key = float(k[base + d]);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {
                if (i >= count) break;
                dot[i] += queries[i][d / 32] * key;
            }
        }
        float carry[max_queries], weight[max_queries];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < max_queries; ++i) {
            if (i >= count) break;
            float score = simd_sum(dot[i]) * rsqrt(float(D));
            float next = max(maximum[i], score);
            carry[i] = exp(maximum[i] - next);
            weight[i] = exp(score - next);
            denominator[i] = carry[i] * denominator[i] + weight[i];
            maximum[i] = next;
        }
        for (uint d = lane; d < D; d += 32) {
            const float value = float(v[base + d]);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {
                if (i >= count) break;
                accum[i][d / 32] = carry[i] * accum[i][d / 32] + weight[i] * value;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {
        if (i >= count) break;
        const uint query_row = row + i * H;
        for (uint d = lane; d < D; d += 32)
            out[query_row * D + d] = accum[i][d / 32] / denominator[i];
        if (lane == 0) lse[query_row] = maximum[i] + log(denominator[i]);
    }
'''))


@cache
def _query_backward_kernel() -> _MetalKernel:
    return cast(_MetalKernel, mx.fast.metal_kernel(
        name='scene_segmented_attention_dq', input_names=_BACKWARD_INPUTS, output_names=['dq'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y;
    uint scene = item / H, head = item % H;
''' + _QUERY_RANGE + r'''
    constexpr uint blocks = (D + 31) / 32;
    float queries[max_queries][blocks], dout[max_queries][blocks], accum[max_queries][blocks] = {};
    float delta[max_queries], log_sum[max_queries];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {
        if (i >= count) break;
        const uint query_row = row + i * H;
        float dot = 0.0f;
        for (uint d = lane; d < D; d += 32) {
            const uint index = query_row * D + d;
            queries[i][d / 32] = float(q[index]);
            dout[i][d / 32] = float(cotangent[index]);
            dot += dout[i][d / 32] * out[index];
        }
        delta[i] = simd_sum(dot);
        log_sum[i] = lse[query_row];
    }
    for (uint entity = offsets[scene]; entity < offsets[scene + 1]; ++entity) {
        const uint base = (entity * H + head) * D;
        float keys[blocks], dot[max_queries] = {}, dp[max_queries] = {};
        for (uint d = lane; d < D; d += 32) {
            const float key = float(k[base + d]), value = float(v[base + d]);
            keys[d / 32] = key;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < max_queries; ++i) {
                if (i >= count) break;
                dot[i] += queries[i][d / 32] * key;
                dp[i] += dout[i][d / 32] * value;
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < max_queries; ++i) {
            if (i >= count) break;
            float probability = exp(simd_sum(dot[i]) * rsqrt(float(D)) - log_sum[i]);
            float dz = probability * (simd_sum(dp[i]) - delta[i]) * rsqrt(float(D));
            for (uint d = lane; d < D; d += 32)
                accum[i][d / 32] += dz * keys[d / 32];
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {
        if (i >= count) break;
        for (uint d = lane; d < D; d += 32)
            dq[(row + i * H) * D + d] = accum[i][d / 32];
    }
'''))


@cache
def _entity_backward_kernel() -> _MetalKernel:
    return cast(_MetalKernel, mx.fast.metal_kernel(
        name='scene_segmented_attention_dkv', input_names=_BACKWARD_INPUTS, output_names=['dk', 'dv'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y, entity = item / H, head = item % H;
    const uint B = uint(offsets_shape[0] - 1);
    // Find the first scene whose end offset is greater than this entity.
    uint scene = 0, upper = B;
    while (scene < upper) {
        uint middle = scene + (upper - scene) / 2;
        if (entity >= uint(offsets[middle + 1])) scene = middle + 1;
        else upper = middle;
    }
    if (scene == B) {
        for (uint d = lane; d < D; d += 32) {
            dk[item * D + d] = 0;
            dv[item * D + d] = 0;
        }
        return;
    }
''' + _QUERY_RANGE + r'''
    constexpr uint blocks = (D + 31) / 32;
    float keys[blocks], values[blocks], dkeys[blocks] = {}, dvalues[blocks] = {};
    for (uint d = lane; d < D; d += 32) {
        keys[d / 32] = float(k[item * D + d]);
        values[d / 32] = float(v[item * D + d]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < max_queries; ++i) {
        if (i >= count) break;
        const uint query_row = row + i * H;
        float queries[blocks], dout[blocks], dot = 0.0f, dp = 0.0f, delta = 0.0f;
        for (uint d = lane; d < D; d += 32) {
            const uint index = query_row * D + d;
            queries[d / 32] = float(q[index]);
            dout[d / 32] = float(cotangent[index]);
            dot += queries[d / 32] * keys[d / 32];
            dp += dout[d / 32] * values[d / 32];
            delta += dout[d / 32] * out[index];
        }
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[query_row]);
        float dz = probability * (simd_sum(dp) - simd_sum(delta)) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32) {
            dkeys[d / 32] += dz * queries[d / 32];
            dvalues[d / 32] += probability * dout[d / 32];
        }
    }
    for (uint d = lane; d < D; d += 32) {
        dk[item * D + d] = dkeys[d / 32];
        dv[item * D + d] = dvalues[d / 32];
    }
'''))


def _template(q: mx.array, batch: int) -> list[tuple[str, int]]:
    queries, heads, width = q.shape
    count, remainder = divmod(queries, batch)
    return [('H', heads), ('D', width), ('Q', 0 if remainder else count)]


def _segmented_forward(q: mx.array, k: mx.array, v: mx.array,
                       offsets: mx.array, query_offsets: mx.array) -> _Outputs:
    batch, heads = offsets.size - 1, q.shape[1]
    out, lse = _forward_kernel()(inputs=[q, k, v, offsets, query_offsets],
        template=_template(q, batch),
        grid=(32, batch * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_segmented = cast(_SegmentedFunction, mx.custom_function(_segmented_forward))


@_segmented.vjp
def _segmented_vjp(primals: _Primals, cotangents: _Outputs, outputs: _Outputs) -> _Primals:
    q, k, v, offsets, query_offsets = primals
    batch, heads = offsets.size - 1, q.shape[1]
    inputs = [*primals, *outputs, cotangents[0]]
    template = _template(q, batch)
    dq, = _query_backward_kernel()(inputs=inputs, template=template,
        grid=(32, batch * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape], output_dtypes=[mx.float32])
    dk, dv = _entity_backward_kernel()(inputs=inputs, template=template,
        grid=(32, k.shape[0] * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[mx.float32, mx.float32])
    return (dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype),
            mx.zeros_like(offsets), mx.zeros_like(query_offsets))


def segmented_readout(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                      query_offsets: mx.array) -> mx.array:
    """Read up to two queries per nonempty segment with matching Q/K/V head layouts."""
    output, _ = _segmented(q, k, v, offsets, query_offsets)
    return output.astype(q.dtype)
