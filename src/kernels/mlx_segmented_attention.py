"""Noncausal segmented read attention and its first-order VJP on MLX Metal.

Q is [scene, head, query, width], K/V are [total entity, head, width].
All reductions use FP32. Each SIMD group owns a query or an entity/head, so
backward needs neither atomics nor a scene-by-total-entity score matrix.
The equations are ordinary softmax attention; no third-party kernel is copied.
"""

from collections.abc import Callable
from typing import Protocol, cast

import mlx.core as mx


class _MetalKernel(Protocol):
    def __call__(self, *, inputs: list[mx.array], template: list[tuple[str, int]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype]
                 ) -> list[mx.array]: ...


_Primals = tuple[mx.array, mx.array, mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Primals, _Outputs, _Outputs], _Primals]


class _SegmentedFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array
                 ) -> _Outputs: ...
    def vjp(self, function: _VJP) -> _VJP: ...


# MLX annotates these extension factories as object; their public callable
# contracts are confined to the typed adapters above.


_FORWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='scene_segmented_attention_forward', input_names=['q', 'k', 'v', 'offsets'],
    output_names=['out', 'lse'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint scene = row / (H * Q), head = (row / Q) % H;
    uint start = offsets[scene], end = offsets[scene + 1];
    float accum[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) accum[t] = 0.0f;
    float maximum = -INFINITY, denominator = 0.0f;
    for (uint entity = start; entity < end; ++entity) {
        float dot = 0.0f;
        for (uint d = lane; d < D; d += 32)
            dot += float(q[row * D + d]) * float(k[(entity * H + head) * D + d]);
        float score = simd_sum(dot) * rsqrt(float(D));
        float next = max(maximum, score);
        float carry = exp(maximum - next), weight = exp(score - next);
        denominator = carry * denominator + weight;
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] = carry * accum[d / 32] + weight * float(v[(entity * H + head) * D + d]);
        maximum = next;
    }
    for (uint d = lane; d < D; d += 32)
        out[row * D + d] = end > start ? accum[d / 32] / denominator : 0.0f;
    if (lane == 0) lse[row] = end > start ? maximum + log(denominator) : -INFINITY;
'''))

_QUERY_BACKWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='scene_segmented_attention_dq',
    input_names=['q', 'k', 'v', 'offsets', 'out', 'lse', 'cotangent'],
    output_names=['dq'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint scene = row / (H * Q), head = (row / Q) % H;
    float delta = 0.0f;
    for (uint d = lane; d < D; d += 32)
        delta += float(cotangent[row * D + d]) * out[row * D + d];
    delta = simd_sum(delta);
    float accum[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) accum[t] = 0.0f;
    for (uint entity = offsets[scene]; entity < offsets[scene + 1]; ++entity) {
        float dot = 0.0f, dp = 0.0f;
        for (uint d = lane; d < D; d += 32) {
            dot += float(q[row * D + d]) * float(k[(entity * H + head) * D + d]);
            dp += float(cotangent[row * D + d]) * float(v[(entity * H + head) * D + d]);
        }
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[row]);
        float dz = probability * (simd_sum(dp) - delta) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] += dz * float(k[(entity * H + head) * D + d]);
    }
    for (uint d = lane; d < D; d += 32) dq[row * D + d] = accum[d / 32];
'''))

_ENTITY_BACKWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='scene_segmented_attention_dkv',
    input_names=['q', 'k', 'v', 'offsets', 'out', 'lse', 'cotangent'],
    output_names=['dk', 'dv'], source=r'''
    uint lane = thread_position_in_grid.x;
    uint item = thread_position_in_grid.y, entity = item / H, head = item % H;
    // Upper-bound search skips empty segments and excludes unused capacity.
    // PMA can have thousands of short Action segments, so a linear owner scan
    // would make this entity/head backward quadratic in the segment count.
    uint scene = 0, upper = B;
    while (scene < upper) {
        uint middle = scene + (upper - scene) / 2;
        if (entity >= uint(offsets[middle + 1])) scene = middle + 1;
        else upper = middle;
    }
    float ak[(D + 31) / 32], av[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) { ak[t] = 0.0f; av[t] = 0.0f; }
    if (scene < B && entity >= uint(offsets[scene])) {
        for (uint query = 0; query < Q; ++query) {
            uint row = (scene * H + head) * Q + query;
            float dot = 0.0f, dp = 0.0f, delta = 0.0f;
            for (uint d = lane; d < D; d += 32) {
                dot += float(q[row * D + d]) * float(k[item * D + d]);
                dp += float(cotangent[row * D + d]) * float(v[item * D + d]);
                delta += float(cotangent[row * D + d]) * out[row * D + d];
            }
            float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[row]);
            float dz = probability * (simd_sum(dp) - simd_sum(delta)) * rsqrt(float(D));
            for (uint d = lane; d < D; d += 32) {
                ak[d / 32] += dz * float(q[row * D + d]);
                av[d / 32] += probability * float(cotangent[row * D + d]);
            }
        }
    }
    for (uint d = lane; d < D; d += 32) {
        dk[item * D + d] = ak[d / 32]; dv[item * D + d] = av[d / 32];
    }
'''))


def _segmented_forward(q: mx.array, k: mx.array, v: mx.array,
               offsets: mx.array) -> tuple[mx.array, mx.array]:
    batch, heads, queries, width = q.shape
    out, lse = _FORWARD(inputs=[q, k, v, offsets],
        template=[('H', heads), ('Q', queries), ('D', width)],
        grid=(32, batch * heads * queries, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_segmented = cast(_SegmentedFunction, mx.custom_function(_segmented_forward))


@_segmented.vjp
def _segmented_vjp(primals: tuple[mx.array, mx.array, mx.array, mx.array],
                   cotangents: tuple[mx.array, mx.array],
                   outputs: tuple[mx.array, mx.array]
                   ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    q, k, v, offsets = primals
    batch, heads, queries, width = q.shape
    inputs = [q, k, v, offsets, *outputs, cotangents[0]]
    template = [('B', batch), ('H', heads), ('Q', queries), ('D', width)]
    dq, = _QUERY_BACKWARD(inputs=inputs, template=template,
        grid=(32, batch * heads * queries, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape], output_dtypes=[mx.float32])
    dk, dv = _ENTITY_BACKWARD(inputs=inputs, template=template,
        grid=(32, k.shape[0] * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[mx.float32, mx.float32])
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype), mx.zeros_like(offsets)


def segmented_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
    """Offsets are validated Host data; empty segments and trailing entities contribute zero."""
    if (q.ndim != 4 or k.ndim != 3 or k.shape != v.shape
            or q.shape[1] != k.shape[1] or q.shape[-1] != k.shape[-1]
            or offsets.shape != (q.shape[0] + 1,)):
        raise ValueError('segmented Scene attention requires matching Q/K/V and scene offsets')
    output, _ = _segmented(q, k, v, mx.stop_gradient(offsets))
    return output.astype(q.dtype)
