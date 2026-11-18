"""Generic-width causal attention over packed sequences and its first-order VJP.

Q/K/V share [capacity, head, width]. Host-validated int32 offsets delimit
contiguous sequences, including empty sequences; unused capacity contributes
zero output and gradient. Each SIMD group owns one token/head, and all softmax
and gradient reductions use FP32 without a global token-by-token score table.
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


class _PackedFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array
                 ) -> _Outputs: ...
    def vjp(self, function: _VJP) -> _VJP: ...


# Find the first segment whose end exceeds this token. The upper-bound search
# skips repeated offsets and identifies capacity tail without reading Host data.
_TOKEN_SEGMENT = r'''
    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y, token = row / H, head = row % H;
    uint lower = 0, upper = B;
    while (lower < upper) {
        uint middle = lower + (upper - lower) / 2;
        if (token >= uint(offsets[middle + 1])) lower = middle + 1;
        else upper = middle;
    }
    uint start = 0, end = 0;
    if (lower < B && token >= uint(offsets[lower])) {
        start = uint(offsets[lower]);
        end = uint(offsets[lower + 1]);
    }
'''


# MLX's extension factories are annotated as object; keep their callable
# contracts confined to these typed adapters, as in segmented attention.
_FORWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='causal_generic_attention_forward', input_names=['q', 'k', 'v', 'offsets'],
    output_names=['out', 'lse'], source=_TOKEN_SEGMENT + r'''
    float accum[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) accum[t] = 0.0f;
    float maximum = -INFINITY, denominator = 0.0f;
    for (uint key = start; key < min(end, token + 1); ++key) {
        uint key_row = key * H + head;
        float dot = 0.0f;
        for (uint d = lane; d < D; d += 32)
            dot += float(q[row * D + d]) * float(k[key_row * D + d]);
        float score = simd_sum(dot) * rsqrt(float(D));
        float next = max(maximum, score);
        float carry = exp(maximum - next), weight = exp(score - next);
        denominator = carry * denominator + weight;
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] = carry * accum[d / 32] + weight * float(v[key_row * D + d]);
        maximum = next;
    }
    for (uint d = lane; d < D; d += 32)
        out[row * D + d] = end > start ? accum[d / 32] / denominator : 0.0f;
    if (lane == 0) lse[row] = end > start ? maximum + log(denominator) : -INFINITY;
'''))

_QUERY_BACKWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='causal_generic_attention_dq',
    input_names=['q', 'k', 'v', 'offsets', 'out', 'lse', 'cotangent'],
    output_names=['dq'], source=_TOKEN_SEGMENT + r'''
    float delta = 0.0f;
    for (uint d = lane; d < D; d += 32)
        delta += float(cotangent[row * D + d]) * float(out[row * D + d]);
    delta = simd_sum(delta);
    float accum[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) accum[t] = 0.0f;
    for (uint key = start; key < min(end, token + 1); ++key) {
        uint key_row = key * H + head;
        float dot = 0.0f, dp = 0.0f;
        for (uint d = lane; d < D; d += 32) {
            dot += float(q[row * D + d]) * float(k[key_row * D + d]);
            dp += float(cotangent[row * D + d]) * float(v[key_row * D + d]);
        }
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[row]);
        float dz = probability * (simd_sum(dp) - delta) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] += dz * float(k[key_row * D + d]);
    }
    for (uint d = lane; d < D; d += 32) dq[row * D + d] = accum[d / 32];
'''))

_KEY_VALUE_BACKWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='causal_generic_attention_dkv',
    input_names=['q', 'k', 'v', 'offsets', 'out', 'lse', 'cotangent'],
    output_names=['dk', 'dv'], source=_TOKEN_SEGMENT + r'''
    float ak[(D + 31) / 32], av[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) { ak[t] = 0.0f; av[t] = 0.0f; }
    for (uint query = max(start, token); query < end; ++query) {
        uint query_row = query * H + head;
        float dot = 0.0f, dp = 0.0f, delta = 0.0f;
        for (uint d = lane; d < D; d += 32) {
            dot += float(q[query_row * D + d]) * float(k[row * D + d]);
            dp += float(cotangent[query_row * D + d]) * float(v[row * D + d]);
            delta += float(cotangent[query_row * D + d]) * float(out[query_row * D + d]);
        }
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - lse[query_row]);
        float dz = probability * (simd_sum(dp) - simd_sum(delta)) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32) {
            ak[d / 32] += dz * float(q[query_row * D + d]);
            av[d / 32] += probability * float(cotangent[query_row * D + d]);
        }
    }
    for (uint d = lane; d < D; d += 32) {
        dk[row * D + d] = ak[d / 32]; dv[row * D + d] = av[d / 32];
    }
'''))


def _packed_forward(q: mx.array, k: mx.array, v: mx.array,
                    offsets: mx.array) -> _Outputs:
    capacity, heads, width = q.shape
    if capacity == 0:
        return q.astype(mx.float32), mx.zeros(q.shape[:-1], dtype=mx.float32)
    out, lse = _FORWARD(inputs=[q, k, v, offsets],
        template=[('B', offsets.shape[0] - 1), ('H', heads), ('D', width)],
        grid=(32, capacity * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_packed = cast(_PackedFunction, mx.custom_function(_packed_forward))


@_packed.vjp
def _packed_vjp(primals: _Primals, cotangents: _Outputs,
                outputs: _Outputs) -> _Primals:
    q, k, v, offsets = primals
    capacity, heads, width = q.shape
    if capacity == 0:
        return mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v), mx.zeros_like(offsets)
    inputs = [q, k, v, offsets, *outputs, cotangents[0]]
    template = [('B', offsets.shape[0] - 1), ('H', heads), ('D', width)]
    dq, = _QUERY_BACKWARD(inputs=inputs, template=template,
        grid=(32, capacity * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[q.shape], output_dtypes=[mx.float32])
    dk, dv = _KEY_VALUE_BACKWARD(inputs=inputs, template=template,
        grid=(32, capacity * heads, 1), threadgroup=(32, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[mx.float32, mx.float32])
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype), mx.zeros_like(offsets)


def causal_generic_attention(q: mx.array, k: mx.array, v: mx.array,
                          offsets: mx.array) -> mx.array:
    """Attend causally within Host-validated offsets for arbitrary head widths.

    Offsets must start at zero, be nondecreasing, and end at or before capacity.
    These value invariants belong to Host preparation so this path never needs
    a device-to-Host synchronization. Repeated offsets and unused tail are valid.
    """
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] == 0 or q.shape[2] == 0
            or offsets.ndim != 1 or offsets.shape[0] == 0):
        raise ValueError('causal attention requires matching [T,H,D] Q/K/V and offsets')
    if (q.dtype not in (mx.float16, mx.bfloat16, mx.float32)
            or k.dtype != q.dtype or v.dtype != q.dtype or offsets.dtype != mx.int32):
        raise ValueError('causal attention requires matching floating Q/K/V and int32 offsets')
    output, _ = _packed(q, k, v, mx.stop_gradient(offsets))
    return output.astype(q.dtype)
