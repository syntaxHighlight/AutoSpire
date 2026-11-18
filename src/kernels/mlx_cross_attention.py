"""Segmented rectangular cross attention with FP32 SIMD matrix accumulation.

No entity-square bias/scores or batch-by-total-entity table is constructed.
Saved maxima and inverse denominators avoid subtracting large log-sum-exp
values during backward probability reconstruction. Only first-order reverse mode is supported by the tiled path. Host preparation
owns offset values: zero start, monotonic int32, end <= packed capacity.
"""
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx

from kernels.mlx_segmented_attention import segmented_attention


class _Kernel(Protocol):
    def __call__(self, *, inputs: list[mx.array],
                 template: list[tuple[str, int | bool | mx.Dtype]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype]
                 ) -> list[mx.array]: ...


_Inputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Inputs, _Outputs, _Outputs], _Inputs]


class _Function(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 tiles: mx.array) -> _Outputs: ...
    def vjp(self, function: _VJP) -> _VJP: ...


# Keep stored and recomputed score rounding identical even with Metal fast math.
# In particular score*scale-max must not contract after max was stored rounded.
_ROUNDING_HEADER = '#pragma clang fp contract(off)\n'
_HEADER = Path(__file__).with_name('mlx_scene_attention_mma.h').read_text() + _ROUNDING_HEADER
_QUERY_LOCATE = r'''
    uint lid = thread_position_in_threadgroup.x;
    uint lane = lid % 32, sg = lid / 32;
    uint tile = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    uint seg = tile / ((Q + 31) / 32);
    uint start = uint(offsets[seg]), end = uint(offsets[seg + 1]);
    uint length = end - start;
    uint primary = (tile % ((Q + 31) / 32)) * 32 + sg * 8;
    uint2 coord = fragment_coord(lane);
'''
_ENTITY_LOCATE = r'''
    uint lid = thread_position_in_threadgroup.x;
    uint lane = lid % 32, sg = lid / 32;
    uint tile = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    if (tile >= uint(tiles[B + 1])) return;
    uint seg = 0, upper = B + 1;
    while (seg < upper) {
        uint middle = (seg + upper) / 2;
        if (tile >= uint(tiles[middle + 1])) seg = middle + 1;
        else upper = middle;
    }
    uint start = uint(offsets[seg]);
    uint end = seg < B ? uint(offsets[seg + 1]) : T;
    uint length = end - start;
    uint primary = (tile - uint(tiles[seg])) * 32 + sg * 8;
    uint2 coord = fragment_coord(lane);
    if (seg == B) {
        for (uint i = lane; i < 8 * D; i += 32) if (primary + i / D < length) {
            uint p = ((start + primary + i / D) * H + head) * D + i % D;
            grad1[p] = 0;
            grad2[p] = 0;
        }
        return;
    }
'''

_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_tiled_forward', input_names=['q', 'k', 'v', 'offsets', 'tiles'],
    output_names=['out', 'stats'], header=_HEADER, source=_QUERY_LOCATE + r'''
    // Four SIMD groups share K/V. Fixed Q and running O stay in registers.
    threadgroup float bk[32 * D], bv[32 * D], probabilities[4 * 8 * 32];
    threadgroup float* probability = probabilities + sg * 8 * 32;
    simdgroup_float8x8 aq[D / 8], accum[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
        aq[d] = load_fragment<1, D>(q, (seg * H + head) * Q + primary, 0, d * 8, (seg * H + head + 1) * Q, coord);
        accum[d] = zero_fragment();
    }
    float maximum = -INFINITY, denominator = 0;
    for (uint key = 0; key < length; key += 32) {
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = key + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            bk[i] = r < length ? float(k[p]) : 0;
            bv[i] = r < length ? float(v[p]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scores[4];
        float local_maximum = -INFINITY;
        for (uint j = 0; j < 4; ++j) {
            scores[j] = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right;
                simdgroup_load(right, bk + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[j], aq[d], right, scores[j]);
            }
            for (uint u = 0; u < 2; ++u) {
                uint qr = primary + coord.y, kr = key + j * 8 + coord.x + u;
                float s = -INFINITY;
                if (qr < Q && kr < length)
                    s = scores[j].thread_elements()[u] * rsqrt(float(D));
                scores[j].thread_elements()[u] = s;
                local_maximum = max(local_maximum, s);
            }
        }
        local_maximum = max(local_maximum, simd_shuffle_xor(local_maximum, ushort(1)));
        local_maximum = max(local_maximum, simd_shuffle_xor(local_maximum, ushort(8)));
        float next = max(maximum, local_maximum);
        float carry = isfinite(next) ? exp(maximum - next) : 0;
        float local_sum = 0;
        for (uint j = 0; j < 4; ++j) {
            for (uint u = 0; u < 2; ++u) {
                float p = isfinite(next) ? exp(scores[j].thread_elements()[u] - next) : 0;
                scores[j].thread_elements()[u] = p;
                local_sum += p;
            }
            simdgroup_store(scores[j], probability + j * 8, 32);
        }
        local_sum += simd_shuffle_xor(local_sum, ushort(1));
        local_sum += simd_shuffle_xor(local_sum, ushort(8));
        denominator = denominator * carry + local_sum;
        maximum = next;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < D / 8; ++d) {
            for (uint u = 0; u < 2; ++u) accum[d].thread_elements()[u] *= carry;
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 left, right;
                simdgroup_load(left, probability + j * 8, 32);
                simdgroup_load(right, bv + j * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(accum[d], left, right, accum[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = primary + coord.y;
    if (row < Q) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u)
                out[((seg * H + head) * Q + row) * D + d * 8 + coord.x + u]
                    = denominator > 0 ? accum[d].thread_elements()[u] / denominator : 0;
        if (coord.x == 0) {
            uint qi = (seg * H + head) * Q + row;
            stats[qi * 2] = maximum;
            stats[qi * 2 + 1] = denominator > 0 ? 1.0f / denominator : 0;
        }
    }
'''))

_BACKWARD_SOURCE = r'''
    threadgroup float b[32 * D], e[32 * D];
    threadgroup float derivative[4 * 8 * 32], probabilities[4 * 8 * 32];
    threadgroup float* ds = derivative + sg * 8 * 32;
    threadgroup float* prob = probabilities + sg * 8 * 32;
    simdgroup_float8x8 a[D / 8], c[D / 8], acc1[D / 8], acc2[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
        if (KV) {
            a[d] = load_fragment<H, D>(k, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(v, start + primary, head, d * 8, end, coord);
        } else {
            a[d] = load_fragment<1, D>(q, (seg * H + head) * Q + primary, 0, d * 8, (seg * H + head + 1) * Q, coord);
            c[d] = load_fragment<1, D>(dout, (seg * H + head) * Q + primary, 0, d * 8, (seg * H + head + 1) * Q, coord);
        }
        acc1[d] = zero_fragment();
        acc2[d] = zero_fragment();
    }
    for (uint secondary = 0; secondary < (KV ? Q : length); secondary += 32) {
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = secondary + i / D;
            uint p = KV ? ((seg * H + head) * Q + r) * D + i % D
                        : ((start + r) * H + head) * D + i % D;
            b[i] = r < (KV ? Q : length) ? (KV ? float(q[p]) : float(k[p])) : 0;
            e[i] = r < (KV ? Q : length) ? (KV ? float(dout[p]) : float(v[p])) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 score = zero_fragment(), dp = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right1, right2;
                simdgroup_load(right1, b + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_load(right2, e + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(score, a[d], right1, score);
                simdgroup_multiply_accumulate(dp, c[d], right2, dp);
            }
            for (uint u = 0; u < 2; ++u) {
                uint qr = KV ? secondary + j * 8 + coord.x + u : primary + coord.y;
                uint kr = KV ? primary + coord.y : secondary + j * 8 + coord.x + u;
                float p = 0, dz = 0;
                if (qr < Q && kr < length) {
                    uint qi = (seg * H + head) * Q + qr;
                    float z = score.thread_elements()[u] * rsqrt(float(D));
                    p = stats[qi * 2 + 1] > 0
                        ? exp(z - stats[qi * 2]) * stats[qi * 2 + 1] : 0;
                    dz = p * (dp.thread_elements()[u] - delta[qi]);
                }
                score.thread_elements()[u] = dz;
                dp.thread_elements()[u] = p;
            }
            simdgroup_store(score, ds + j * 8, 32);
            if (KV) simdgroup_store(dp, prob + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < D / 8; ++d) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 left, right;
                simdgroup_load(left, ds + j * 8, 32);
                simdgroup_load(right, b + j * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(acc1[d], left, right, acc1[d]);
                if (KV) {
                    simdgroup_load(left, prob + j * 8, 32);
                    simdgroup_load(right, e + j * 8 * D + d * 8, D);
                    simdgroup_multiply_accumulate(acc2[d], left, right, acc2[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = primary + coord.y;
    if (row < (KV ? length : Q)) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u) {
                uint p = KV ? ((start + row) * H + head) * D + d * 8 + coord.x + u
                            : ((seg * H + head) * Q + row) * D + d * 8 + coord.x + u;
                grad1[p] = Grad(acc1[d].thread_elements()[u] * rsqrt(float(D)));
                if (KV) grad2[p] = Grad(acc2[d].thread_elements()[u]);
            }
    }
'''

_BACKWARD_INPUTS = ['q', 'k', 'v', 'offsets', 'tiles', 'stats', 'dout', 'delta']
_DQ = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_tiled_dq', input_names=_BACKWARD_INPUTS,
    output_names=['grad1', 'grad2'], header=_HEADER,
    source=_QUERY_LOCATE + _BACKWARD_SOURCE))
_DKV = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_tiled_dkv', input_names=_BACKWARD_INPUTS,
    output_names=['grad1', 'grad2'], header=_HEADER,
    source=_ENTITY_LOCATE + _BACKWARD_SOURCE))





# Recompute P and dP in matrix tiles and accumulate E_P[dP] directly.
# Using out.dot(dout) here loses small residuals at nearly one-hot rows.
_DELTA = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_tiled_delta', input_names=['q', 'k', 'v', 'offsets', 'stats', 'dout'],
    output_names=['delta'], header=_HEADER, source=_QUERY_LOCATE + r'''
    threadgroup float bk[32 * D], bv[32 * D];
    simdgroup_float8x8 aq[D / 8], cq[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
        aq[d] = load_fragment<1, D>(q, (seg * H + head) * Q + primary, 0,
            d * 8, (seg * H + head + 1) * Q, coord);
        cq[d] = load_fragment<1, D>(dout, (seg * H + head) * Q + primary, 0,
            d * 8, (seg * H + head + 1) * Q, coord);
    }
    uint qr = primary + coord.y;
    uint qi = (seg * H + head) * Q + qr;
    float result = 0;
    for (uint key = 0; key < length; key += 32) {
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = key + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            bk[i] = r < length ? float(k[p]) : 0;
            bv[i] = r < length ? float(v[p]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float partial = 0;
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 score = zero_fragment(), dp = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right1, right2;
                simdgroup_load(right1, bk + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_load(right2, bv + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(score, aq[d], right1, score);
                simdgroup_multiply_accumulate(dp, cq[d], right2, dp);
            }
            for (uint u = 0; u < 2; ++u) {
                uint kr = key + j * 8 + coord.x + u;
                if (qr < Q && kr < length) {
                    float z = score.thread_elements()[u] * rsqrt(float(D));
                    float probability = exp(z - stats[qi * 2]) * stats[qi * 2 + 1];
                    partial += probability * dp.thread_elements()[u];
                }
            }
        }
        partial += simd_shuffle_xor(partial, ushort(1));
        partial += simd_shuffle_xor(partial, ushort(8));
        result += partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qr < Q && coord.x == 0) delta[qi] = result;
'''))

def _parameters(q: mx.array, k: mx.array) -> list[tuple[str, int | bool | mx.Dtype]]:
    batch, heads, queries, width = q.shape
    return [('B', batch), ('H', heads), ('Q', queries), ('D', width),
            ('T', k.shape[0]), ('Grad', q.dtype)]


def _query_grid(q: mx.array) -> tuple[int, int, int]:
    return 128 * q.shape[0] * ((q.shape[2] + 31) // 32), q.shape[1], 1


def _forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
             tiles: mx.array) -> _Outputs:
    out, stats = _FORWARD(inputs=[q, k, v, offsets, tiles], template=_parameters(q, k),
        grid=_query_grid(q), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (*q.shape[:-1], 2)], output_dtypes=[mx.float32, mx.float32])
    return out, stats


_attention = cast(_Function, mx.custom_function(_forward))


@_attention.vjp
def _vjp(primals: _Inputs, cotangents: _Outputs, outputs: _Outputs) -> _Inputs:
    q, k, v, offsets, tiles = primals
    out, stats = outputs
    dout = cotangents[0].astype(mx.float32)
    parameters = _parameters(q, k)
    delta, = _DELTA(inputs=[q, k, v, offsets, stats, dout], template=parameters,
        grid=_query_grid(q), threadgroup=(128, 1, 1),
        output_shapes=[q.shape[:-1]], output_dtypes=[mx.float32])
    inputs = [*primals, stats, dout, delta]
    dq, _ = _DQ(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_query_grid(q), threadgroup=(128, 1, 1), output_shapes=[q.shape, (1,)],
        output_dtypes=[q.dtype, mx.float32])
    dk, dv = _DKV(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=(128 * ((k.shape[0] + 31) // 32 + q.shape[0]), q.shape[1], 1),
        threadgroup=(128, 1, 1), output_shapes=[k.shape, v.shape],
        output_dtypes=[k.dtype, v.dtype])
    return dq, dk, dv, mx.zeros_like(offsets), mx.zeros_like(tiles)



# Scalar fallback has the same stable saved statistics as the matrix path.
# Keep the original module untouched: Action and exact baseline comparisons
# retain their established implementation.
_SerialInputs = tuple[mx.array, mx.array, mx.array, mx.array]
_SerialVJP = Callable[[_SerialInputs, _Outputs, _Outputs], _SerialInputs]


class _SerialFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array,
                 offsets: mx.array) -> _Outputs: ...
    def vjp(self, function: _SerialVJP) -> _SerialVJP: ...


_SERIAL_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_stable_serial_forward', input_names=['q', 'k', 'v', 'offsets'],
    output_names=['out', 'stats'], header=_ROUNDING_HEADER, source=r'''
    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (row >= B * H * Q) return;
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
        denominator = fma(carry, denominator, weight);
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] = fma(carry, accum[d / 32], weight * float(v[(entity * H + head) * D + d]));
        maximum = next;
    }
    for (uint d = lane; d < D; d += 32)
        out[row * D + d] = end > start ? accum[d / 32] / denominator : 0.0f;
    if (lane == 0) {
        stats[row * 2] = maximum;
        stats[row * 2 + 1] = denominator > 0 ? 1.0f / denominator : 0;
    }
'''))

_SERIAL_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='cross_stable_serial_backward',
    input_names=['q', 'k', 'v', 'offsets', 'out', 'stats', 'cotangent'],
    output_names=['dq', 'dk', 'dv'], header=_ROUNDING_HEADER, source=r'''
    // Each SIMD group owns one query or one entity/head, including capacity tail.
    uint work_item = thread_position_in_grid.y;
    if (work_item >= B * H * Q + T * H) return;
    if (work_item < B * H * Q) {

    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (row >= B * H * Q) return;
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
        float probability = exp(simd_sum(dot) * rsqrt(float(D)) - stats[row * 2]) * stats[row * 2 + 1];
        float dz = probability * (simd_sum(dp) - delta) * rsqrt(float(D));
        for (uint d = lane; d < D; d += 32)
            accum[d / 32] = fma(dz, float(k[(entity * H + head) * D + d]), accum[d / 32]);
    }
    for (uint d = lane; d < D; d += 32) dq[row * D + d] = accum[d / 32];

    } else {

    uint lane = thread_position_in_grid.x;
    uint item = work_item - B * H * Q, entity = item / H, head = item % H;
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
            float probability = exp(simd_sum(dot) * rsqrt(float(D)) - stats[row * 2]) * stats[row * 2 + 1];
            float dz = probability * (simd_sum(dp) - simd_sum(delta)) * rsqrt(float(D));
            for (uint d = lane; d < D; d += 32) {
                ak[d / 32] = fma(dz, float(q[row * D + d]), ak[d / 32]);
                av[d / 32] = fma(probability, float(cotangent[row * D + d]), av[d / 32]);
            }
        }
    }
    for (uint d = lane; d < D; d += 32) {
        dk[item * D + d] = ak[d / 32]; dv[item * D + d] = av[d / 32];
    }

    }
'''))


def _serial_forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> _Outputs:
    batch, heads, queries, width = q.shape
    out, stats = _SERIAL_FORWARD(inputs=[q, k, v, offsets],
        template=[('B', batch), ('H', heads), ('Q', queries), ('D', width), ('T', k.shape[0])],
        grid=(32, batch * heads * queries, 1), threadgroup=(32, 4, 1),
        output_shapes=[q.shape, (*q.shape[:-1], 2)], output_dtypes=[mx.float32, mx.float32])
    return out, stats


_serial = cast(_SerialFunction, mx.custom_function(_serial_forward))


@_serial.vjp
def _serial_vjp(primals: _SerialInputs, cotangents: _Outputs,
                outputs: _Outputs) -> _SerialInputs:
    q, k, v, offsets = primals
    batch, heads, queries, width = q.shape
    inputs = [*primals, *outputs, cotangents[0]]
    parameters: list[tuple[str, int | bool | mx.Dtype]] = [
        ('B', batch), ('H', heads), ('Q', queries), ('D', width), ('T', k.shape[0])]
    dq, dk, dv = _SERIAL_BACKWARD(inputs=inputs, template=parameters,
        grid=(32, batch * heads * queries + k.shape[0] * heads, 1), threadgroup=(32, 4, 1),
        output_shapes=[q.shape, k.shape, v.shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype), mx.zeros_like(offsets)

def _validate(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> None:
    if (q.ndim != 4 or k.ndim != 3 or k.shape != v.shape
            or q.shape[1] != k.shape[1] or q.shape[-1] != k.shape[-1]
            or min(q.shape[1:]) < 1 or offsets.shape != (q.shape[0] + 1,)
            or offsets.dtype != mx.int32):
        raise ValueError('cross attention requires [B,H,Q,D], [T,H,D] and int32 [B+1] offsets')
    if q.dtype not in (mx.float32, mx.bfloat16, mx.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('cross attention requires matching floating Q/K/V dtypes')


def serial_cross_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
    """Exact original segmented implementation, retained for controlled comparisons."""
    _validate(q, k, v, offsets)
    if q.shape[0] == 0 or k.shape[0] == 0:
        return q * 0 + mx.sum(k) * 0 + mx.sum(v) * 0
    return segmented_attention(q, k, v, offsets)


def cross_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
    """Read packed segments without device readback or quadratic scene metadata.

    D=8..64 in multiples of eight and average capacity >=32 use matrix tiles.
    Other widths and short shapes use the stable scalar implementation. This
    bounded shape-only dispatch stays fixed across compilation/recomputation;
    capacity is a conservative bound and need not equal the active entity count.
    Offsets values are validated by Host preparation, including capacity tails.
    """
    _validate(q, k, v, offsets)
    if q.shape[0] == 0 or k.shape[0] == 0:
        return q * 0 + mx.sum(k) * 0 + mx.sum(v) * 0
    if (k.shape[0] < 32 * q.shape[0]
            or not 8 <= q.shape[-1] <= 64 or q.shape[-1] % 8):
        out, _ = _serial(q, k, v, mx.stop_gradient(offsets))
        return out.astype(q.dtype)
    lengths = mx.concatenate([offsets[1:] - offsets[:-1], k.shape[0] - offsets[-1:]])
    tiles = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum((lengths + 31) // 32)])
    out, _ = _attention(q, k, v, mx.stop_gradient(offsets), mx.stop_gradient(tiles))
    return out.astype(q.dtype)
