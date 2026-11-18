"""Packed causal attention with first-order Q/K/V reverse-mode derivatives.

Independent segments use local causal indices; unused capacity returns zero
outputs and gradients. FP32 online softmax and accumulation avoid quadratic
storage. The D32/D64 forward reuses installed MLX Steel; other small widths use
32x32 SIMD tiles. Arbitrary other widths use per-token SIMD reductions.
Backward recomputes probabilities in fixed unrolled tiles,
keeping dS/P in registers and staging BF16 inputs without quantizing FP32 dO.

The numerical reference is in tests/kernels/test_mlx_causal_attention.py.
Only first-order VJP is supported.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx

from kernels.mlx_causal_generic import causal_generic_attention
from kernels.mlx_causal_steel import forward as _steel_forward


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_Inputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Inputs, _Outputs, _Outputs], _Inputs]


class _Function(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 tiles: mx.array) -> _Outputs: ...
    def vjp(self, function: _VJP) -> _VJP: ...


_HEADER = Path(__file__).with_name('mlx_scene_attention_mma.h').read_text()
_LOCATE = r'''
    uint lid = thread_position_in_threadgroup.x;
    uint lane = lid % 32, sg = lid / 32;
    uint tile = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    if (tile >= uint(tiles[B + 1])) return;
    uint lower = 0, upper = B + 1;
    while (lower < upper) {
        uint middle = (lower + upper) / 2;
        if (tile >= uint(tiles[middle + 1])) lower = middle + 1;
        else upper = middle;
    }
    uint seg = lower;
    uint start = uint(offsets[seg]);
    uint end = seg < B ? uint(offsets[seg + 1]) : T;
    uint length = end - start;
    uint primary_tile = (tile - uint(tiles[seg])) * 32;
    uint primary = primary_tile + sg * 8;
    uint2 coord = fragment_coord(lane);
'''

_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='packed_causal_attention_forward',
    input_names=['q', 'k', 'v', 'offsets', 'tiles'],
    output_names=['out', 'lse'], header=_HEADER, source=_LOCATE + r'''
    if (seg == B) {
        for (uint i = lane; i < 8 * D; i += 32)
            if (primary + i / D < length)
                out[((start + primary + i / D) * H + head) * D + i % D] = 0;
        if (lane < 8 && primary + lane < length)
            lse[(start + primary + lane) * H + head] = -INFINITY;
        return;
    }
    // Four SIMD groups share K/V. Fixed Q and running O stay in registers.
    threadgroup float bk[32 * D], bv[32 * D], probabilities[4 * 8 * 32];
    threadgroup float* probability = probabilities + sg * 8 * 32;
    simdgroup_float8x8 aq[D / 8], accum[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
        aq[d] = load_fragment<H, D>(q, start + primary, head, d * 8, end, coord);
        accum[d] = zero_fragment();
    }
    float maximum = -INFINITY, denominator = 0;
    // Shared barriers require a uniform bound for the complete 32-query tile.
    // Diagonal tiles still need the per-element kr <= qr mask below.
    uint key_end = min(length, primary_tile + 32);
    for (uint key = 0; key < key_end; key += 32) {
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
                if (qr < length && kr < length && kr <= qr)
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
    if (row < length) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u)
                out[((start + row) * H + head) * D + d * 8 + coord.x + u]
                    = denominator > 0 ? accum[d].thread_elements()[u] / denominator : 0;
        if (coord.x == 0)
            lse[(start + row) * H + head]
                = denominator > 0 ? maximum + log(denominator) : -INFINITY;
    }
'''))

_BACKWARD_SOURCE = _LOCATE + r'''

    if (seg == B) {
        for (uint i = lane; i < 8 * D; i += 32) if (primary + i / D < length) {
            uint p = ((start + primary + i / D) * H + head) * D + i % D;
            grad1[p] = 0;
            if (KV) grad2[p] = 0;
        }
        return;
    }
    using BStorage = metal::conditional_t<BF16, bfloat16_t, float>;
    threadgroup BStorage b[32 * D];
    using EStorage = metal::conditional_t<BF16 && (!KV || DO_BF16), bfloat16_t, float>;
    threadgroup EStorage e[32 * D];
    simdgroup_float8x8 resident_ds[4];
    simdgroup_float8x8 resident_p[4];
    simdgroup_float8x8 a[D / 8], c[D / 8], acc1[D / 8], acc2[D / 8];
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < D / 8; ++d) {
        if (KV) {
            a[d] = load_fragment<H, D>(k, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(v, start + primary, head, d * 8, end, coord);
        } else {
            a[d] = load_fragment<H, D>(q, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(dout, start + primary, head, d * 8, end, coord);
        }
        acc1[d] = zero_fragment();
        acc2[d] = zero_fragment();
    }
    // dQ reads past keys only. dK/dV read current and future queries only.
    // Both bounds are threadgroup-uniform, including the four SIMD groups.
    uint secondary_begin = KV ? primary_tile : 0;
    uint secondary_end = KV ? length : min(length, primary_tile + 32);
    for (uint secondary = secondary_begin; secondary < secondary_end; secondary += 32) {
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = secondary + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            b[i] = r < length ? (KV ? q[p] : k[p]) : BStorage(0);
            e[i] = r < length ? EStorage(KV ? float(dout[p]) : float(v[p])) : EStorage(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; ++j) {
            resident_ds[j] = zero_fragment(); resident_p[j] = zero_fragment();
            _Pragma("clang loop unroll(full)")
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right1, right2;
                _Pragma("clang loop unroll(full)")
                for (uint u = 0; u < 2; ++u)
                    right1.thread_elements()[u] = float(b[(j * 8 + coord.x + u) * D + d * 8 + coord.y]);
                _Pragma("clang loop unroll(full)")
                for (uint u = 0; u < 2; ++u)
                    right2.thread_elements()[u] = float(e[(j * 8 + coord.x + u) * D + d * 8 + coord.y]);
                simdgroup_multiply_accumulate(resident_ds[j], a[d], right1, resident_ds[j]);
                simdgroup_multiply_accumulate(resident_p[j], c[d], right2, resident_p[j]);
            }
            _Pragma("clang loop unroll(full)")
            for (uint u = 0; u < 2; ++u) {
                uint qr = KV ? secondary + j * 8 + coord.x + u : primary + coord.y;
                uint kr = KV ? primary + coord.y : secondary + j * 8 + coord.x + u;
                float p = 0, dz = 0;
                if (qr < length && kr < length && kr <= qr) {
                    uint qi = (start + qr) * H + head;
                    float z = resident_ds[j].thread_elements()[u] * rsqrt(float(D));
                    p = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
                    dz = p * (resident_p[j].thread_elements()[u] - delta[qi]);
                }
                resident_ds[j].thread_elements()[u] = dz;
                resident_p[j].thread_elements()[u] = p;
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < D / 8; ++d) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 right;
                _Pragma("clang loop unroll(full)")
                for (uint u = 0; u < 2; ++u)
                    right.thread_elements()[u] = float(b[(j * 8 + coord.y) * D + d * 8 + coord.x + u]);
                simdgroup_multiply_accumulate(acc1[d], resident_ds[j], right, acc1[d]);
                if (KV) {
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0; u < 2; ++u)
                        right.thread_elements()[u] = float(e[(j * 8 + coord.y) * D + d * 8 + coord.x + u]);
                    simdgroup_multiply_accumulate(acc2[d], resident_p[j], right, acc2[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = primary + coord.y;
    if (row < length) {
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < D / 8; ++d)
            _Pragma("clang loop unroll(full)")
            for (uint u = 0; u < 2; ++u) {
                uint p = ((start + row) * H + head) * D + d * 8 + coord.x + u;
                grad1[p] = acc1[d].thread_elements()[u] * rsqrt(float(D));
                if (KV) grad2[p] = acc2[d].thread_elements()[u];
            }
    }

'''

_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='packed_causal_attention_backward',
    input_names=['q', 'k', 'v', 'offsets', 'tiles', 'lse', 'dout', 'delta'],
    output_names=['grad1', 'grad2'], header=_HEADER, source=_BACKWARD_SOURCE))


def _parameters(q: mx.array, offsets: mx.array, *,
                dout_dtype: mx.Dtype = mx.float32) -> list[tuple[str, int | bool]]:
    capacity, heads, width = q.shape
    return [('T', capacity), ('H', heads), ('D', width), ('B', offsets.size - 1),
            ('BF16', q.dtype == mx.bfloat16), ('DO_BF16', dout_dtype == mx.bfloat16)]


def _grid(q: mx.array, offsets: mx.array) -> tuple[int, int, int]:
    # sum ceil(length/32), including tail, is bounded by ceil(T/32) + B.
    return (128 * ((q.shape[0] + 31) // 32 + offsets.size - 1), q.shape[1], 1)


def _forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
             tiles: mx.array) -> _Outputs:
    if q.shape[0] == 0:
        return q.astype(mx.float32), mx.zeros(q.shape[:-1], dtype=mx.float32)
    if q.shape[2] in (32, 64):
        return _steel_forward(q, k, v, offsets, tiles)
    out, lse = _FORWARD(
        inputs=[q, k, v, offsets, tiles],
        template=_parameters(q, offsets), grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_attention = cast(_Function, mx.custom_function(_forward))


@_attention.vjp
def _vjp(primals: _Inputs, cotangents: _Outputs, outputs: _Outputs) -> _Inputs:
    q, k, v, offsets, tiles = primals
    out, lse = outputs
    if q.shape[0] == 0:
        return (mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v),
                mx.zeros_like(offsets), mx.zeros_like(tiles))
    dout = cotangents[0]
    delta = mx.sum(out * dout.astype(mx.float32), axis=-1)
    inputs = [*primals, lse, dout, delta]
    parameters = _parameters(q, offsets, dout_dtype=dout.dtype)
    dq, _ = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,)],
        output_dtypes=[mx.float32, mx.float32])
    dk, dv = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', True)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape],
        output_dtypes=[mx.float32, mx.float32])
    return (dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype),
            mx.zeros_like(offsets), mx.zeros_like(tiles))


def causal_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
    """Attend causal packed segments with no bias and no quadratic allocations.

    Host owns offset values: offsets[0] == 0, nondecreasing, offsets[-1] <= T,
    all representable as int32. Repeated offsets describe empty segments; the
    capacity tail beginning at offsets[-1] is ignored and returned as zero.
    Shape/dtype checks avoid synchronization; value checks belong to preparation.
    Every positive head width is supported. D32/D64 use Steel, other multiples
    of eight through D64 use SIMD tiles, and remaining widths use per-token
    SIMD reductions. First-order Q/K/V reverse-mode differentiation is supported.
    """
    floats = (mx.float16, mx.bfloat16, mx.float32)
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] == 0 or q.shape[2] == 0):
        raise ValueError('causal attention requires matching [T,H,D] QKV with positive H/D')
    if q.dtype not in floats or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('causal attention requires matching float32/bfloat16/float16 QKV')
    if offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != mx.int32:
        raise ValueError('causal attention requires a nonempty int32 offsets vector')
    # Preserve arbitrary configured head widths; matrix fragments need multiples
    # of eight and the optimized shared-memory layout is bounded to D64.
    if q.shape[2] > 64 or q.shape[2] % 8:
        return causal_generic_attention(q, k, v, offsets)
    offsets = mx.stop_gradient(offsets)
    lengths = mx.concatenate([offsets[1:] - offsets[:-1], q.shape[0] - offsets[-1:]])
    tiles = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum((lengths + 31) // 32)])
    out, _ = _attention(q, k, v, offsets, mx.stop_gradient(tiles))
    return out.astype(q.dtype)
