"""Experimental sparse relation bias with full dense segmented attention.

Frozen production 32x32 SIMD matrix implementation; only bias addressing differs.
A small dense tile directory points into active 32x32 pair slots. Slots address
unique directed-pair bias [Eunique,H], never a dense length-squared bias table.
Empty tiles skip all pair-slot and bias loads. First-order reverse-mode only.
Host metadata is prepared by sparse_layout.build_sparse_layout.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_Inputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array,
                mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Inputs, _Outputs, _Outputs], _Inputs]


class _Function(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 bias: mx.array, tile_offsets: mx.array, tiles: mx.array,
                 tile_directory: mx.array, pair_slots: mx.array) -> _Outputs: ...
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
    uint primary = (tile - uint(tiles[seg])) * 32 + sg * 8;
    uint2 coord = fragment_coord(lane);
    uint tile_side = (length + 31) / 32;
'''

_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='sparse_scene_tiled_attention_forward',
    input_names=['q', 'k', 'v', 'offsets', 'bias', 'tile_offsets', 'tiles', 'tile_directory', 'pair_slots'],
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
    for (uint key = 0; key < length; key += 32) {
        int active = tile_directory[uint(tile_offsets[seg])
                                   + (primary / 32) * tile_side + key / 32];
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
                if (qr < length && kr < length) {
                    int pair = active >= 0
                        ? pair_slots[uint(active) * 1024 + (qr % 32) * 32 + kr % 32] : -1;
                    s = scores[j].thread_elements()[u] * rsqrt(float(D));
                    if (pair >= 0) s += float(bias[uint(pair) * H + head]);
                }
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

_BACKWARD_SOURCE = r'''
    // Compact bias buckets have an unused tail. Initialize it before tile
    // location can return, using each head's complete launched thread range.
    if (!KV) {
        for (uint pair = uint(tile_offsets[B + 1]) + thread_position_in_grid.x;
             pair < P; pair += 128 * ((T + 31) / 32 + B))
            dbias[pair * H + threadgroup_position_in_grid.y] = 0;
    }
''' + _LOCATE + r'''
    if (seg == B) {
        for (uint i = lane; i < 8 * D; i += 32) if (primary + i / D < length) {
            uint p = ((start + primary + i / D) * H + head) * D + i % D;
            grad1[p] = 0;
            if (KV) grad2[p] = 0;
        }
        return;
    }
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
            a[d] = load_fragment<H, D>(q, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(dout, start + primary, head, d * 8, end, coord);
        }
        acc1[d] = zero_fragment();
        acc2[d] = zero_fragment();
    }
    for (uint secondary = 0; secondary < length; secondary += 32) {
        uint directory_row = KV ? secondary / 32 : primary / 32;
        uint directory_col = KV ? primary / 32 : secondary / 32;
        int active = tile_directory[uint(tile_offsets[seg])
                                   + directory_row * tile_side + directory_col];
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = secondary + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            b[i] = r < length ? (KV ? float(q[p]) : float(k[p])) : 0;
            e[i] = r < length ? (KV ? float(dout[p]) : float(v[p])) : 0;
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
                if (qr < length && kr < length) {
                    int pair = active >= 0
                        ? pair_slots[uint(active) * 1024 + (qr % 32) * 32 + kr % 32] : -1;
                    uint qi = (start + qr) * H + head;
                    float z = score.thread_elements()[u] * rsqrt(float(D));
                    if (pair >= 0) z += float(bias[uint(pair) * H + head]);
                    p = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
                    dz = p * (dp.thread_elements()[u] - delta[qi]);
                    if (!KV && pair >= 0) dbias[uint(pair) * H + head] = dz;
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
    if (row < length) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u) {
                uint p = ((start + row) * H + head) * D + d * 8 + coord.x + u;
                grad1[p] = acc1[d].thread_elements()[u] * rsqrt(float(D));
                if (KV) grad2[p] = acc2[d].thread_elements()[u];
            }
    }
'''

_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='sparse_scene_tiled_attention_backward',
    input_names=['q', 'k', 'v', 'offsets', 'bias', 'tile_offsets', 'tiles', 'tile_directory', 'pair_slots',
                 'lse', 'dout', 'delta'],
    output_names=['grad1', 'grad2', 'dbias'], header=_HEADER, source=_BACKWARD_SOURCE))


def _parameters(q: mx.array, offsets: mx.array) -> list[tuple[str, int | bool]]:
    capacity, heads, width = q.shape
    return [('T', capacity), ('H', heads), ('D', width), ('B', offsets.size - 1)]


def _grid(q: mx.array, offsets: mx.array) -> tuple[int, int, int]:
    # sum ceil(length/32), including tail, is bounded by ceil(T/32) + B.
    return (128 * ((q.shape[0] + 31) // 32 + offsets.size - 1), q.shape[1], 1)


def _forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
             bias: mx.array, tile_offsets: mx.array, tiles: mx.array,
                 tile_directory: mx.array, pair_slots: mx.array) -> _Outputs:
    if q.shape[0] == 0:
        return q.astype(mx.float32), mx.zeros(q.shape[:-1], dtype=mx.float32)
    out, lse = _FORWARD(
        inputs=[q, k, v, offsets, bias, tile_offsets, tiles, tile_directory, pair_slots],
        template=_parameters(q, offsets), grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_attention = cast(_Function, mx.custom_function(_forward))


@_attention.vjp
def _vjp(primals: _Inputs, cotangents: _Outputs, outputs: _Outputs) -> _Inputs:
    q, k, v, offsets, bias, tile_offsets, tiles, tile_directory, pair_slots = primals
    out, lse = outputs
    if q.shape[0] == 0:
        return (mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v),
                mx.zeros_like(offsets), mx.zeros_like(bias),
                mx.zeros_like(tile_offsets), mx.zeros_like(tiles),
                mx.zeros_like(tile_directory), mx.zeros_like(pair_slots))
    dout = cotangents[0].astype(mx.float32)
    delta = mx.sum(out * dout, axis=-1)
    inputs = [*primals, lse, dout, delta]
    parameters = [*_parameters(q, offsets), ('P', bias.shape[0])]
    dq, _, db = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,), bias.shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    dk, dv, _ = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', True)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape, (1,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return (dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype),
            mx.zeros_like(offsets), db.astype(bias.dtype),
            mx.zeros_like(tile_offsets), mx.zeros_like(tiles),
                mx.zeros_like(tile_directory), mx.zeros_like(pair_slots))


def sparse_tiled_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                           bias: mx.array, tile_offsets: mx.array,
                           tile_directory: mx.array, pair_slots: mx.array) -> mx.array:
    """Attend fully inside segments, adding only stored directed-pair biases.

    Host layout owns metadata value validation. offsets ends <= T; tail output
    and QKV gradients are zero. tile_offsets has B+2 entries: directory offsets
    followed by live unique-pair count. Bias may include unused capacity; its
    unused gradients are zero. Pair slots are [active_tiles,32,32], values -1 or
    unique pair IDs. Each live pair occurs exactly once. Metadata stays dynamic
    through compile and recomputation boundaries, without GPU-to-Host reads.
    """
    floats = (mx.float16, mx.bfloat16, mx.float32)
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] == 0 or not 8 <= q.shape[2] <= 64 or q.shape[2] % 8):
        raise ValueError('sparse attention requires matching [T,H,D] QKV, D in {8,...,64}')
    if q.dtype not in floats or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('sparse attention requires matching float32/bfloat16/float16 QKV')
    if (offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != mx.int32
            or tile_offsets.shape != (offsets.size + 1,) or tile_offsets.dtype != mx.int32
            or tile_directory.ndim != 1 or tile_directory.dtype != mx.int32
            or pair_slots.ndim != 3 or pair_slots.shape[1:] != (32, 32)
            or pair_slots.dtype != mx.int32):
        raise ValueError('sparse attention requires int32 Host tile metadata')
    if (bias.ndim != 2 or bias.shape[0] < 1 or bias.shape[1] != q.shape[1]
            or bias.dtype not in floats):
        raise ValueError('sparse attention bias must be floating [unique_pair_capacity,H]')
    offsets = mx.stop_gradient(offsets)
    tile_offsets = mx.stop_gradient(tile_offsets)
    tile_directory = mx.stop_gradient(tile_directory)
    pair_slots = mx.stop_gradient(pair_slots)
    lengths = mx.concatenate([offsets[1:] - offsets[:-1], q.shape[0] - offsets[-1:]])
    tiles = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum((lengths + 31) // 32)])
    out, _ = _attention(q, k, v, offsets, bias, tile_offsets,
                        mx.stop_gradient(tiles), tile_directory, pair_slots)
    return out.astype(q.dtype)
