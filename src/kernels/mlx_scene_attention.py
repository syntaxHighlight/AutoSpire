"""Packed noncausal attention using cooperative SIMD-group matrix tiles.

Forward: 32 queries by 32 keys, online softmax, FP32 matrix accumulation.
Backward: separate query and key/value tiles recompute P and dS. Only the given
compact forward bias is quadratic in *individual segment* size; production
relation gradients are computed only at explicit edges, without a dense dBias;
there is no global T² allocation and no saved probability matrix. Four SIMD groups share each K/V tile while Q and output accumulators stay
in register fragments.

Inputs are contiguous [T,H,D], 8 <= D <= 64 and divisible by eight, with Host-validated int32
segment offsets. Bias is [sum(length**2),H], row-major within each segment,
with int32 bias_offsets giving cumulative length**2. Empty segments and unused
capacity tail are supported; tail output and Q/K/V gradients are zero. FP32,
BF16 and FP16 inputs are supported, with bias dtype independent of QKV dtype.
Only first-order reverse-mode autodiff is implemented.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_Inputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]
_Outputs = tuple[mx.array, mx.array]
_VJP = Callable[[_Inputs, _Outputs, _Outputs], _Inputs]


class _Function(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 bias: mx.array, bias_offsets: mx.array, tiles: mx.array) -> _Outputs: ...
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
'''

_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_forward',
    input_names=['q', 'k', 'v', 'offsets', 'bias', 'bias_offsets', 'tiles'],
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
                if (qr < length && kr < length)
                    s = scores[j].thread_elements()[u] * rsqrt(float(D))
                        + float(bias[(uint(bias_offsets[seg]) + qr * length + kr) * H + head]);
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
    if (!KV && !SPARSE) {
        for (uint pair = uint(bias_offsets[B]) + thread_position_in_grid.x;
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
                    uint bi = (uint(bias_offsets[seg]) + qr * length + kr) * H + head;
                    uint qi = (start + qr) * H + head;
                    float z = score.thread_elements()[u] * rsqrt(float(D)) + float(bias[bi]);
                    p = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
                    dz = p * (dp.thread_elements()[u] - delta[qi]);
                    if (!KV && !SPARSE) dbias[bi] = dz;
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
                grad1[p] = Grad(acc1[d].thread_elements()[u] * rsqrt(float(D)));
                if (KV) grad2[p] = Grad(acc2[d].thread_elements()[u]);
            }
    }
'''

_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_backward',
    input_names=['q', 'k', 'v', 'offsets', 'bias', 'bias_offsets', 'tiles',
                 'lse', 'dout', 'delta'],
    output_names=['grad1', 'grad2', 'dbias'], header=_HEADER, source=_BACKWARD_SOURCE))


def _parameters(q: mx.array, offsets: mx.array) -> list[tuple[str, int | bool | mx.Dtype]]:
    capacity, heads, width = q.shape
    return [('T', capacity), ('H', heads), ('D', width), ('B', offsets.size - 1), ('Grad', q.dtype)]


def _grid(q: mx.array, offsets: mx.array) -> tuple[int, int, int]:
    # sum ceil(length/32), including tail, is bounded by ceil(T/32) + B.
    return (128 * ((q.shape[0] + 31) // 32 + offsets.size - 1), q.shape[1], 1)


def _forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
             bias: mx.array, bias_offsets: mx.array, tiles: mx.array) -> _Outputs:
    if q.shape[0] == 0:
        return q.astype(mx.float32), mx.zeros(q.shape[:-1], dtype=mx.float32)
    out, lse = _FORWARD(
        inputs=[q, k, v, offsets, bias, bias_offsets, tiles],
        template=_parameters(q, offsets), grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_attention = cast(_Function, mx.custom_function(_forward))


@_attention.vjp
def _vjp(primals: _Inputs, cotangents: _Outputs, outputs: _Outputs) -> _Inputs:
    q, k, v, offsets, bias, bias_offsets, tiles = primals
    out, lse = outputs
    if q.shape[0] == 0:
        return (mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v),
                mx.zeros_like(offsets), mx.zeros_like(bias),
                mx.zeros_like(bias_offsets), mx.zeros_like(tiles))
    dout = cotangents[0].astype(mx.float32)
    delta = mx.sum(out * dout, axis=-1)
    inputs = [*primals, lse, dout, delta]
    parameters = [*_parameters(q, offsets), ('P', bias.shape[0])]
    dq, _, db = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', False), ('SPARSE', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,), bias.shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32])
    dk, dv, _ = _BACKWARD(
        inputs=inputs, template=[*parameters, ('KV', True), ('SPARSE', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape, (1,)],
        output_dtypes=[k.dtype, v.dtype, mx.float32])
    return (dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype),
            mx.zeros_like(offsets), db.astype(bias.dtype),
            mx.zeros_like(bias_offsets), mx.zeros_like(tiles))


# Edge values remain FP32 before the once-per-layer compute cast. Each edge
# receives its pair's cotangent (including duplicate kinds/directions); the
# established embedding gather VJP performs the final learned-weight reduction.
SceneEdges = tuple[mx.array, mx.array, mx.array, mx.array]
_SparseInputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array,
                      mx.array, mx.array, mx.array, mx.array, mx.array]


class _SparseFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 bias: mx.array, bias_offsets: mx.array, tiles: mx.array,
                 edge_values: mx.array, edge_positions: mx.array, edge_scenes: mx.array,
                 edge_valid: mx.array) -> _Outputs: ...
    def vjp(self, function: Callable[[_SparseInputs, _Outputs, _Outputs], _SparseInputs]
            ) -> Callable[[_SparseInputs, _Outputs, _Outputs], _SparseInputs]: ...


_EDGE_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_relation_edge_backward',
    input_names=['q', 'k', 'v', 'offsets', 'bias', 'bias_offsets', 'lse', 'dout',
                 'delta', 'edge_positions', 'edge_scenes', 'edge_valid'],
    output_names=['dedge'], source=r'''
    uint edge = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    uint head = thread_position_in_grid.y;
    if (edge >= E) return;
    if (!edge_valid[edge]) {
        if (lane == 0) dedge[edge * H + head] = Edge(0);
        return;
    }
    uint seg = uint(edge_scenes[edge]);
    uint length = uint(offsets[seg + 1] - offsets[seg]);
    uint pair = uint(edge_positions[edge]);
    uint local = pair - uint(bias_offsets[seg]);
    uint qi = (uint(offsets[seg]) + local / length) * H + head;
    uint ki = (uint(offsets[seg]) + local % length) * H + head;
    float score = 0, dp = 0;
    for (uint d = lane; d < D; d += 32) {
        score += float(q[qi * D + d]) * float(k[ki * D + d]);
        dp += float(dout[qi * D + d]) * float(v[ki * D + d]);
    }
    score = simd_sum(score);
    dp = simd_sum(dp);
    if (lane == 0) {
        float z = score * rsqrt(float(D)) + float(bias[pair * H + head]);
        float probability = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
        // Preserve the former dense dBias's compute-dtype rounding before its
        // FP32 cast back through the shared forward bias and edge scatter.
        dedge[edge * H + head] = Edge(float(Bias(probability * (dp - delta[qi]))));
    }
'''))


def _sparse_forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                    bias: mx.array, bias_offsets: mx.array, tiles: mx.array,
                    edge_values: mx.array, edge_positions: mx.array, edge_scenes: mx.array,
                    edge_valid: mx.array) -> _Outputs:
    return _forward(q, k, v, offsets, bias, bias_offsets, tiles)


_sparse_attention = cast(_SparseFunction, mx.custom_function(_sparse_forward))


@_sparse_attention.vjp
def _sparse_vjp(primals: _SparseInputs, cotangents: _Outputs,
                outputs: _Outputs) -> _SparseInputs:
    q, k, v, offsets, bias, bias_offsets, tiles, edges, positions, scenes, valid = primals
    if q.shape[0] == 0:
        return (mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v),
                mx.zeros_like(offsets), mx.zeros_like(bias), mx.zeros_like(bias_offsets),
                mx.zeros_like(tiles), mx.zeros_like(edges), mx.zeros_like(positions),
                mx.zeros_like(scenes), mx.zeros_like(valid))
    out, lse = outputs
    dout = cotangents[0].astype(mx.float32)
    delta = mx.sum(out * dout, axis=-1)
    inputs = [q, k, v, offsets, bias, bias_offsets, tiles, lse, dout, delta]
    parameters = [*_parameters(q, offsets), ('P', bias.shape[0]), ('SPARSE', True)]
    dq, _, _ = _BACKWARD(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,), (1,)], output_dtypes=[q.dtype, mx.float32, mx.float32])
    dk, dv, _ = _BACKWARD(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape, (1,)], output_dtypes=[k.dtype, v.dtype, mx.float32])
    if edges.shape[0]:
        de, = _EDGE_BACKWARD(
            inputs=[q, k, v, offsets, bias, bias_offsets, lse, dout, delta, positions, scenes, valid],
            template=[('E', edges.shape[0]), ('H', q.shape[1]), ('D', q.shape[2]),
                      ('Bias', bias.dtype), ('Edge', edges.dtype)],
            grid=(edges.shape[0] * 32, q.shape[1], 1), threadgroup=(128, 1, 1),
            output_shapes=[edges.shape], output_dtypes=[edges.dtype])
    else:
        de = mx.zeros_like(edges)
    # bias is stopped at the call boundary: this zero cotangent is never
    # evaluated/allocated. The only live relation cotangent is the small de.
    return (dq, dk, dv, mx.zeros_like(offsets), mx.zeros_like(bias),
            mx.zeros_like(bias_offsets), mx.zeros_like(tiles), de,
            mx.zeros_like(positions), mx.zeros_like(scenes), mx.zeros_like(valid))


def compact_relation_bias(values: mx.array, positions: mx.array, valid: mx.array, *,
                          pair_capacity: int, dtype: mx.Dtype,
                          routes: tuple[mx.array, mx.array, mx.array] | None = None) -> mx.array:
    """Sum duplicate edges in a small FP32 table, then store each pair once.

    Inactive routes are sanitized before sorting, including out-of-range sentinels.
    A group's final row is its representative even when that row is inactive:
    masking representatives by edge validity would lose valid pair-zero sums.
    FP32 output retains the original scatter path without sorting overhead.
    """
    active_positions = mx.where(valid, positions, 0)
    values = mx.where(valid[:, None], values.astype(mx.float32), 0)
    if dtype == mx.float32 or not values.shape[0]:
        return mx.zeros((pair_capacity, values.shape[1]), dtype=dtype).at[active_positions].add(
            values.astype(dtype))
    if routes is None or routes[0].shape[0] == 0:
        # Standalone callers may supply raw edges; production Scene preparation
        # supplies fixed routes shared by every layer and recomputation.
        order = mx.argsort(active_positions)
        sorted_positions = active_positions[order]
        starts = mx.concatenate([mx.ones((1,), dtype=mx.bool_),
                                 sorted_positions[1:] != sorted_positions[:-1]])
        groups = mx.cumsum(starts.astype(mx.int32)) - 1
        ends = mx.concatenate([sorted_positions[:-1] != sorted_positions[1:],
                               mx.ones((1,), dtype=mx.bool_)])
    else:
        order, groups, ends = routes
        sorted_positions = active_positions[order]
    sums = mx.zeros(values.shape, dtype=mx.float32).at[groups].add(values[order])
    contributions = mx.where(ends[:, None], sums[groups], 0).astype(dtype)
    # Only one nonzero contribution per pair reaches this narrow scatter, so
    # duplicate edges cannot introduce BF16/FP16 accumulation rounding here.
    return mx.zeros((pair_capacity, values.shape[1]), dtype=dtype).at[sorted_positions].add(
        contributions)


def tiled_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                    bias: mx.array, bias_offsets: mx.array, *,
                    edges: SceneEdges | None = None) -> mx.array:
    """Attend inside segments; metadata values are validated by Host preparation.

    offsets starts at zero, is nondecreasing, and ends <= T. bias_offsets starts
    at zero with differences exactly equal to squared segment lengths, and ends
    at or before bias.shape[0]. Values must fit int32. Checking these values here would
    force GPU-to-Host synchronization, so callers own these value invariants.

    Optional edges are (values[E,H], compact_pair_positions[E], scenes[E], valid[E]).
    values must be the differentiable contributions used to build bias by scatter-
    addition at those pair positions, before bias's compute-dtype cast. They must
    cover every trainable bias contribution, including duplicate/directional edges.
    The helper consumes the supplied forward bias; it does not reconstruct or
    verify this same-source invariant. With edges, bias itself is stopped and
    all relation cotangents flow through values. Other bias parameters therefore
    require their own explicit edges rather than an additional dense-bias path.
    """
    floats = (mx.float16, mx.bfloat16, mx.float32)
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] == 0 or not 8 <= q.shape[2] <= 64 or q.shape[2] % 8):
        raise ValueError('tiled attention requires matching [T,H,D] QKV, D in {8,16,...,64}')
    if q.dtype not in floats or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('tiled attention requires matching float32/bfloat16/float16 QKV')
    if (offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != mx.int32
            or bias_offsets.shape != offsets.shape or bias_offsets.dtype != mx.int32):
        raise ValueError('tiled attention requires matching nonempty int32 metadata vectors')
    if bias.ndim != 2 or bias.shape[1] != q.shape[1] or bias.dtype not in floats:
        raise ValueError('tiled attention bias must be floating [sum(length**2),H]')
    offsets = mx.stop_gradient(offsets)
    bias_offsets = mx.stop_gradient(bias_offsets)
    lengths = mx.concatenate([offsets[1:] - offsets[:-1], q.shape[0] - offsets[-1:]])
    tiles = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum((lengths + 31) // 32)])
    if edges is None:
        out, _ = _attention(q, k, v, offsets, bias, bias_offsets, mx.stop_gradient(tiles))
    else:
        values, positions, scenes, valid = edges
        if (values.ndim != 2 or values.shape[1] != q.shape[1]
                or values.dtype not in floats or positions.shape != values.shape[:1]
                or scenes.shape != positions.shape or valid.shape != positions.shape
                or positions.dtype != mx.int32 or scenes.dtype != mx.int32
                or valid.dtype != mx.bool_):
            raise ValueError('Scene edges require [E,H] values and int32/bool [E] routing')
        out, _ = _sparse_attention(q, k, v, offsets, mx.stop_gradient(bias), bias_offsets,
            mx.stop_gradient(tiles), values, mx.stop_gradient(positions),
            mx.stop_gradient(scenes), mx.stop_gradient(valid))
    return out.astype(q.dtype)


def _native_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                      bias: mx.array, bias_offsets: mx.array, *,
                      max_segment_length: int) -> mx.array:
    """Use native SDPA for head widths outside the tiled Metal specialization.

    Projections and residuals stay packed. Only the attention operation restores
    per-scene padding; this supports every previously valid Scene head width
    without constraining model capacity to the tiled kernel's implementation.
    """
    if q.shape[0] == 0 or max_segment_length == 0 or bias.shape[0] == 0:
        return q * 0
    lengths = offsets[1:] - offsets[:-1]
    local = mx.arange(max_segment_length)
    valid = local[None, :] < lengths[:, None]
    positions = mx.minimum(offsets[:-1, None] + local[None, :], q.shape[0] - 1)
    queries = q[positions].transpose(0, 2, 1, 3)
    keys = k[positions].transpose(0, 2, 1, 3)
    values = v[positions].transpose(0, 2, 1, 3)
    pairs = (bias_offsets[:-1, None, None] + local[None, :, None] * lengths[:, None, None]
             + local[None, None, :])
    pairs = mx.minimum(pairs, bias.shape[0] - 1)
    scores = bias[pairs].transpose(0, 3, 1, 2).astype(q.dtype)
    # The zero sentinel is available only for entirely empty segments. It avoids
    # all-masked SDPA rows without changing any nonempty scene denominator.
    keys = mx.concatenate([keys, mx.zeros_like(keys[:, :, :1])], axis=2)
    values = mx.concatenate([values, mx.zeros_like(values[:, :, :1])], axis=2)
    key_valid = mx.concatenate([valid, ~mx.any(valid, axis=1, keepdims=True)], axis=1)
    scores = mx.pad(scores, [(0, 0), (0, 0), (0, 0), (0, 1)])
    mask = mx.where(key_valid[:, None, None, :], scores, -mx.inf)
    result = mx.fast.scaled_dot_product_attention(queries, keys, values,
        scale=q.shape[-1] ** -.5, mask=mask)
    result = mx.where(valid[:, :, None, None], result.transpose(0, 2, 1, 3), 0)
    return mx.zeros_like(q).at[positions.reshape(-1)].add(result.reshape(-1, *q.shape[1:]))


def scene_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                    bias: mx.array, bias_offsets: mx.array, *,
                    max_segment_length: int, edges: SceneEdges | None = None) -> mx.array:
    """Attend packed independent Scenes with compact typed relation bias.

    Host preparation owns the offset values and the static maximum segment
    bound. Supported tiled widths use cooperative SIMD matrix accumulation;
    other valid model widths use native SDPA with the same packed interface.
    Only first-order reverse-mode differentiation is supported by the tiled path.
    """
    floats = (mx.float16, mx.bfloat16, mx.float32)
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] < 1 or q.shape[2] < 1):
        raise ValueError('Scene attention requires matching nonempty-head [T,H,D] QKV')
    if q.dtype not in floats or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('Scene attention requires matching float32/bfloat16/float16 QKV')
    if (offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != mx.int32
            or bias_offsets.shape != offsets.shape or bias_offsets.dtype != mx.int32):
        raise ValueError('Scene attention requires matching nonempty int32 offset vectors')
    if bias.ndim != 2 or bias.shape[1] != q.shape[1] or bias.dtype not in floats:
        raise ValueError('Scene attention bias must be floating [compact_pair_capacity,H]')
    if type(max_segment_length) is not int or max_segment_length < 0:
        raise ValueError('Scene attention maximum segment length must be nonnegative')
    if 8 <= q.shape[2] <= 64 and q.shape[2] % 8 == 0:
        return tiled_attention(q, k, v, offsets, bias, bias_offsets, edges=edges)
    return _native_attention(q, k, v, mx.stop_gradient(offsets), bias,
                             mx.stop_gradient(bias_offsets),
                             max_segment_length=max_segment_length)
