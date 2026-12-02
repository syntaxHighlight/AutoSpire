"""Noncausal Scene attention using cooperative SIMD-group matrix tiles.

Forward: 32 queries by 32 keys, online softmax, FP32 matrix accumulation.
Backward: separate query and key/value tiles recompute P and dS. Production
relation gradients are computed only at explicit edges, without a dense dBias.
There is no global T² allocation and no saved probability matrix. Four SIMD
groups share each K/V tile while Q and output accumulators stay in registers.

Inputs are contiguous [T,H,D], 8 <= D <= 64 and divisible by eight, with
Host-validated int32 segment offsets. The bias-free kernel takes no relation
inputs. When present, bias can be indexed by row-major segment pairs directly
or through an unsigned pair-to-row vector into a compact FP32 table. The int32
bias_offsets give cumulative length**2. Empty segments and unused packed capacity
contribute zero to outputs and QKV gradients. FP32, BF16 and FP16 inputs are
supported, with bias dtype independent of QKV dtype.
Only first-order reverse-mode autodiff is implemented.
"""

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple, Protocol, cast

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from kernels._metal_resources import SCENE_MMA_HEADER, metal_source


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


class _SceneKernels(NamedTuple):
    forward: _Kernel
    backward: _Kernel
    edge_backward: _Kernel


_FORWARD_SOURCE = metal_source('Forward.metal')
_BACKWARD_SOURCE = metal_source('Backward.metal')
_EDGE_BACKWARD_SOURCE = metal_source('EdgeBackward.metal')


def _scene_kernels(*, indexed: bool) -> _SceneKernels:
    prefix = '#define AUTOSPIRE_INDEXED_SCENE_BIAS\n' if indexed else ''
    suffix = '_indexed' if indexed else ''
    route = ['pair_rows'] if indexed else []
    tiled = ['q', 'k', 'v', 'offsets', 'bias', 'bias_offsets', 'tiles', *route]
    return _SceneKernels(
        cast(_Kernel, mx.fast.metal_kernel(
            name='scene_tiled_attention_forward' + suffix, input_names=tiled,
            output_names=['out', 'lse'], header=prefix + SCENE_MMA_HEADER,
            source=_FORWARD_SOURCE)),
        cast(_Kernel, mx.fast.metal_kernel(
            name='scene_tiled_attention_backward' + suffix,
            input_names=[*tiled, 'lse', 'dout', 'delta'],
            output_names=['grad1', 'grad2', 'dbias'], header=prefix + SCENE_MMA_HEADER,
            source=_BACKWARD_SOURCE)),
        cast(_Kernel, mx.fast.metal_kernel(
            name='scene_relation_edge_backward' + suffix,
            input_names=['q', 'k', 'v', 'offsets', 'bias', 'bias_offsets', *route, 'lse', 'dout',
                         'delta', 'edge_positions', 'edge_scenes', 'edge_valid'],
            output_names=['dedge'], header=prefix, source=_EDGE_BACKWARD_SOURCE)),
    )


_DENSE = _scene_kernels(indexed=False)
_INDEXED = _scene_kernels(indexed=True)
_NO_BIAS_HEADER = '#define AUTOSPIRE_SCENE_NO_BIAS\n' + SCENE_MMA_HEADER
_PACKED_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_forward_no_bias', input_names=['q', 'k', 'v', 'offsets', 'tiles'],
    output_names=['out', 'lse'], header=_NO_BIAS_HEADER, source=_FORWARD_SOURCE))
_PACKED_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_backward_no_bias',
    input_names=['q', 'k', 'v', 'offsets', 'tiles', 'lse', 'dout', 'delta'],
    output_names=['grad1', 'grad2'], header=_NO_BIAS_HEADER, source=_BACKWARD_SOURCE))


def _parameters(q: mx.array) -> list[tuple[str, int | bool | mx.Dtype]]:
    _, heads, width = q.shape
    return [('H', heads), ('D', width), ('Grad', q.dtype)]


_PackedInputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
_PackedVJP = Callable[[_PackedInputs, _Outputs, _Outputs], _PackedInputs]


class _PackedFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 tiles: mx.array) -> _Outputs: ...
    def vjp(self, function: _PackedVJP) -> _PackedVJP: ...


def _grid(q: mx.array, offsets: mx.array) -> tuple[int, int, int]:
    # sum ceil(length/32), including tail, is bounded by ceil(T/32) + B.
    return (128 * ((q.shape[0] + 31) // 32 + offsets.size - 1), q.shape[1], 1)


def _tiles(q: mx.array, offsets: mx.array) -> mx.array:
    lengths = mx.concatenate([offsets[1:] - offsets[:-1], q.shape[0] - offsets[-1:]])
    return mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum((lengths + 31) // 32)])


def _packed_forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                    tiles: mx.array) -> _Outputs:
    out, lse = _PACKED_FORWARD(inputs=[q, k, v, offsets, tiles], template=_parameters(q),
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[mx.float32, mx.float32])
    return out, lse


_packed_attention = cast(_PackedFunction, mx.custom_function(_packed_forward))


@_packed_attention.vjp
def _packed_vjp(primals: _PackedInputs, cotangents: _Outputs, outputs: _Outputs) -> _PackedInputs:
    q, k, v, offsets, tiles = primals
    out, lse = outputs
    dout = cotangents[0].astype(mx.float32)
    delta = mx.sum(out * dout, axis=-1)
    inputs = [*primals, lse, dout, delta]
    parameters = _parameters(q)
    grid = _grid(q, offsets)
    dq, _ = _PACKED_BACKWARD(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=grid, threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,)], output_dtypes=[q.dtype, mx.float32])
    dk, dv = _PACKED_BACKWARD(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=grid, threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[k.dtype, v.dtype])
    return dq, dk, dv, mx.zeros_like(offsets), mx.zeros_like(tiles)


def packed_scene_attention(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
    """Attend independently within packed Scenes without relation bias.

    For QKV shaped [T,H,D], the caller supplies int32 [B+1] offsets that start
    at zero, are nondecreasing, and end at or before T. Unused capacity after
    the last offset has zero outputs and QKV cotangents. Only first-order VJP
    is supported.
    """
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[1] == 0 or not 8 <= q.shape[2] <= 64 or q.shape[2] % 8):
        raise ValueError('packed Scene attention requires matching [T,H,D] QKV, D in {8,16,...,64}')
    if q.dtype not in (mx.float16, mx.bfloat16, mx.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('packed Scene attention requires matching float32/bfloat16/float16 QKV')
    if offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != mx.int32:
        raise ValueError('packed Scene attention requires a nonempty int32 offset vector')
    if not q.shape[0]:
        return q
    offsets = mx.stop_gradient(offsets)
    out, _ = _packed_attention(q, k, v, offsets, _tiles(q, offsets))
    return out.astype(q.dtype)


def _padded_readout_rows(starts: tuple[int, ...], width: int) -> tuple[NDArray[np.int32], NDArray[np.bool_]]:
    offsets = np.asarray(starts, dtype=np.int32)
    lengths = np.diff(offsets)[:, None]
    local = np.arange(width, dtype=np.int32)[None, :]
    return offsets[:-1, None] + np.minimum(local, lengths - 1), local < lengths


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
) -> Callable[[mx.array, mx.array, mx.array], mx.array]:
    """Attend from selected packed rows to each scene's full key/value span.

    Both offset lists describe the same nonempty scenes with at least one query
    each. Q contains only selected rows, in scene order, and K/V can have extra
    capacity after the last scene. Only SDPA sees rectangular padded batches.
    """
    scenes = len(key_starts) - 1
    longest_key = max(stop - start for start, stop in pairwise(key_starts))
    longest_query = max(stop - start for start, stop in pairwise(query_starts))
    key_positions, query_positions, readout, mask = None, None, None, None
    if scenes * longest_key != key_starts[-1]:
        positions, valid = _padded_readout_rows(key_starts, longest_key)
        key_positions = mx.array(positions)
        mask = mx.array(valid)[:, None, None, :]
    if scenes * longest_query != query_starts[-1]:
        positions, valid = _padded_readout_rows(query_starts, longest_query)
        query_positions = mx.array(positions)
        readout = mx.array(np.flatnonzero(valid).astype(np.int32))

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        query_batch = (q.reshape(scenes, longest_query, *q.shape[1:]) if query_positions is None
                       else q[query_positions])
        if key_positions is None:
            shape = (scenes, longest_key, *k.shape[1:])
            key_batch = k[:key_starts[-1]].reshape(shape)
            value_batch = v[:key_starts[-1]].reshape(shape)
        else:
            key_batch, value_batch = k[key_positions], v[key_positions]
        result = mx.fast.scaled_dot_product_attention(
            query_batch.transpose(0, 2, 1, 3), key_batch.transpose(0, 2, 1, 3),
            value_batch.transpose(0, 2, 1, 3), scale=q.shape[-1] ** -0.5, mask=mask,
        ).transpose(0, 2, 1, 3).reshape(-1, *q.shape[1:])
        return result if readout is None else result[readout]

    return attend


def _forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
             bias: mx.array, bias_offsets: mx.array, tiles: mx.array,
             pair_rows: mx.array | None = None) -> _Outputs:
    if q.shape[0] == 0:
        return q.astype(mx.float32), mx.zeros(q.shape[:-1], dtype=mx.float32)
    kernels = _DENSE if pair_rows is None else _INDEXED
    route = [] if pair_rows is None else [pair_rows]
    out, lse = kernels.forward(
        inputs=[q, k, v, offsets, bias, bias_offsets, tiles, *route],
        template=_parameters(q), grid=_grid(q, offsets), threadgroup=(128, 1, 1),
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
    parameters = _parameters(q)
    dq, _, db = _DENSE.backward(
        inputs=inputs, template=[*parameters, ('KV', False), ('SPARSE', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,), bias.shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32])
    dk, dv, _ = _DENSE.backward(
        inputs=inputs, template=[*parameters, ('KV', True), ('SPARSE', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape, (1,)],
        output_dtypes=[k.dtype, v.dtype, mx.float32])
    return (dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype),
            mx.zeros_like(offsets), db.astype(bias.dtype),
            mx.zeros_like(bias_offsets), mx.zeros_like(tiles))


# Each edge receives its pair's cotangent (including duplicate kinds/directions); the
# established embedding gather VJP performs the final learned-weight reduction.
SceneEdges = tuple[mx.array, mx.array, mx.array, mx.array]
_SparseInputs = tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array,
                      mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]


class _SparseFunction(Protocol):
    def __call__(self, q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                 bias: mx.array, bias_offsets: mx.array, tiles: mx.array,
                 edge_values: mx.array, edge_positions: mx.array, edge_scenes: mx.array,
                 edge_valid: mx.array, pair_rows: mx.array) -> _Outputs: ...
    def vjp(self, function: Callable[[_SparseInputs, _Outputs, _Outputs], _SparseInputs]
            ) -> Callable[[_SparseInputs, _Outputs, _Outputs], _SparseInputs]: ...


def _sparse_forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                    bias: mx.array, bias_offsets: mx.array, tiles: mx.array,
                    edge_values: mx.array, edge_positions: mx.array, edge_scenes: mx.array,
                    edge_valid: mx.array, pair_rows: mx.array) -> _Outputs:
    # The signed offsets serve as an unused input on the dense route.
    return _forward(q, k, v, offsets, bias, bias_offsets, tiles,
                    None if pair_rows.dtype == mx.int32 else pair_rows)


_sparse_attention = cast(_SparseFunction, mx.custom_function(_sparse_forward))


@_sparse_attention.vjp
def _sparse_vjp(primals: _SparseInputs, cotangents: _Outputs,
                outputs: _Outputs) -> _SparseInputs:
    q, k, v, offsets, bias, bias_offsets, tiles, edges, positions, scenes, valid, pair_rows = primals
    if q.shape[0] == 0:
        return (mx.zeros_like(q), mx.zeros_like(k), mx.zeros_like(v),
                mx.zeros_like(offsets), mx.zeros_like(bias), mx.zeros_like(bias_offsets),
                mx.zeros_like(tiles), mx.zeros_like(edges), mx.zeros_like(positions),
                mx.zeros_like(scenes), mx.zeros_like(valid), mx.zeros_like(pair_rows))
    out, lse = outputs
    dout = cotangents[0].astype(mx.float32)
    delta = mx.sum(out * dout, axis=-1)
    indexed = pair_rows.dtype != mx.int32
    kernels = _INDEXED if indexed else _DENSE
    route = [pair_rows] if indexed else []
    inputs = [q, k, v, offsets, bias, bias_offsets, tiles, *route, lse, dout, delta]
    parameters = [*_parameters(q), ('SPARSE', True)]
    dq, _, _ = kernels.backward(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,), (1,)], output_dtypes=[q.dtype, mx.float32, mx.float32])
    dk, dv, _ = kernels.backward(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape, (1,)], output_dtypes=[k.dtype, v.dtype, mx.float32])
    if edges.shape[0]:
        de, = kernels.edge_backward(
            inputs=[q, k, v, offsets, bias, bias_offsets, *route, lse, dout, delta, positions, scenes, valid],
            template=[('H', q.shape[1]), ('D', q.shape[2]),
                      ('Bias', bias.dtype), ('Edge', edges.dtype)],
            grid=(edges.shape[0] * 32, q.shape[1], 1), threadgroup=(128, 1, 1),
            output_shapes=[edges.shape], output_dtypes=[edges.dtype])
    else:
        de = mx.zeros_like(edges)
    # bias is stopped at the call boundary: this zero cotangent is never
    # evaluated/allocated. The only live relation cotangent is the small de.
    return (dq, dk, dv, mx.zeros_like(offsets), mx.zeros_like(bias),
            mx.zeros_like(bias_offsets), mx.zeros_like(tiles), de,
            mx.zeros_like(positions), mx.zeros_like(scenes), mx.zeros_like(valid), mx.zeros_like(pair_rows))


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
                    edges: SceneEdges | None = None, pair_rows: mx.array | None = None) -> mx.array:
    """Attend inside segments; metadata values are validated by Host preparation.

    offsets starts at zero, is nondecreasing, and ends <= T. bias_offsets starts
    at zero with differences exactly equal to squared segment lengths, and ends
    within the packed pair capacity (bias.shape[0] for dense, pair_rows.size
    for indexed). Values must fit int32. Checking these values here would
    force GPU-to-Host synchronization, so callers own these value invariants.

    Optional edges are (values[E,H], compact_pair_positions[E], scenes[E], valid[E]).
    values must be the differentiable contributions used to build bias by scatter-
    addition at those pair positions, before bias's compute-dtype cast. They must
    cover every trainable bias contribution, including duplicate/directional edges.
    The helper consumes the supplied forward bias; it does not reconstruct or
    verify this same-source invariant. With edges, bias itself is stopped and
    all relation cotangents flow through values. Other bias parameters therefore
    require their own explicit edges rather than an additional dense-bias path.
    With pair_rows, each flat pair indexes a row of the FP32 bias table, and the
    edge positions still refer to flat pairs. Indexed bias requires explicit edges.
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
        raise ValueError('tiled attention bias must be a floating [rows,H] table')
    if pair_rows is not None and (edges is None or bias.dtype != mx.float32 or bias.shape[0] == 0
                                  or pair_rows.ndim != 1 or pair_rows.dtype not in (mx.uint16, mx.uint32)):
        raise ValueError('indexed Scene bias requires a nonempty FP32 table, unsigned pair rows and edges')
    offsets = mx.stop_gradient(offsets)
    bias_offsets = mx.stop_gradient(bias_offsets)
    tiles = mx.stop_gradient(_tiles(q, offsets))
    if edges is None:
        out, _ = _attention(q, k, v, offsets, bias, bias_offsets, tiles)
    else:
        values, positions, scenes, valid = edges
        if (values.ndim != 2 or values.shape[1] != q.shape[1]
                or values.dtype not in floats or positions.shape != values.shape[:1]
                or scenes.shape != positions.shape or valid.shape != positions.shape
                or positions.dtype != mx.int32 or scenes.dtype != mx.int32
                or valid.dtype != mx.bool_):
            raise ValueError('Scene edges require [E,H] values and int32/bool [E] routing')
        out, _ = _sparse_attention(q, k, v, offsets, mx.stop_gradient(bias), bias_offsets,
            tiles, values, mx.stop_gradient(positions),
            mx.stop_gradient(scenes), mx.stop_gradient(valid),
            bias_offsets if pair_rows is None else mx.stop_gradient(pair_rows))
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
