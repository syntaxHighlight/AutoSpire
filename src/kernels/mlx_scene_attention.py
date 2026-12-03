"""Noncausal attention over packed, independent scenes.

Self-attention processes 32-by-32 tiles with online softmax and FP32 matrix
accumulation. Its first-order VJP recomputes probabilities for each tile.
Readout attention uses only the requested query rows in each scene.
"""

from collections.abc import Callable
from functools import cache
from itertools import pairwise
from typing import Protocol, cast

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from kernels._metal_resources import metal_source
from kernels._mlx_segmented_readout import segmented_readout


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_Outputs = tuple[mx.array, mx.array]
_SCENE_HEADER = metal_source("SceneAttention.h")
_PACKED_FORWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_forward_no_bias', input_names=['q', 'k', 'v', 'offsets', 'tiles'],
    output_names=['out', 'lse'], header=_SCENE_HEADER, source=metal_source("SceneAttentionForward.metal")))
_PACKED_BACKWARD = cast(_Kernel, mx.fast.metal_kernel(
    name='scene_tiled_attention_backward_no_bias',
    input_names=['q', 'k', 'v', 'offsets', 'tiles', 'lse', 'dout', 'delta'],
    output_names=['grad1', 'grad2'], header=_SCENE_HEADER, source=metal_source("SceneAttentionBackward.metal")))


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


type _Readout = Callable[[mx.array, mx.array, mx.array], mx.array]


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
) -> _Readout:
    """Attend from selected packed rows to each scene's full key/value span.

    Both offset lists describe the same nonempty scenes with at least one query
    each. Q contains only selected rows, in scene order, and K/V can have extra
    capacity after the last scene. GPU single-query readouts with matching
    Q/K/V layouts read packed K/V directly. Other layouts use MLX SDPA.
    """
    longest_query = max(stop - start for start, stop in pairwise(query_starts))
    if longest_query != 1:
        return _padded_scene_readout(key_starts, query_starts, longest_query)

    offsets = mx.array(key_starts, dtype=mx.int32)

    @cache
    def native_readout() -> _Readout:
        return _padded_scene_readout(key_starts, query_starts, longest_query)

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        if (mx.default_device().type == mx.gpu and q.shape[1:] == k.shape[1:]
                and k.shape == v.shape and q.dtype == k.dtype == v.dtype):
            return segmented_readout(q, k, v, offsets)
        return native_readout()(q, k, v)

    return attend


def _padded_scene_readout(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int,
) -> _Readout:
    scenes = len(key_starts) - 1
    longest_key = max(stop - start for start, stop in pairwise(key_starts))
    key_positions, query_positions, readout = None, None, None
    if scenes * longest_key != key_starts[-1]:
        positions, valid = _padded_readout_rows(key_starts, longest_key)
        key_positions = mx.array(positions)
        mask = mx.array(valid)[:, None, None, :]
    else:
        # MLX 0.32.4 needs an explicit mask to select a backward-capable
        # GPU kernel for some short-query shapes, even with uniform keys.
        mask = mx.ones((1, 1, 1, longest_key), dtype=mx.bool_)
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
