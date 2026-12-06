"""Noncausal attention over packed, independent scenes.

Metal self-attention processes 32-by-32 tiles with online softmax and FP32
matrix accumulation. CUDA batches scenes of similar lengths for MLX SDPA.
Readout attention uses only the requested query rows in each scene.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from itertools import pairwise
from typing import Protocol, cast

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from kernels._metal_resources import metal_source
from kernels._mlx_segmented_readout import segmented_readout
from kernels.mlx_device import cuda_active, metal_active

type PackedAttention = Callable[[mx.array, mx.array, mx.array], mx.array]
_MAX_SEGMENTED_QUERIES = 2


@dataclass(frozen=True, slots=True)
class PackedSceneAttention:
    """Attend independently within each scene over matching [T,H,D] Q/K/V.

    Offsets are nondecreasing int32 boundaries from zero to the last valid
    row. Any capacity after that boundary has zero outputs and cotangents.
    This layout is a compilation cache key. It retains exact scene boundaries
    when they affect the graph. Boundaries passed into the graph can vary
    without changing the key. The operator supports first-order VJP.
    """

    _static_starts: tuple[int, ...] | None
    _bucketed: bool = False

    @classmethod
    def for_layout(cls, starts: tuple[int, ...], *, head_width: int, dtype: mx.Dtype) -> PackedSceneAttention:
        """Prepare for the active device and the shared Q/K/V head layout."""
        if (metal_active() and head_width in range(8, 65, 8)
                and dtype in (mx.float16, mx.bfloat16, mx.float32)):
            return cls(None)
        return cls(starts, _bucketed=cuda_active())

    def bind(self, offsets: mx.array) -> PackedAttention:
        """Bind runtime offsets for the layout's scenes, including empty segments."""
        if self._static_starts is None:
            return partial(_tiled_scene_attention, offsets=offsets)
        if self._bucketed:
            return _bucketed_self_attention(self._static_starts)
        return partial(_native_scene_attention, starts=self._static_starts)


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_Outputs = tuple[mx.array, mx.array]


@cache
def _packed_kernels() -> tuple[_Kernel, _Kernel]:
    header = metal_source("SceneAttention.h")
    forward = cast(_Kernel, mx.fast.metal_kernel(
        name='scene_tiled_attention_forward_no_bias', input_names=['q', 'k', 'v', 'offsets', 'tiles'],
        output_names=['out', 'lse'], header=header, source=metal_source("SceneAttentionForward.metal")))
    backward = cast(_Kernel, mx.fast.metal_kernel(
        name='scene_tiled_attention_backward_no_bias',
        input_names=['q', 'k', 'v', 'offsets', 'tiles', 'lse', 'dout', 'delta'],
        output_names=['grad1', 'grad2'], header=header, source=metal_source("SceneAttentionBackward.metal")))
    return forward, backward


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
    forward, _ = _packed_kernels()
    out, lse = forward(inputs=[q, k, v, offsets, tiles], template=_parameters(q),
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
    _, backward = _packed_kernels()
    dq, _ = backward(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=grid, threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,)], output_dtypes=[q.dtype, mx.float32])
    dk, dv = backward(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=grid, threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[k.dtype, v.dtype])
    return dq, dk, dv, mx.zeros_like(offsets), mx.zeros_like(tiles)


def _tiled_scene_attention(q: mx.array, k: mx.array, v: mx.array, *, offsets: mx.array) -> mx.array:
    if not q.shape[0]:
        return q
    offsets = mx.stop_gradient(offsets)
    out, _ = _packed_attention(q, k, v, offsets, _tiles(q, offsets))
    return out.astype(q.dtype)


def _native_scene_attention(q: mx.array, k: mx.array, v: mx.array, *, starts: tuple[int, ...]) -> mx.array:
    outputs = []
    for start, stop in pairwise(starts):
        if start != stop:
            inputs = [values[start:stop].transpose(1, 0, 2)[None] for values in (q, k, v)]
            result = mx.fast.scaled_dot_product_attention(*inputs, scale=q.shape[-1] ** -0.5)
            outputs.append(result[0].transpose(1, 0, 2))
    packed = mx.concatenate(outputs) if outputs else q[:0]
    return mx.pad(packed, [(0, len(q) - starts[-1]), (0, 0), (0, 0)])


def _bucketed_self_attention(starts: tuple[int, ...]) -> PackedAttention:
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for scene, (start, stop) in enumerate(pairwise(starts)):
        length = stop - start
        if length:
            # A scene's rectangle width is less than twice its valid length.
            # This also bounds native backward's quadratic score workspace.
            groups[(length - 1).bit_length()].append(scene)
    if not groups:
        return lambda q, k, v: mx.zeros_like(q)
    buckets = tuple(tuple(members) for members in groups.values())
    attention = _bucketed_scene_attention(starts, starts, buckets)

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        packed = attention(q, k, v)
        return mx.pad(packed, [(0, len(q) - starts[-1]), (0, 0), (0, 0)])

    return attend


def _padded_attention_rows(
    starts: tuple[int, ...], width: int, members: tuple[int, ...] | None,
) -> tuple[mx.array | slice, NDArray[np.bool_] | None]:
    if members is None and (len(starts) - 1) * width == starts[-1]:
        return slice(starts[-1]), None

    offsets = np.asarray(starts, dtype=np.int32)
    lengths = np.diff(offsets)
    offsets = offsets[:-1]
    if members is not None:
        indices = np.asarray(members, dtype=np.int32)
        offsets, lengths = offsets[indices], lengths[indices]
        if np.all(lengths == width):
            if members[-1] - members[0] + 1 == len(members):
                return slice(starts[members[0]], starts[members[-1] + 1]), None
            return mx.array(offsets[:, None] + np.arange(width, dtype=np.int32)), None

    local = np.arange(width, dtype=np.int32)[None, :]
    valid = local < lengths[:, None]
    positions = offsets[:, None] + np.minimum(local, lengths[:, None] - 1)
    return mx.array(positions), valid


def _readout_buckets(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    scenes = len(key_starts) - 1
    if not cuda_active() and (not metal_active() or scenes * longest_query == query_starts[-1]):
        return None

    sizes = np.column_stack((np.diff(key_starts), np.diff(query_starts)))
    padded_keys = scenes * int(sizes[:, 0].max())
    # An unsplit batch scores 2: one unit for padded K/V rows and one for Q×K pairs.
    # Require a 25% saving in this estimate before paying for another submission.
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


def packed_scene_readout_uses_padding(max_queries: int) -> bool:
    """Whether readout with matching Q/K/V layouts can require padded K/V."""
    return max_queries > _MAX_SEGMENTED_QUERIES or not metal_active()


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
) -> PackedAttention:
    """Attend from selected packed rows to each scene's full key/value span.

    Both offset lists describe the same nonempty scenes with at least one query
    each. Q contains only the requested queries in scene order, and K/V can
    have extra capacity after the last scene.
    """
    longest_query = max(stop - start for start, stop in pairwise(query_starts))
    if packed_scene_readout_uses_padding(longest_query):
        buckets = _readout_buckets(key_starts, query_starts, longest_query)
        if buckets is not None:
            return _bucketed_scene_attention(key_starts, query_starts, buckets)
        return _padded_scene_attention(key_starts, query_starts, longest_query)

    offsets = mx.array(key_starts, dtype=mx.int32)
    query_offsets = mx.array(query_starts, dtype=mx.int32)

    @cache
    def native_readout() -> PackedAttention:
        return _padded_scene_attention(key_starts, query_starts, longest_query)

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        if (metal_active() and q.shape[1:] == k.shape[1:]
                and k.shape == v.shape and q.dtype == k.dtype == v.dtype):
            return segmented_readout(q, k, v, offsets, query_offsets)
        return native_readout()(q, k, v)

    return attend


def _bucketed_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
    buckets: tuple[tuple[int, ...], ...],
) -> PackedAttention:
    query_sizes = tuple(stop - start for start, stop in pairwise(query_starts))
    attentions = tuple(
        _padded_scene_attention(
            key_starts, query_starts, max(query_sizes[i] for i in members), members=members,
        )
        for members in buckets
    )
    if len(attentions) == 1:
        return attentions[0]
    restore = None
    if any(left[-1] >= right[0] for left, right in pairwise(buckets)):
        original_rows = np.empty(query_starts[-1], dtype=np.int32)
        cursor = 0
        for members in buckets:
            for i in members:
                stop = cursor + query_sizes[i]
                original_rows[query_starts[i]:query_starts[i + 1]] = np.arange(cursor, stop, dtype=np.int32)
                cursor = stop
        restore = mx.array(original_rows)

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        packed = mx.concatenate([attention(q, k, v) for attention in attentions])
        return packed if restore is None else packed[restore]

    return attend


def _padded_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int, *,
    members: tuple[int, ...] | None = None,
) -> PackedAttention:
    if members is None:
        scenes = len(key_starts) - 1
        longest_key = max(stop - start for start, stop in pairwise(key_starts))
    else:
        scenes = len(members)
        longest_key = max(key_starts[i + 1] - key_starts[i] for i in members)
    key_positions, valid_keys = _padded_attention_rows(key_starts, longest_key, members)
    if key_starts == query_starts:
        query_positions, valid_queries = key_positions, valid_keys
    else:
        query_positions, valid_queries = _padded_attention_rows(query_starts, longest_query, members)
    mask = mx.array(valid_keys)[:, None, None, :] if valid_keys is not None else None
    if mask is None and metal_active():
        # MLX 0.32.4 needs a mask to select a backward-capable Metal kernel for some short queries.
        mask = mx.ones((1, 1, 1, longest_key), dtype=mx.bool_)
    readout = None if valid_queries is None else mx.array(np.flatnonzero(valid_queries).astype(np.int32))

    def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        query_batch = q[query_positions].reshape(scenes, longest_query, *q.shape[1:])
        key_batch = k[key_positions].reshape(scenes, longest_key, *k.shape[1:])
        value_batch = v[key_positions].reshape(scenes, longest_key, *v.shape[1:])
        result = mx.fast.scaled_dot_product_attention(
            query_batch.transpose(0, 2, 1, 3), key_batch.transpose(0, 2, 1, 3),
            value_batch.transpose(0, 2, 1, 3), scale=q.shape[-1] ** -0.5, mask=mask,
        ).transpose(0, 2, 1, 3).reshape(-1, *q.shape[1:])
        return result if readout is None else result[readout]

    return attend
