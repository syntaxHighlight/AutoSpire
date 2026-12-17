"""Noncausal packed scene attention and thin readout for CUDA (Triton) and CPU."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from kernels.torch_device import to_device

type PackedAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
type PackedSelfAttention = Callable[[torch.Tensor], torch.Tensor]


def _cuda_triton_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"


def _native_scene_attention(
    qkv: torch.Tensor, *, starts: tuple[int, ...],
) -> torch.Tensor:
    q, k, v = qkv.unbind(1)
    outputs = []
    scale = q.shape[-1] ** -0.5
    for start, stop in pairwise(starts):
        if start != stop:
            qi, ki, vi = (t[start:stop].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            res = F.scaled_dot_product_attention(qi, ki, vi, scale=scale)
            outputs.append(res[0].transpose(0, 1))
    packed = torch.cat(outputs, dim=0) if outputs else q[:0]
    pad = q.shape[0] - starts[-1]
    return F.pad(packed, (0, 0, 0, 0, 0, pad)) if pad else packed


def _padded_attention_rows(
    starts: tuple[int, ...], width: int, members: tuple[int, ...] | None, device: torch.device,
) -> tuple[torch.Tensor | slice, NDArray[np.bool_] | None]:
    if members is None and (len(starts) - 1) * width == starts[-1]:
        return slice(starts[-1]), None

    offsets = np.asarray(starts, dtype=np.int64)
    lengths = np.diff(offsets)
    offsets = offsets[:-1]
    if members is not None:
        indices = np.asarray(members, dtype=np.int64)
        offsets, lengths = offsets[indices], lengths[indices]
        if np.all(lengths == width):
            if members[-1] - members[0] + 1 == len(members):
                return slice(starts[members[0]], starts[members[-1] + 1]), None
            return to_device(offsets[:, None] + np.arange(width, dtype=np.int64), device, dtype=torch.long), None

    local = np.arange(width, dtype=np.int64)[None, :]
    valid = local < lengths[:, None]
    positions = offsets[:, None] + np.minimum(local, lengths[:, None] - 1)
    return to_device(positions, device, dtype=torch.long), valid


def _padded_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int, *,
    device: torch.device, members: tuple[int, ...] | None = None,
) -> PackedAttention:
    if members is None:
        scenes = len(key_starts) - 1
        longest_key = max(stop - start for start, stop in pairwise(key_starts))
    else:
        scenes = len(members)
        longest_key = max(key_starts[i + 1] - key_starts[i] for i in members)
    key_positions, valid_keys = _padded_attention_rows(key_starts, longest_key, members, device)
    if key_starts == query_starts:
        query_positions, valid_queries = key_positions, valid_keys
    else:
        query_positions, valid_queries = _padded_attention_rows(query_starts, longest_query, members, device)
    mask = None if valid_keys is None else to_device(valid_keys, device, dtype=torch.bool)[:, None, None, :]
    readout = (
        None if valid_queries is None
        else to_device(np.flatnonzero(valid_queries).astype(np.int64), device, dtype=torch.long)
    )

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        heads, head_dim = q.shape[1], q.shape[2]
        qb = q[query_positions].reshape(scenes, longest_query, heads, head_dim).transpose(1, 2)
        kb = k[key_positions].reshape(scenes, longest_key, heads, head_dim).transpose(1, 2)
        vb = v[key_positions].reshape(scenes, longest_key, heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qb, kb, vb, attn_mask=mask, scale=head_dim ** -0.5,
        ).transpose(1, 2).reshape(-1, heads, head_dim)
        return out if readout is None else out[readout]

    return attend


def _bucketed_scene_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...],
    buckets: tuple[tuple[int, ...], ...], *, device: torch.device,
) -> PackedAttention:
    query_sizes = tuple(stop - start for start, stop in pairwise(query_starts))
    attentions = tuple(
        _padded_scene_attention(
            key_starts, query_starts, max(query_sizes[i] for i in members), device=device, members=members,
        )
        for members in buckets
    )
    if len(attentions) == 1:
        return attentions[0]
    restore = None
    if any(left[-1] >= right[0] for left, right in pairwise(buckets)):
        original_rows = np.empty(query_starts[-1], dtype=np.int64)
        cursor = 0
        for members in buckets:
            for i in members:
                stop = cursor + query_sizes[i]
                original_rows[query_starts[i]:query_starts[i + 1]] = np.arange(cursor, stop, dtype=np.int64)
                cursor = stop
        restore = to_device(original_rows, device, dtype=torch.long)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed = torch.cat([attention(q, k, v) for attention in attentions], dim=0)
        return packed if restore is None else packed[restore]

    return attend


def _bucketed_self_attention(starts: tuple[int, ...], *, device: torch.device) -> PackedAttention:
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for scene, (start, stop) in enumerate(pairwise(starts)):
        length = stop - start
        if length:
            groups[(length - 1).bit_length()].append(scene)
    if not groups:
        return lambda q, k, v: F.pad(q[:0], (0, 0, 0, 0, 0, len(q)))
    buckets = tuple(tuple(members) for members in groups.values())
    attention = _bucketed_scene_attention(starts, starts, buckets, device=device)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed = attention(q, k, v)
        pad = q.shape[0] - starts[-1]
        return F.pad(packed, (0, 0, 0, 0, 0, pad)) if pad else packed

    return attend


def _readout_buckets(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], longest_query: int, *, device: torch.device,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    scenes = len(key_starts) - 1
    if device.type == "cpu":
        return None
    sizes = np.column_stack((np.diff(key_starts), np.diff(query_starts)))
    padded_keys = scenes * int(sizes[:, 0].max())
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


@dataclass(frozen=True, slots=True)
class PackedSceneAttention:
    """Attend independently within each scene of a [T, 3, H, D] projection."""

    _static_starts: tuple[int, ...]
    _device: torch.device
    _use_triton: bool = False
    _prepared: Callable[[], PackedSelfAttention] | None = None

    @staticmethod
    def uses_triton(*, head_width: int, dtype: torch.dtype, device: torch.device) -> bool:
        return (device.type == "cuda" and 1 <= head_width <= 64 and dtype in (torch.bfloat16, torch.float32)
                and _cuda_triton_enabled())

    @classmethod
    def for_layout(
        cls, starts: tuple[int, ...], *, head_width: int, dtype: torch.dtype, device: torch.device,
    ) -> PackedSceneAttention:
        if cls.uses_triton(head_width=head_width, dtype=dtype, device=device):
            if (head_width == 32 and dtype == torch.bfloat16 and starts[-1]
                    and torch.cuda.get_device_capability(device) == (8, 9)):
                from kernels._triton_cuda import AttentionTile, prepare_tiled_self_attention

                # L4 forward + VJP sweep. Keep the 32-key reduction order.
                prepared = prepare_tiled_self_attention(starts, device=device, tile=AttentionTile(64, 32, 2, 2))
                return cls(starts, device, _use_triton=True, _prepared=prepared)
            return cls(starts, device, _use_triton=True)
        return cls(starts, device)

    def prepare(self) -> PackedSceneAttention:
        if not self._use_triton or self._prepared is not None:
            return self
        from kernels._triton_cuda import prepare_tiled_self_attention
        return PackedSceneAttention(
            self._static_starts, self._device, True,
            prepare_tiled_self_attention(self._static_starts, device=self._device),
        )

    def bind(self) -> PackedSelfAttention:
        if self._prepared is not None:
            return self._prepared()
        if self._device.type == "cuda":
            if self._use_triton:
                from kernels._triton_cuda import prepare_tiled_self_attention
                return prepare_tiled_self_attention(self._static_starts, device=self._device)()
            attend = _bucketed_self_attention(self._static_starts, device=self._device)
            return lambda qkv: attend(*qkv.unbind(1))
        return partial(_native_scene_attention, starts=self._static_starts)


def training_scene_spans(
    starts: tuple[int, ...], *, width: int, head_width: int, dtype: torch.dtype, device: torch.device,
) -> tuple[tuple[int, ...], ...]:
    """Rebase complete scenes for the L4 trunk without subdividing loss or optimizer batches."""
    # At width 256, the L4 sweep favored ~14k rows over processing ~100k
    # rows at once. Keep a short tail together with the previous tile.
    tile = 14 * 1024
    if (
        starts[-1] <= tile + tile // 4 or width != 256 or head_width != 32 or dtype != torch.bfloat16
        or not PackedSceneAttention.uses_triton(head_width=head_width, dtype=dtype, device=device)
        or torch.cuda.get_device_capability(device) != (8, 9)
    ):
        return (starts,)
    spans = []
    first = 0
    while first < len(starts) - 1:
        last = len(starts) - 1
        if starts[-1] - starts[first] > tile + tile // 4:
            last = bisect_left(starts, starts[first] + tile)
        spans.append(tuple(s - starts[first] for s in starts[first:last + 1]))
        first = last
    return tuple(spans)


def packed_scene_readout_uses_padding(*, device: torch.device) -> bool:
    return not (device.type == "cuda" and _cuda_triton_enabled())


def prepare_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> Callable[[], PackedAttention]:
    if not packed_scene_readout_uses_padding(device=device):
        from kernels._triton_cuda import prepare_segmented_readout
        return prepare_segmented_readout(key_starts, query_starts, device=device)
    return partial(_padded_readout, key_starts, query_starts, device=device)


def packed_scene_readout_attention(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> PackedAttention:
    """Attend from selected packed rows to each scene's full key/value span."""
    return prepare_readout_attention(key_starts, query_starts, device=device)()


def _padded_readout(
    key_starts: tuple[int, ...], query_starts: tuple[int, ...], *, device: torch.device,
) -> PackedAttention:
    longest_query = max(stop - start for start, stop in pairwise(query_starts))
    buckets = _readout_buckets(key_starts, query_starts, longest_query, device=device)
    if buckets is not None:
        return _bucketed_scene_attention(key_starts, query_starts, buckets, device=device)
    return _padded_scene_attention(key_starts, query_starts, longest_query, device=device)
