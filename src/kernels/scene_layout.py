"""CPU preparation for packed independent scenes and typed relation edges."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int32]
type LocalSceneEdge = tuple[int, int, int]
_INT32_MAX = int(np.iinfo(np.int32).max)


@dataclass(frozen=True, slots=True)
class SceneEdge:
    segment: int
    source: int
    target: int
    kind: int


@dataclass(frozen=True, slots=True, eq=False)
class SceneLayout:
    offsets: IntArray
    bias_offsets: IntArray
    edge_positions: IntArray
    edge_segments: IntArray
    edge_kinds: IntArray
    max_segment_length: int

    @property
    def token_count(self) -> int:
        return int(self.offsets[-1])

    @property
    def pair_count(self) -> int:
        return int(self.bias_offsets[-1])


def _scene_offsets(lengths: Sequence[int], edge_count: int) -> tuple[IntArray, IntArray]:
    sizes = tuple(length * length for length in lengths)
    token_count = sum(lengths)
    # Match the int32 shader indices and upper bounds of both kernel launches.
    if (token_count > _INT32_MAX or sum(sizes) > _INT32_MAX
            or (token_count + 31) // 32 + len(lengths) > _INT32_MAX // 128
            or edge_count > _INT32_MAX // 32):
        raise ValueError("packed scene layout exceeds int32 indexing")

    offsets = np.zeros(len(lengths) + 1, dtype=np.int32)
    bias_offsets = np.zeros_like(offsets)
    np.cumsum(lengths, dtype=np.int32, out=offsets[1:])
    np.cumsum(sizes, dtype=np.int32, out=bias_offsets[1:])
    return offsets, bias_offsets


def _scene_layout(
    offsets: IntArray, bias_offsets: IntArray, positions: list[int], segments: list[int],
    kinds: list[int], max_segment_length: int,
) -> SceneLayout:
    edge_positions = np.asarray(positions, dtype=np.int32)
    edge_segments = np.asarray(segments, dtype=np.int32)
    edge_kinds = np.asarray(kinds, dtype=np.int32)
    for metadata in (offsets, bias_offsets, edge_positions, edge_segments, edge_kinds):
        metadata.setflags(write=False)
    return SceneLayout(offsets, bias_offsets, edge_positions, edge_segments, edge_kinds, max_segment_length)


def build_scene_layout(lengths: Sequence[int], edges: Sequence[SceneEdge] = ()) -> SceneLayout:
    """Validate raw lengths and relations and map them to compact bias pairs."""
    lengths = tuple(lengths)
    if any(type(length) is not int or length < 0 for length in lengths):
        raise ValueError("scene lengths must be nonnegative integers")
    offsets, bias_offsets = _scene_offsets(lengths, len(edges))

    positions: list[int] = []
    segments: list[int] = []
    kinds: list[int] = []
    for edge in edges:
        segment, source, target, kind = edge.segment, edge.source, edge.target, edge.kind
        if (any(type(value) is not int for value in (segment, source, target, kind))
                or not 0 <= segment < len(lengths) or not 0 <= kind <= _INT32_MAX):
            raise ValueError("scene relation must address a valid segment and relation kind")
        length = lengths[segment]
        if not (0 <= source < length and 0 <= target < length):
            raise ValueError("scene relation must address local rows in its segment")
        positions.append(int(bias_offsets[segment]) + source * length + target)
        segments.append(segment)
        kinds.append(kind)

    return _scene_layout(offsets, bias_offsets, positions, segments, kinds, max(lengths, default=0))


def pack_scene_layout(views: Sequence[tuple[int, Sequence[LocalSceneEdge]]]) -> SceneLayout:
    """Pack validated geometry in view order, checking aggregate kernel capacity."""
    lengths = tuple(length for length, _ in views)
    offsets, bias_offsets = _scene_offsets(lengths, sum(len(edges) for _, edges in views))
    positions: list[int] = []
    segments: list[int] = []
    kinds: list[int] = []
    for segment, (length, edges) in enumerate(views):
        bias_offset = int(bias_offsets[segment])
        for source, target, kind in edges:
            positions.append(bias_offset + source * length + target)
            segments.append(segment)
            kinds.append(kind)
    return _scene_layout(offsets, bias_offsets, positions, segments, kinds, max(lengths, default=0))
