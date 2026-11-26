"""Prepare and pack independent scene views without model weights or device reads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from kernels.scene_layout import LocalSceneEdge, SceneLayout, pack_scene_layout

SCENE_KINDS = 2
ACTION_ROLES = 9
RELATION_KINDS = SCENE_KINDS + 2 * ACTION_ROLES
ACTION_READOUT_SLOTS = 3
_INT32_MAX = (1 << 31) - 1


class SceneEdge(Protocol):
    @property
    def source(self) -> int: ...

    @property
    def target(self) -> int: ...

    @property
    def kind(self) -> int: ...


class ActionEdge(Protocol):
    @property
    def action_position(self) -> int: ...

    @property
    def scene_position(self) -> int: ...

    @property
    def role(self) -> int: ...


type Relation = LocalSceneEdge


@dataclass(frozen=True, slots=True)
class SceneWork:
    tokens: int = 0
    pairs: int = 0
    segments: int = 0
    edges: int = 0

    def __add__(self, other: SceneWork) -> SceneWork:
        return SceneWork(self.tokens + other.tokens, self.pairs + other.pairs,
                         self.segments + other.segments, self.edges + other.edges)


@dataclass(frozen=True, slots=True)
class SceneGeometry:
    """Local lengths and relations established by scene_geometry."""

    history_length: int
    scene_length: int
    tail_length: int
    edges: tuple[Relation, ...]

    @property
    def length(self) -> int:
        return self.history_length + self.scene_length + self.tail_length

    @property
    def work(self) -> SceneWork:
        return SceneWork(self.length, self.length * self.length, 1, len(self.edges))


def validate_scene_length(length: int) -> None:
    if length * length > _INT32_MAX:
        raise ValueError("scene pair offsets exceed int32 capacity")


def scene_geometry(
    history_length: int, scene_length: int, tail_length: int,
    scene_relations: Sequence[SceneEdge] = (), action_relations: Sequence[ActionEdge] = (),
) -> SceneGeometry:
    if history_length < 0 or scene_length <= 0 or tail_length < 0:
        raise ValueError("scene geometry requires entities and nonnegative history and tail lengths")
    validate_scene_length(history_length + scene_length + tail_length)
    edges: list[Relation] = []
    for source, target, kind in dict.fromkeys(
        (edge.source, edge.target, edge.kind) for edge in scene_relations
    ):
        if not (0 <= source < scene_length and 0 <= target < scene_length and 0 <= kind < SCENE_KINDS):
            raise ValueError("scene relation exceeds its scene or relation layout")
        edges.append((history_length + source, history_length + target, int(kind)))
    for action_pos, scene_pos, role in dict.fromkeys(
        (edge.action_position, edge.scene_position, edge.role) for edge in action_relations
    ):
        if not (0 <= action_pos < tail_length and 0 <= scene_pos < scene_length and 0 <= role < ACTION_ROLES):
            raise ValueError("action relation exceeds its action, scene, or role layout")
        action = history_length + scene_length + action_pos
        entity = history_length + scene_pos
        kind = SCENE_KINDS + 2 * role
        edges.extend(((action, entity, kind), (entity, action, kind + 1)))
    return SceneGeometry(history_length, scene_length, tail_length, tuple(edges))


@dataclass(frozen=True, slots=True)
class ScenePackLimits:
    tokens: int = 2_048
    pairs: int = 262_144
    segments: int = 256
    edges: int = 32_768

    def __post_init__(self) -> None:
        if min(self.tokens, self.pairs, self.segments, self.edges) <= 0:
            raise ValueError("scene pack limits must be positive")

    def exceeded(self, work: SceneWork) -> tuple[str, ...]:
        return tuple(name for name, actual, limit in (
            ("tokens", work.tokens, self.tokens), ("pairs", work.pairs, self.pairs),
            ("segments", work.segments, self.segments), ("edges", work.edges, self.edges),
        ) if actual > limit)


@dataclass(frozen=True, slots=True, eq=False)
class CompactRelationBiasRoute:
    pair_rows: NDArray[np.uint16] | NDArray[np.uint32]
    edge_rows: NDArray[np.int32]
    row_count: int


def compact_relation_bias_route(layout: SceneLayout) -> CompactRelationBiasRoute:
    """Reserve row zero for missing pairs and group edges by directed pair."""
    occupied, inverse = np.unique(layout.edge_positions, return_inverse=True)
    count = occupied.size
    dtype = np.uint16 if count <= np.iinfo(np.uint16).max else np.uint32
    pair_rows = np.zeros(layout.pair_count, dtype=dtype)
    pair_rows[occupied] = np.arange(1, count + 1, dtype=dtype)
    edge_rows = inverse.astype(np.int32) + 1
    pair_rows.setflags(write=False)
    edge_rows.setflags(write=False)
    return CompactRelationBiasRoute(pair_rows, edge_rows, count + 1)


@dataclass(frozen=True, slots=True)
class ScenePack:
    indices: range
    layout: SceneLayout
    work: SceneWork
    split_reasons: tuple[str, ...]
    oversize_reasons: tuple[str, ...]
    bias_route: CompactRelationBiasRoute | None = None


@dataclass(frozen=True, slots=True)
class SceneBatchPlan:
    geometries: tuple[SceneGeometry, ...]
    packs: tuple[ScenePack, ...]
    work: SceneWork


def _scene_pack(
    geometries: tuple[SceneGeometry, ...], start: int, stop: int, work: SceneWork,
    split_reasons: tuple[str, ...], limits: ScenePackLimits, *, compact_relation_bias: bool,
) -> ScenePack:
    layout = pack_scene_layout([(view.length, view.edges) for view in geometries[start:stop]])
    route = compact_relation_bias_route(layout) if compact_relation_bias else None
    return ScenePack(range(start, stop), layout, work, split_reasons, limits.exceeded(work), route)


def plan_scene_packs(
    views: Sequence[SceneGeometry], *, limits: ScenePackLimits = ScenePackLimits(),
    compact_relation_bias: bool = False,
) -> SceneBatchPlan:
    """Greedily pack logical views in order, keeping an oversized view intact."""
    geometries = tuple(views)
    packs: list[ScenePack] = []
    total = work = SceneWork()
    start = 0
    for index, view in enumerate(geometries):
        addition = view.work
        combined = work + addition
        reasons = limits.exceeded(combined)
        if index > start and reasons:
            packs.append(_scene_pack(geometries, start, index, work, reasons, limits,
                                     compact_relation_bias=compact_relation_bias))
            start = index
            combined = addition
        work = combined
        total += addition
    if geometries:
        packs.append(_scene_pack(geometries, start, len(geometries), work, (), limits,
                                 compact_relation_bias=compact_relation_bias))
    return SceneBatchPlan(geometries, tuple(packs), total)
