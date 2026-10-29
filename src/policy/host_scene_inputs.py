"""Bucketed numerical Scene inputs; references and wrapping stay outside graphs."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from encoding.arrays import ArraySceneInput
from encoding.host_field_inputs import (
    HostArray,
    HostFieldArrayInputs,
    capacity,
    prepare_fields_many,
    row_capacity,
)
from encoding.owner_layout import ATTACHMENT_TYPES, prepare_owner_layout
from encoding.packed_layout import PackedOwnerLayout, pack_owner_layouts
from encoding.scene_input import SCENE_TYPES, SceneInput
from encoding.vocabulary import Vocabulary
from policy.mlx_crystal import CrystalActions, crystal_actions

HostEdgeInputs: TypeAlias = tuple[HostArray, HostArray, HostArray]
HostLevelInputs: TypeAlias = tuple[HostArray, tuple[HostEdgeInputs, ...], HostArray]
# Edge source, edge destination in a compact owner table, edge mask, raw owner,
# owner count. Counts also mask padded owner rows.
HostRelationInputs: TypeAlias = tuple[HostArray, HostArray, HostArray, HostArray, HostArray]
HostSubjectArrayInputs: TypeAlias = tuple[tuple[HostLevelInputs, ...], HostArray,
                                    tuple[HostRelationInputs, ...], HostRelationInputs,
                                    HostArray, HostArray]
HostSceneArrayInputs: TypeAlias = tuple[HostFieldArrayInputs, HostSubjectArrayInputs, HostArray,
                                  HostArray, HostArray, HostArray, HostArray, HostArray,
                                  HostArray]


@dataclass(frozen=True)
class SceneGroupMetadata:
    """Only inputs cross compilation/checkpoint boundaries; the rest is CPU metadata."""

    scene_indices: tuple[int, ...]
    object_offsets: tuple[int, ...]
    references: tuple[tuple[str, ...], ...]
    crystals: tuple[CrystalActions | None, ...]


@dataclass(frozen=True)
class HostSceneGroup:
    inputs: HostSceneArrayInputs
    metadata: SceneGroupMetadata


def _indices(values: NDArray[np.generic], size: int, *, fill: int = 0) -> HostArray:
    result = np.full(size, fill, dtype=np.int32)
    result[:len(values)] = values
    return result


def _relation(sources: NDArray[np.generic], targets: NDArray[np.generic],
              entity_sentinel: int, *, coordinates: NDArray[np.generic] | None = None
              ) -> HostRelationInputs:
    unique, inverse, counts = np.unique(targets, return_inverse=True, return_counts=True)
    edges, owners = row_capacity(len(sources)), row_capacity(len(unique))
    if coordinates is None:
        values = _indices(sources, edges, fill=entity_sentinel)
    else:
        padded = np.zeros((edges, 2), dtype=np.float32)
        padded[:len(coordinates)] = coordinates
        values = padded
    return (values, _indices(inverse, edges), np.arange(edges) < len(sources),
            _indices(unique, owners, fill=entity_sentinel),
            _indices(counts, owners).astype(np.float32))


def prepare_subject_inputs(layout: PackedOwnerLayout, *, entity_capacity: int,
                           subject_capacity: int) -> HostSubjectArrayInputs:
    """Resolve unique owners and every CPU offset before tracing numerical work."""
    levels: list[HostLevelInputs] = []
    for level in layout.levels:
        rows = row_capacity(len(level.indices))
        children: list[HostEdgeInputs] = []
        for indices, owners in zip(level.child_indices, level.child_owners, strict=True):
            edges = row_capacity(len(indices))
            children.append((_indices(indices, edges, fill=entity_capacity),
                             _indices(owners, edges),
                             np.arange(edges) < len(indices)))
        counts = np.zeros((rows, len(ATTACHMENT_TYPES)), dtype=np.float32)
        counts[:len(level.indices)] = level.counts
        levels.append((_indices(level.indices, rows, fill=entity_capacity),
                       tuple(children), counts))
    empty_rows = row_capacity(0)
    empty_level: HostLevelInputs = (
        np.full((empty_rows,), entity_capacity, dtype=np.int32),
        tuple((np.full((empty_rows,), entity_capacity, dtype=np.int32),
               np.zeros((empty_rows,), dtype=np.int32), np.zeros((empty_rows,), dtype=np.bool_))
              for _ in ATTACHMENT_TYPES),
        np.zeros((empty_rows, len(ATTACHMENT_TYPES)), dtype=np.float32))
    levels.extend([empty_level] * (capacity(len(levels)) - len(levels)))
    relation = layout.subject_relations
    candidates = np.zeros(entity_capacity + 1, dtype=np.int32)
    candidates[relation.candidate_indices] = 1
    content = tuple(_relation(sources, targets, entity_capacity) for sources, targets in zip(
        relation.content_sources, relation.content_targets, strict=True))
    maps = _relation(relation.map_sources, relation.map_sources, entity_capacity,
                     coordinates=relation.map_coordinates)
    count = len(layout.main_indices)
    return (tuple(levels), candidates, content, maps,
            _indices(layout.main_indices, subject_capacity + 1, fill=entity_capacity),
            np.arange(subject_capacity + 1) < count)


def prepare_scene_group(scenes: Sequence[ArraySceneInput], packed: PackedOwnerLayout,
                        vocabulary: Vocabulary, scene_indices: Sequence[int]
                        ) -> HostSceneGroup:
    entity_capacity = capacity(int(packed.entity_offsets[-1]))
    subject_capacity = capacity(int(packed.subject_offsets[-1]))
    scene_capacity = capacity(len(scenes))
    largest = capacity(int(np.max(np.diff(packed.subject_offsets))))
    block_ids = _indices(packed.block_ids, subject_capacity + 1)
    states = np.zeros((scene_capacity, len(scenes[0].block_states)), dtype=np.int32)
    types = np.zeros(scene_capacity, dtype=np.int32)
    contexts = np.full(scene_capacity, subject_capacity, dtype=np.int32)
    query_indices = np.full((scene_capacity, largest), subject_capacity, dtype=np.int32)
    query_valid = np.zeros((scene_capacity, largest), dtype=np.bool_)
    for row, (scene, start, stop) in enumerate(zip(
        scenes, packed.subject_offsets[:-1], packed.subject_offsets[1:], strict=True,
    )):
        states[row] = scene.block_states
        types[row] = SCENE_TYPES.index(scene.scene_type)
        contexts[row] = packed.context_indices[row]
        count = int(stop - start)
        query_indices[row, :count] = np.arange(start, stop)
        query_valid[row, :count] = True
    inputs: HostSceneArrayInputs = (
        prepare_fields_many(scenes, vocabulary, entity_capacity=entity_capacity),
        prepare_subject_inputs(packed, entity_capacity=entity_capacity,
                               subject_capacity=subject_capacity),
        block_ids, states, types, contexts,
        np.arange(scene_capacity) < len(scenes), query_indices,
        query_valid)
    return HostSceneGroup(inputs, SceneGroupMetadata(tuple(scene_indices),
                              tuple(int(value) for value in packed.subject_offsets),
                              packed.references,
                              tuple(crystal_actions(scene, vocabulary) for scene in scenes)))

def prepare_scene_groups( scenes: Sequence[SceneInput | ArraySceneInput],
                 required_refs: Sequence[Collection[str]], vocabulary: Vocabulary, *, max_scenes: int = 32,
                 entity_slots: int = 8192) -> tuple[HostSceneGroup, ...]:
    """Validate and bucket CPU transport/layouts before numerical execution."""
    if len(scenes) != len(required_refs):
        raise ValueError('Scene batch/reference size mismatch')
    if max_scenes < 1 or entity_slots < 1:
        raise ValueError('Scene batch budgets must be positive')
    arrays = [scene if isinstance(scene, ArraySceneInput) else
              ArraySceneInput.from_scene(scene, vocabulary) for scene in scenes]
    layouts = [prepare_owner_layout(scene, vocabulary, referenced_refs=refs)
               for scene, refs in zip(arrays, required_refs, strict=True)]
    counts = [layout.interaction_count for layout in layouts]
    order = sorted(range(len(arrays)), key=lambda index: counts[index])
    result = []
    offset = 0
    while offset < len(order):
        batch = [order[offset]]
        offset += 1
        while (offset < len(order) and len(batch) < max_scenes
               and (len(batch) + 1) * counts[order[offset]] <= entity_slots):
            batch.append(order[offset])
            offset += 1
        selected = [arrays[index] for index in batch]
        packed = pack_owner_layouts([layouts[index] for index in batch])
        result.append(prepare_scene_group(selected, packed, vocabulary, batch))
    return tuple(result)

