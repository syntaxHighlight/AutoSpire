"""Bucketed numerical Scene inputs; references and wrapping stay outside graphs."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from encoding.arrays import ArraySceneInput
from encoding.mlx_field_inputs import FieldArrayInputs, capacity, prepare_fields_many, row_capacity
from encoding.owner_layout import ATTACHMENT_TYPES
from encoding.packed_layout import PackedOwnerLayout
from encoding.scene_input import SCENE_TYPES
from encoding.vocabulary import Vocabulary
from policy.mlx_crystal import CrystalActions, crystal_actions

EdgeInputs: TypeAlias = tuple[mx.array, mx.array, mx.array]
LevelInputs: TypeAlias = tuple[mx.array, tuple[EdgeInputs, ...], mx.array]
# Edge source, edge destination in a compact owner table, edge mask, raw owner,
# owner count. Counts also mask padded owner rows.
RelationInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array]
SubjectArrayInputs: TypeAlias = tuple[tuple[LevelInputs, ...], mx.array,
                                    tuple[RelationInputs, ...], RelationInputs,
                                    mx.array, mx.array]
SceneArrayInputs: TypeAlias = tuple[FieldArrayInputs, SubjectArrayInputs, mx.array,
                                  mx.array, mx.array, mx.array, mx.array, mx.array,
                                  mx.array]
SceneArrayOutputs: TypeAlias = tuple[mx.array, mx.array]


@dataclass(frozen=True)
class PreparedSceneGroup:
    """Only inputs cross compilation/checkpoint boundaries; the rest is CPU metadata."""

    inputs: SceneArrayInputs
    scene_indices: tuple[int, ...]
    object_offsets: tuple[int, ...]
    references: tuple[tuple[str, ...], ...]
    crystals: tuple[CrystalActions | None, ...]


def _indices(values: NDArray[np.generic], size: int, *, fill: int = 0) -> mx.array:
    result = np.full(size, fill, dtype=np.int32)
    result[:len(values)] = values
    return mx.array(result)


def _relation(sources: NDArray[np.generic], targets: NDArray[np.generic],
              entity_sentinel: int, *, coordinates: NDArray[np.generic] | None = None
              ) -> RelationInputs:
    unique, inverse, counts = np.unique(targets, return_inverse=True, return_counts=True)
    edges, owners = row_capacity(len(sources)), row_capacity(len(unique))
    if coordinates is None:
        values = _indices(sources, edges, fill=entity_sentinel)
    else:
        padded = np.zeros((edges, 2), dtype=np.float32)
        padded[:len(coordinates)] = coordinates
        values = mx.array(padded)
    return (values, _indices(inverse, edges), mx.array(np.arange(edges) < len(sources)),
            _indices(unique, owners, fill=entity_sentinel),
            _indices(counts, owners).astype(mx.float32))


def prepare_subject_inputs(layout: PackedOwnerLayout, *, entity_capacity: int,
                           subject_capacity: int) -> SubjectArrayInputs:
    """Resolve unique owners and every CPU offset before tracing numerical work."""
    levels: list[LevelInputs] = []
    for level in layout.levels:
        rows = row_capacity(len(level.indices))
        children: list[EdgeInputs] = []
        for indices, owners in zip(level.child_indices, level.child_owners, strict=True):
            edges = row_capacity(len(indices))
            children.append((_indices(indices, edges, fill=entity_capacity),
                             _indices(owners, edges),
                             mx.array(np.arange(edges) < len(indices))))
        counts = np.zeros((rows, len(ATTACHMENT_TYPES)), dtype=np.float32)
        counts[:len(level.indices)] = level.counts
        levels.append((_indices(level.indices, rows, fill=entity_capacity),
                       tuple(children), mx.array(counts)))
    empty_rows = row_capacity(0)
    empty_level: LevelInputs = (
        mx.full((empty_rows,), entity_capacity, dtype=mx.int32),
        tuple((mx.full((empty_rows,), entity_capacity, dtype=mx.int32),
               mx.zeros((empty_rows,), dtype=mx.int32), mx.zeros((empty_rows,), dtype=mx.bool_))
              for _ in ATTACHMENT_TYPES),
        mx.zeros((empty_rows, len(ATTACHMENT_TYPES)), dtype=mx.float32))
    levels.extend([empty_level] * (capacity(len(levels)) - len(levels)))
    relation = layout.subject_relations
    candidates = np.zeros(entity_capacity + 1, dtype=np.int32)
    candidates[relation.candidate_indices] = 1
    content = tuple(_relation(sources, targets, entity_capacity) for sources, targets in zip(
        relation.content_sources, relation.content_targets, strict=True))
    maps = _relation(relation.map_sources, relation.map_sources, entity_capacity,
                     coordinates=relation.map_coordinates)
    count = len(layout.main_indices)
    return (tuple(levels), mx.array(candidates), content, maps,
            _indices(layout.main_indices, subject_capacity + 1, fill=entity_capacity),
            mx.array(np.arange(subject_capacity + 1) < count))


def prepare_scene_group(scenes: Sequence[ArraySceneInput], packed: PackedOwnerLayout,
                        vocabulary: Vocabulary, scene_indices: Sequence[int]
                        ) -> PreparedSceneGroup:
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
    inputs: SceneArrayInputs = (
        prepare_fields_many(scenes, vocabulary, entity_capacity=entity_capacity),
        prepare_subject_inputs(packed, entity_capacity=entity_capacity,
                               subject_capacity=subject_capacity),
        block_ids, mx.array(states), mx.array(types), mx.array(contexts),
        mx.array(np.arange(scene_capacity) < len(scenes)), mx.array(query_indices),
        mx.array(query_valid))
    return PreparedSceneGroup(inputs, tuple(scene_indices),
                              tuple(int(value) for value in packed.subject_offsets),
                              packed.references,
                              tuple(crystal_actions(scene, vocabulary) for scene in scenes))
