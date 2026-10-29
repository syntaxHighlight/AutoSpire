"""Bucketed numerical Scene inputs; references and wrapping stay outside graphs."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import mlx.core as mx

from encoding.arrays import ArraySceneInput
from encoding.mlx_field_inputs import FieldArrayInputs, consume_arrays
from encoding.packed_layout import PackedOwnerLayout
from encoding.vocabulary import Vocabulary
from policy.host_scene_inputs import HostSceneArrayInputs, SceneGroupMetadata
from policy.host_scene_inputs import prepare_scene_group as prepare_host_scene_group
from policy.host_scene_inputs import prepare_subject_inputs as prepare_host_subject_inputs
from policy.mlx_crystal import CrystalActions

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


def prepare_subject_inputs(layout: PackedOwnerLayout, *, entity_capacity: int,
                           subject_capacity: int) -> SubjectArrayInputs:
    host = prepare_host_subject_inputs(layout, entity_capacity=entity_capacity,
                                       subject_capacity=subject_capacity)
    return cast(SubjectArrayInputs, consume_arrays(host))


def prepare_scene_group(scenes: Sequence[ArraySceneInput], packed: PackedOwnerLayout,
                        vocabulary: Vocabulary, scene_indices: Sequence[int]
                        ) -> PreparedSceneGroup:
    host = prepare_host_scene_group(scenes, packed, vocabulary, scene_indices)
    return consume_scene_group(host.inputs, host.metadata)


def consume_scene_group(inputs: HostSceneArrayInputs, metadata: SceneGroupMetadata
                        ) -> PreparedSceneGroup:
    return PreparedSceneGroup(cast(SceneArrayInputs, consume_arrays(inputs)), metadata.scene_indices,
                              metadata.object_offsets, metadata.references, metadata.crystals)
