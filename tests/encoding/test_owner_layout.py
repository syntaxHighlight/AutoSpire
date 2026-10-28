"""Framework-free ownership metadata preserves pointers and bottom-up hierarchy."""

from dataclasses import fields, replace

import numpy as np
import pytest

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import ATTACHMENT_TYPES, prepare_owner_layout
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError, Relation
from tests.encoding.test_array_inputs import observation


def test_nested_attachment_is_completed_before_its_immediate_owner() -> None:
    source = observation('combat-extended')
    parent = next(entity for entity in source.entities if entity.entity_type == 'attribute')
    child = replace(parent, ref='nested-attribute')
    source = replace(source, entities=(*source.entities, child), relations=(
        *source.relations, Relation(child.ref, 'attribute_of', parent.ref)))
    vocabulary = Vocabulary.from_observations([source])
    scene = SceneInputAdapter().encode(source)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary)
    assert layout.interaction_count == len(scene.records) + len(scene.map_block.records)
    assert layout.record_references == tuple(record.entity.ref for record in scene.records)
    child_index, parent_index = arrays.references.index(child.ref), arrays.references.index(parent.ref)
    completion_levels = {index: level for level, item in enumerate(layout.levels)
                         for index in item.indices.tolist()}
    assert completion_levels[child_index] < completion_levels[parent_index]
    parent_level = layout.levels[completion_levels[parent_index]]
    kind = ATTACHMENT_TYPES.index('attribute')
    assert child_index in parent_level.child_indices[kind].tolist()
    route = parent_level.child_indices[kind].tolist().index(child_index)
    owner_row = int(parent_level.child_owners[kind][route])
    assert int(parent_level.indices[owner_row]) == parent_index
    assert int(parent_level.counts[owner_row, kind]) == 1
    for item in layout.levels:
        assert item.indices.dtype == item.counts.dtype == np.int64
        assert item.applicable.dtype == np.bool_
    assert all(isinstance(getattr(layout, field.name), np.ndarray) for field in fields(layout)
               if field.name.endswith('_indices') or field.name in {'token_owners', 'block_ids'})


@pytest.mark.parametrize('reference', [True, False])
def test_direct_attachment_references_and_cross_edges_fail_at_layout_boundary(reference: bool) -> None:
    source = observation('combat-extended')
    attribute = next(entity for entity in source.entities if entity.entity_type == 'attribute')
    if not reference:
        source = replace(source, relations=(
            *source.relations, Relation(attribute.ref, 'owned_by', 'context')))
    vocabulary = Vocabulary.from_observations([source])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)
    with pytest.raises(ProtocolError, match='attachment'):
        prepare_owner_layout(arrays, vocabulary, referenced_refs=[attribute.ref] if reference else ())


def test_empty_attachment_layout_keeps_subjects_and_rejects_unknown_legal_refs() -> None:
    source = observation('map')
    source = replace(source, entities=tuple(entity for entity in source.entities
                     if entity.entity_type in {'context', 'player'}), relations=())
    vocabulary = Vocabulary.from_observations([source])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary)
    assert layout.interaction_count == 2
    assert layout.main_indices.tolist() == [0, 1]
    assert len(layout.levels) == 1
    assert layout.levels[0].counts.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
    assert layout.subject_relations.map_coordinates.shape == (0, 2)
    with pytest.raises(ProtocolError, match='legal action reference'):
        prepare_owner_layout(arrays, vocabulary, referenced_refs=['missing-target'])
