"""Packed CPU routes preserve scene boundaries and ownership depth without padding."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.packed_layout import pack_owner_layouts
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import Observation, ObservationAdapter, ProtocolError, Relation
from tests.encoding.test_array_inputs import observation


def content_observation(kind: str) -> Observation:
    name = 'noncombat' if kind == 'offered_by' else 'card-bundles'
    path = Path(__file__).parents[1] / f'fixtures/protocol/{name}.json'
    source: object = json.loads(path.read_text())
    assert isinstance(source, dict)
    steps = source.get('steps', [source])
    assert isinstance(steps, list)
    for step in steps:
        assert isinstance(step, dict)
        before = step['before']
        assert isinstance(before, dict)
        observed = ObservationAdapter(game_build='24724944', ascension=0).encode(before)
        if any(edge.kind == kind for edge in observed.relations):
            return observed
    raise AssertionError(f'missing content relation {kind}')


def test_offsets_and_global_routes_keep_repeated_references_in_separate_scenes() -> None:
    original = observation('combat-extended')
    parent = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    child = replace(parent, ref='nested-attribute')
    nested = replace(original, entities=(*original.entities, child), relations=(
        *original.relations, Relation(child.ref, 'attribute_of', parent.ref)))
    content = [content_observation(kind) for kind in ('offered_by', 'member_of')]
    observed = [original, nested, observation('map'), observation('crystal-sphere'), *content]
    vocabulary = Vocabulary.from_observations(observed)
    arrays = [ArraySceneInput.from_scene(SceneInputAdapter().encode(item), vocabulary)
              for item in observed]
    layouts = [prepare_owner_layout(item, vocabulary) for item in arrays]
    packed = pack_owner_layouts(layouts)
    assert packed.entity_offsets.tolist() == [0, *np.cumsum([len(item.references) for item in arrays])]
    assert len(packed.main_indices) == sum(item.interaction_count for item in layouts)
    for index, (array, layout) in enumerate(zip(arrays, layouts, strict=True)):
        start, stop = packed.subject_offsets[index:index + 2]
        raw = packed.main_indices[start:stop] - packed.entity_offsets[index]
        assert tuple(array.references[item] for item in raw) == packed.references[index]
        assert packed.references[index] == (*layout.record_references, *layout.map_references)
        assert packed.scene_ids[start:stop].tolist() == [index] * layout.interaction_count
        assert packed.block_ids[packed.context_indices[index]] == 0
        for depth, local_level in enumerate(reversed(layout.levels)):
            global_level = packed.levels[-depth - 1]
            for child_kind, children in enumerate(local_level.child_indices):
                for child_index, local_child in enumerate(children):
                    global_child = local_child + packed.entity_offsets[index]
                    position = global_level.child_indices[child_kind].tolist().index(global_child)
                    owner_row = global_level.child_owners[child_kind][position]
                    expected = local_level.indices[local_level.child_owners[child_kind][child_index]]
                    assert global_level.indices[owner_row] == expected + packed.entity_offsets[index]
    # Even though reference names overlap, every relation remains in its source segment.
    relations = packed.subject_relations
    for sources, targets in zip(relations.content_sources, relations.content_targets, strict=True):
        np.testing.assert_array_equal(np.searchsorted(packed.entity_offsets[1:], sources, side='right'),
                                      np.searchsorted(packed.entity_offsets[1:], targets, side='right'))


def test_empty_packed_layout_has_well_shaped_empty_segments() -> None:
    packed = pack_owner_layouts([])
    assert packed.entity_offsets.tolist() == packed.subject_offsets.tolist() == [0]
    assert packed.references == ()
    assert packed.levels == ()
    assert packed.main_indices.shape == packed.scene_ids.shape == (0,)
    assert packed.subject_relations.map_coordinates.shape == (0, 2)
    assert all(len(items) == 0 for items in packed.subject_relations.content_sources)


def test_context_block_validation_remains_at_the_packing_boundary() -> None:
    source = observation('map')
    vocabulary = Vocabulary.from_observations([source])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary)
    malformed = replace(layout, block_ids=np.ones_like(layout.block_ids))
    with pytest.raises(ProtocolError, match='exactly one explicit context'):
        pack_owner_layouts([malformed])
