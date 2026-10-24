"""Map updates share the normal Scene encoding and keep legal destinations addressable."""

import importlib.util
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from encoding.array_kernels import data_jit_mode
from encoding.arrays import ArrayDecimal, ArrayNumber, ArraySceneInput
from encoding.map_input import cache_map_input, prepare_cached_map_input, scene_map_input
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInputAdapter
from encoding.tensors import EntityEncoder, Vocabulary, collate
from game.observation import Entity, Number, Observation, ObservationAdapter, Relation
from game.wire import Availability


def map_observation() -> Observation:
    data = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    return ObservationAdapter(game_build='24724944', ascension=0).encode(data['before'])


def test_repeated_map_keeps_current_and_legal_destinations_in_the_scene() -> None:
    observation = map_observation()
    current = 'map:0:2:0'
    destination = 'map:0:3:0'
    observation = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'current': Number(
            int(entity.ref == current), Availability.KNOWN)})
        if entity.entity_type == 'map_node' else entity for entity in observation.entities))
    vocabulary = Vocabulary.from_observations([observation])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
    first, version = scene_map_input(arrays, vocabulary, None, required_refs=(destination,))
    repeated, next_version = scene_map_input(arrays, vocabulary, version,
                                            required_refs=(destination,))
    assert version is not None and next_version == version
    assert len(first.map_indices) > 2
    assert tuple(repeated.references[i] for i in repeated.map_indices.tolist()) == (
        current, destination)
    assert repeated.block_states[len(BLOCK_ORDER)].item() == list(BlockStatus).index(
        BlockStatus.NO_UPDATE)
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    vectors = model.forward_arrays([first, repeated])
    assert vectors.map_references[1] == (current, destination)
    assert torch.isfinite(vectors.summaries).all()


def test_static_updates_and_act_changes_repeat_map_but_dynamic_changes_and_refs_do_not() -> None:
    observation = map_observation()
    vocabulary = Vocabulary.from_observations([observation])

    def arrays(source: Observation) -> ArraySceneInput:
        return ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)

    first, version = scene_map_input(arrays(observation), vocabulary, None)
    names = {entity.ref: f'renamed-{i}' for i, entity in enumerate(observation.entities)}
    renamed = replace(observation, entities=tuple(
        replace(entity, ref=names[entity.ref], numbers={
            **entity.numbers, **({'visited': Number(1, Availability.KNOWN)}
                                if entity.entity_type == 'map_node' else {})})
        for entity in observation.entities), relations=tuple(
            Relation(names[edge.source], edge.kind, names[edge.target])
            for edge in observation.relations))
    repeated, unchanged = scene_map_input(arrays(renamed), vocabulary, version)
    assert unchanged == version and len(repeated.map_indices) == 1
    node = next(entity for entity in observation.entities if entity.entity_type == 'map_node')
    unknown_position = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'row': Number(None, Availability.UNKNOWN)})
        if entity.ref == node.ref else entity for entity in observation.entities))
    changed, new_version = scene_map_input(arrays(unknown_position), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)
    next_act = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(2, Availability.KNOWN)})
        if entity.entity_type == 'context' else entity for entity in observation.entities))
    changed, new_version = scene_map_input(arrays(next_act), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)
    edge_changed = replace(observation, relations=observation.relations[:-1])
    changed, new_version = scene_map_input(arrays(edge_changed), vocabulary, version)
    assert new_version != version and len(changed.map_indices) == len(first.map_indices)


def test_map_coordinates_include_act_and_unknown_position_is_not_zero() -> None:
    observation = map_observation()
    next_act = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(2, Availability.KNOWN)})
        if entity.entity_type == 'context' else entity for entity in observation.entities))
    unknown = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'row': Number(None, Availability.UNKNOWN)})
        if entity.entity_type == 'map_node' else entity for entity in observation.entities))
    vocabulary = Vocabulary.from_observations([observation])
    encoder = EntityEncoder(vocabulary, dimension=16)
    vectors = encoder(collate([observation, next_act, unknown], vocabulary))
    node = next(i for i, entity in enumerate(observation.entities)
                if entity.entity_type == 'map_node')
    assert not torch.allclose(vectors[0, node], vectors[1, node])
    assert not torch.allclose(vectors[0, node], vectors[2, node])


def test_invisible_map_is_distinct_and_local_subtrees_keep_exact_relations() -> None:
    observation = map_observation()
    destination = 'map:0:3:0'
    detail = Entity('map-detail', 'attribute', {'kind': 'terrain', 'source': 'visible'},
                    {'amount': Number(2)})
    observation = replace(observation, entities=(*observation.entities, detail),
                          relations=(*observation.relations,
                                     Relation(detail.ref, 'attribute_of', destination)))
    invisible = replace(observation, entities=tuple(
        entity for entity in observation.entities if entity.entity_type in {'context', 'player'}),
        relations=())
    vocabulary = Vocabulary.from_observations([observation])

    def arrays(source: Observation) -> ArraySceneInput:
        return ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)

    full, version = scene_map_input(arrays(observation), vocabulary, None)
    unseen, retained_version = scene_map_input(arrays(invisible), vocabulary, version)
    assert retained_version == version
    assert unseen.block_states[len(BLOCK_ORDER)].item() == list(BlockStatus).index(BlockStatus.UNKNOWN)
    local, same_version = scene_map_input(full, vocabulary, version, required_refs=(destination,))
    assert same_version == version and detail.ref in local.references
    edges = [(local.references[source], vocabulary.relations[kind], local.references[target])
             for source, kind, target in local.relations.tolist()]
    assert (detail.ref, 'attribute_of', destination) in edges
    assert all(source in local.references and target in local.references for source, _, target in edges)
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    vectors = model.forward_arrays([unseen, local])
    assert vectors.map_references[0] == ()
    assert destination in vectors.map_references[1]


def _assert_array_scene(actual: ArraySceneInput, expected: ArraySceneInput) -> None:
    assert actual.references == expected.references
    assert actual.vocabulary_fingerprint == expected.vocabulary_fingerprint
    assert actual.scene_type == expected.scene_type
    for field in ('relations', 'block_states', 'block_ids', 'record_indices',
                  'map_indices', 'attachment_indices'):
        assert torch.equal(getattr(actual, field), getattr(expected, field))
    assert actual.groups.keys() == expected.groups.keys()
    for kind, group in actual.groups.items():
        reference = expected.groups[kind]
        assert torch.equal(group.locations, reference.locations)
        assert torch.equal(group.categories, reference.categories)
        assert group.numbers.keys() == reference.numbers.keys()
        for field, number in group.numbers.items():
            original = reference.numbers[field]
            assert torch.equal(number.status, original.status)
            if isinstance(number, ArrayNumber):
                assert isinstance(original, ArrayNumber)
                assert torch.equal(number.values, original.values)
            else:
                assert isinstance(original, ArrayDecimal)
                assert torch.equal(number.coefficient, original.coefficient)
                assert torch.equal(number.sign, original.sign)
                assert torch.equal(number.scale, original.scale)


@pytest.mark.parametrize('backend', [
    'off', pytest.param('numba', marks=pytest.mark.skipif(
        importlib.util.find_spec('numba') is None, reason='optional Numba extra absent')),
])
def test_cached_map_layouts_follow_actual_history_without_rebuilding(backend: str) -> None:
    observation = map_observation()
    modified = replace(observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(2, Availability.KNOWN)})
        if entity.entity_type == 'context' else entity for entity in observation.entities))
    invisible = replace(observation, entities=tuple(
        entity for entity in observation.entities if entity.entity_type in {'context', 'player'}),
        relations=())
    vocabulary = Vocabulary.from_observations([observation])
    sources = [ArraySceneInput.from_scene(SceneInputAdapter().encode(source), vocabulary)
               for source in (observation, modified, invisible)]
    with data_jit_mode(backend):
        cached = [cache_map_input(source, vocabulary, required_refs=('map:0:3:0',))
                  for source in sources]
    # Include new trace starts, repeats, an invisible map and a static act update.
    for order in ((0, 0, 2, 0, 1, 1, 0), (1, 0, 1), (0,), (2, 0)):
        previous = None
        for index in order:
            expected, version = scene_map_input(
                sources[index], vocabulary, previous, required_refs=('map:0:3:0',))
            with (patch('encoding.map_input.map_version', side_effect=AssertionError('rebuild')),
                  patch('encoding.map_input.map_selection', side_effect=AssertionError('prune'))):
                actual = prepare_cached_map_input(cached[index], previous)
            _assert_array_scene(actual.scene, expected)
            assert actual.version == version
            assert actual.source is sources[index]
            previous = version
    assert prepare_cached_map_input(cached[0], None).scene is sources[0]


def test_legal_map_attachment_keeps_its_root_and_exact_decimal_fields() -> None:
    observation = map_observation()
    destination = 'map:0:3:0'
    detail = Entity('legal-map-detail', 'attribute', {'kind': 'terrain', 'source': 'visible'},
                    {'amount': Number(Decimal('-7922816251426433759354395033.5'))})
    observation = replace(observation, entities=(*observation.entities, detail),
                          relations=(*observation.relations,
                                     Relation(detail.ref, 'attribute_of', destination)))
    vocabulary = Vocabulary.from_observations([observation])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
    cached = cache_map_input(arrays, vocabulary, required_refs=(detail.ref,))
    local = prepare_cached_map_input(cached, cached.version).scene
    assert destination in local.references and detail.ref in local.references
    field = local.groups['attribute'].numbers['amount']
    source = arrays.groups['attribute'].numbers['amount']
    assert isinstance(field, ArrayDecimal) and isinstance(source, ArrayDecimal)
    for name in ('coefficient', 'sign', 'scale', 'status'):
        assert torch.equal(getattr(field, name), getattr(source, name))
    assert local.groups['context'] is arrays.groups['context']
