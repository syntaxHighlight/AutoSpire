"""Exact NumPy transport preserves source columns and canonical output routing."""

import json
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from encoding.arrays import ArrayDecimal, ArrayNumber, ArraySceneInput
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput, SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import Number, Observation, ObservationAdapter, ProtocolError, Relation
from game.wire import Availability


def assert_scenes_equal(actual: ArraySceneInput, expected: ArraySceneInput) -> None:
    assert actual.references == expected.references
    assert actual.vocabulary_fingerprint == expected.vocabulary_fingerprint
    for name in ('relations', 'block_states', 'block_ids', 'record_indices',
                 'map_indices', 'attachment_indices'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.groups.keys() == expected.groups.keys()
    for kind, group in actual.groups.items():
        other = expected.groups[kind]
        np.testing.assert_array_equal(group.locations, other.locations)
        np.testing.assert_array_equal(group.categories, other.categories)
        for field, number in group.numbers.items():
            assert type(number) is type(other.numbers[field])
            for component in fields(number):
                np.testing.assert_array_equal(getattr(number, component.name),
                                              getattr(other.numbers[field], component.name))


def observation(name: str) -> Observation:
    data = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    return ObservationAdapter(game_build='24724944', ascension=0).encode(data['before'])


def decimal_observation() -> Observation:
    original = observation('combat-extended')
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    numbers = [
        Number(Decimal('-79228162514264337593543950335'), Availability.KNOWN),
        Number(Decimal('79228162514264337593543950335'), Availability.KNOWN),
        Number(Decimal('-0E-28'), Availability.KNOWN),
        Number(Decimal('1E-28'), Availability.KNOWN),
        Number(Decimal('-1234567890123456789.123456789'), Availability.KNOWN),
        Number(Decimal('1.2300'), Availability.KNOWN),
        Number(7, Availability.KNOWN),
        Number(None, Availability.UNKNOWN),
        Number(None, Availability.NOT_APPLICABLE),
    ]
    additions = tuple(replace(attribute, ref=f'exact-{i}', numbers={'amount': number})
                      for i, number in enumerate(numbers))
    # Nested ownership exercises canonical flattening, distinct from source order.
    edges = tuple(Relation(entity.ref, 'attribute_of',
                           additions[i - 1].ref if i else attribute.ref)
                  for i, entity in enumerate(additions))
    entities = tuple(
        replace(entity, numbers={**entity.numbers,
                                 'hp': Number(-(2**31), Availability.KNOWN),
                                 'max_hp': Number(2**31 - 1, Availability.KNOWN)})
        if entity.entity_type == 'player' else entity for entity in original.entities
    )
    return replace(original, entities=(*entities, *additions), relations=(*original.relations, *edges))


def test_constructors_preserve_exact_columns_and_layout_without_scene_hashes() -> None:
    obs = decimal_observation()
    scene = SceneInputAdapter().encode(obs)
    vocabulary = Vocabulary.from_observations([obs])
    prepared = PreparedSceneInput.from_scene(scene, vocabulary)
    with (
        patch.object(SceneInput, 'to_dict', side_effect=AssertionError('scene serialization')),
        patch.object(PreparedSceneInput, 'validate_scene', side_effect=AssertionError('revalidation')),
        patch.object(PreparedSceneInput, 'from_scene', side_effect=AssertionError('preparation')),
    ):
        direct = ArraySceneInput.from_scene(scene, vocabulary)
        converted = ArraySceneInput.from_prepared(scene, prepared)
    assert_scenes_equal(direct, converted)
    tensors = [direct.relations, direct.block_states, direct.block_ids, direct.record_indices,
               direct.map_indices, direct.attachment_indices]
    for group in direct.groups.values():
        tensors.extend((group.locations, group.categories))
        for number in group.numbers.values():
            tensors.extend(getattr(number, component.name) for component in fields(number))
            assert number.status.dtype == np.uint8
            if isinstance(number, ArrayNumber):
                assert number.values.dtype == np.int32
    assert all(isinstance(tensor, np.ndarray) and tensor.flags.c_contiguous for tensor in tensors)
    assert direct.scene_type == scene.scene_type
    assert direct.references == tuple(entity.ref for entity in scene.all_entities)
    assert tuple(direct.references[i] for i in direct.record_indices.tolist()) == tuple(
        root.entity.ref for root in scene.records)
    assert tuple(direct.references[i] for i in direct.attachment_indices.tolist()) == tuple(
        entity.ref for root in scene.records for entity in root.entities[1:])
    assert direct.map_indices.shape == (0,)
    assert direct.relations.shape[1] == 3
    assert direct.block_states.tolist() == [list(BlockStatus).index(scene.block(kind).status)
                                          for kind in (*BLOCK_ORDER, 'map_node')]
    column = direct.groups['attribute'].numbers['amount']
    assert isinstance(column, ArrayDecimal)
    expected = [
        ([337593543950335, 79228162514264], 0, 0),
        ([337593543950335, 79228162514264], 2, 0),
        ([0, 0], 1, 28), ([1, 0], 2, 28),
        ([456789123456789, 1234567890123], 0, 9),
        ([123, 0], 2, 2), ([7, 0], 2, 0), ([0, 0], 1, 0), ([0, 0], 1, 0),
    ]
    group_refs = [direct.references[index] for index in direct.groups['attribute'].locations]
    for index, (coefficient, sign, scale) in enumerate(expected):
        row = group_refs.index(f'exact-{index}')
        assert column.coefficient[row].tolist() == coefficient
        assert int(column.sign[row]) == sign
        assert int(column.scale[row]) == scale

@pytest.mark.parametrize('name', ['map', 'card-selection', 'combat-extended'])
def test_direct_and_prepared_source_columns_match(name: str) -> None:
    source = observation(name)
    vocabulary = Vocabulary.from_observations([source])
    scene = SceneInputAdapter().encode(source)
    direct = ArraySceneInput.from_scene(scene, vocabulary)
    prepared = PreparedSceneInput.from_scene(scene, vocabulary)
    assert_scenes_equal(direct, ArraySceneInput.from_prepared(scene, prepared))
    for kind, group in direct.groups.items():
        for row, location in enumerate(group.locations):
            entity = scene.all_entities[location]
            for field, number in group.numbers.items():
                original = entity.numbers[field]
                assert int(number.status[row]) == int(original.status)
                if isinstance(number, ArrayNumber):
                    assert int(number.values[row]) == (0 if original.value is None else original.value)


def test_map_owned_attachments_keep_canonical_output_routing() -> None:
    source = observation('map')
    attribute = next(entity for entity in observation('combat-extended').entities
                     if entity.entity_type == 'attribute')
    node = next(entity for entity in source.entities if entity.entity_type == 'map_node')
    source = replace(source, entities=(*source.entities, attribute),
                     relations=(*source.relations, Relation(attribute.ref, 'attribute_of', node.ref)))
    scene = SceneInputAdapter().encode(source)
    item = ArraySceneInput.from_scene(scene, Vocabulary.from_observations([source]))
    index = item.references.index(attribute.ref)
    assert index not in item.attachment_indices.tolist()
    assert int(item.block_ids[index]) == len(BLOCK_ORDER)
    assert tuple(item.references[i] for i in item.map_indices) == tuple(
        root.entity.ref for root in scene.map_block.records)


def test_optional_layouts_and_empty_relations_retain_shapes() -> None:
    source = observation('map')
    source = replace(source, entities=tuple(entity for entity in source.entities
                     if entity.entity_type in {'context', 'player'}), relations=())
    item = ArraySceneInput.from_scene(SceneInputAdapter().encode(source),
                                    Vocabulary.from_observations([source]))
    assert item.relations.shape == (0, 3)
    assert item.map_indices.shape == item.attachment_indices.shape == (0,)
    assert item.relations.dtype == np.int64
    assert item.map_indices.dtype == np.int64


def test_array_input_vocabulary_and_resource_boundaries() -> None:
    source = observation('map')
    vocabulary = Vocabulary.from_observations([source])
    scene = SceneInputAdapter().encode(source)
    with pytest.raises(ProtocolError, match='resource limit'):
        ArraySceneInput.from_scene(scene, vocabulary, max_entities=1)
    with pytest.raises(ProtocolError, match='version mismatch'):
        ArraySceneInput.from_scene(replace(scene, protocol='different'), vocabulary)
