"""Standalone exact arrays preserve features, output routing and learned gradients."""

import json
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from encoding.arrays import (
    DECIMAL_BASE,
    ArrayDecimal,
    ArrayGroup,
    ArrayNumber,
    ArraySceneInput,
    batch_arrays,
)
from encoding.prepared import PreparedSceneInput, batch_prepared
from encoding.scene_encoder import SceneInputEncoder, SceneVectors
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput, SceneInputAdapter
from encoding.tensors import EntityBatch, Vocabulary, collate
from game.numbers import DecimalCodec, NumberCodec, decimal_components
from game.observation import Number, Observation, ObservationAdapter, ProtocolError, Relation
from game.wire import Availability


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


def assert_batches_equal(actual: EntityBatch, expected: EntityBatch) -> None:
    assert actual.references == expected.references
    assert actual.vocabulary_fingerprint == expected.vocabulary_fingerprint
    assert actual.groups.keys() == expected.groups.keys()
    torch.testing.assert_close(actual.mask, expected.mask, rtol=0, atol=0)
    torch.testing.assert_close(actual.relations, expected.relations, rtol=0, atol=0)
    for kind, group in actual.groups.items():
        other = expected.groups[kind]
        torch.testing.assert_close(group.locations, other.locations, rtol=0, atol=0)
        torch.testing.assert_close(group.categories, other.categories, rtol=0, atol=0)
        assert group.numbers.keys() == other.numbers.keys()
        for field, number in group.numbers.items():
            reference = other.numbers[field]
            assert type(number) is type(reference)
            for component in fields(number):
                torch.testing.assert_close(getattr(number, component.name),
                                           getattr(reference, component.name), rtol=0, atol=0)


def assert_vectors_equal(actual: SceneVectors, expected: SceneVectors, *,
                         padded: bool = False) -> None:
    assert actual.references == expected.references
    assert actual.map_references == expected.map_references
    assert actual.attachment_references == expected.attachment_references
    assert actual.block_kinds == expected.block_kinds
    for name in ('records', 'mask', 'maps', 'map_mask', 'attachments', 'block_headers', 'summaries'):
        # Different padding lengths select different SDPA reduction shapes.
        # Identical layouts still require exact equality.
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name),
                                   rtol=3e-5 if padded else 0, atol=3e-6 if padded else 0)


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
    assert_batches_equal(batch_arrays([direct], vocabulary), batch_arrays([converted], vocabulary))
    tensors = [direct.relations, direct.block_states, direct.block_ids, direct.record_indices,
               direct.map_indices, direct.attachment_indices]
    for group in direct.groups.values():
        tensors.extend((group.locations, group.categories))
        for number in group.numbers.values():
            tensors.extend(getattr(number, component.name) for component in fields(number))
            assert number.status.dtype == torch.uint8
            if isinstance(number, ArrayNumber):
                assert number.values.dtype == torch.int32
    assert all(tensor.device.type == 'cpu' and tensor.is_contiguous() for tensor in tensors)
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
    originals = [entity.numbers['amount'] for entity in scene.all_entities
                 if entity.entity_type == 'attribute']
    for i, original in enumerate(originals):
        coefficient, sign, scale = decimal_components(0 if original.value is None else original.value)
        assert column.coefficient[i].tolist() == [coefficient % DECIMAL_BASE,
                                                  coefficient // DECIMAL_BASE]
        assert column.sign[i].item() == sign
        assert column.scale[i].item() == scale


@pytest.mark.parametrize('names', [('map',), ('card-selection',),
                                  ('combat-extended', 'map', 'card-selection')])
def test_array_features_equal_raw_and_prepared_features(names: tuple[str, ...]) -> None:
    observations = [observation(name) for name in names] + [decimal_observation()]
    vocabulary = Vocabulary.from_observations(observations)
    scenes = [SceneInputAdapter().encode(obs) for obs in observations]
    arrays = [ArraySceneInput.from_scene(scene, vocabulary) for scene in scenes]
    actual = batch_arrays(arrays, vocabulary)
    assert_batches_equal(actual, collate([scene.to_observation() for scene in scenes], vocabulary))
    assert_batches_equal(actual, batch_prepared(
        [PreparedSceneInput.from_scene(scene, vocabulary) for scene in scenes], vocabulary))


def loss(vectors: SceneVectors) -> Tensor:
    return sum((tensor[..., 0].square().sum() for tensor in (
        vectors.records, vectors.maps, vectors.attachments, vectors.block_headers, vectors.summaries,
    )), start=vectors.summaries.new_zeros(()))


@pytest.mark.parametrize('padded', [False, True])
@pytest.mark.parametrize('names', [('map',), ('card-selection',), ('decimal',),
                                  ('map', 'decimal', 'card-selection')])
def test_forward_arrays_outputs_and_all_parameter_gradients_match_without_reconstruction(
    names: tuple[str, ...], padded: bool,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(73)
    observations = [decimal_observation() if name == 'decimal' else observation(name)
                    for name in names]
    vocabulary = Vocabulary.from_observations(observations)
    scenes = [SceneInputAdapter().encode(obs) for obs in observations]
    arrays = [ArraySceneInput.from_scene(scene, vocabulary) for scene in scenes]
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, layers=2, loops=2, summary_tokens=2)
    expected = model(scenes)
    torch.autograd.backward(loss(expected))
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    with (
        patch.object(SceneInput, 'to_dict', side_effect=AssertionError('scene JSON')),
        patch.object(SceneInput, 'from_dict', side_effect=AssertionError('scene rebuild')),
        patch.object(SceneInput, 'to_observation', side_effect=AssertionError('observation rebuild')),
        patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')),
        patch.object(Observation, 'validate', side_effect=AssertionError('observation validation')),
        patch('encoding.arrays.decimal_components', side_effect=AssertionError('decimal conversion')),
        patch.object(NumberCodec, 'pack', side_effect=AssertionError('integer objects')),
        patch.object(DecimalCodec, 'pack', side_effect=AssertionError('decimal objects')),
    ):
        width = max(len(item.references) for item in arrays) + 7 if padded else None
        actual = model.forward_arrays(arrays, padded_entities=width)
        torch.autograd.backward(loss(actual))
    assert_vectors_equal(actual, expected, padded=padded)
    assert {name for name, parameter in model.named_parameters()
            if parameter.grad is not None} == gradients.keys()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, gradients[name],
                                       rtol=3e-5 if padded else 0, atol=3e-6 if padded else 0)
    model.eval()
    with torch.no_grad():
        assert_vectors_equal(model.forward_arrays(arrays), model(scenes))


def test_empty_groups_and_map_owned_attachments_keep_output_routing() -> None:
    obs = observation('map')
    attribute = next(entity for entity in observation('combat-extended').entities
                     if entity.entity_type == 'attribute')
    node = next(entity for entity in obs.entities if entity.entity_type == 'map_node')
    obs = replace(obs, entities=(*obs.entities, attribute),
                  relations=(*obs.relations, Relation(attribute.ref, 'attribute_of', node.ref)))
    scene = SceneInputAdapter().encode(obs)
    vocabulary = Vocabulary.from_observations([obs])
    item = ArraySceneInput.from_scene(scene, vocabulary)
    # Empty explicit groups can be materialized by an archive reader. Omitted
    # groups and explicit zero-row groups must produce identical vectors.
    empty = ArrayGroup(torch.empty(0, dtype=torch.int64), torch.empty((0, 1), dtype=torch.int64), {})
    item = replace(item, groups={**item.groups, 'terminal': empty})
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    assert_vectors_equal(model.forward_arrays([item]), model([scene]))
    attribute_index = item.references.index(attribute.ref)
    assert attribute_index not in item.attachment_indices.tolist()
    assert item.block_ids[attribute_index].item() == len(BLOCK_ORDER)
    assert tuple(item.references[i] for i in item.map_indices.tolist()) == tuple(
        root.entity.ref for root in scene.map_block.records)


def test_empty_relations_numeric_and_zero_category_groups() -> None:
    obs = observation('map')
    obs = replace(obs, entities=tuple(entity for entity in obs.entities if entity.entity_type
                                     not in {'attribute', 'power', 'card_effect', 'intent'}),
                  relations=())
    scene = SceneInputAdapter().encode(obs)
    vocabulary = Vocabulary.from_observations([obs])
    item = ArraySceneInput.from_scene(scene, vocabulary)
    empty = ArrayGroup(torch.empty(0, dtype=torch.int64), torch.empty((0, 0), dtype=torch.int64),
                       {'size': ArrayNumber(torch.empty(0, dtype=torch.int32),
                                            torch.empty(0, dtype=torch.uint8))})
    item = replace(item, groups={**item.groups, 'bundle': empty})
    batch = batch_arrays([item], vocabulary)
    assert batch.relations.shape == (0, 4)
    assert 'bundle' not in batch.groups
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    assert_vectors_equal(model.forward_arrays([item]), model([scene]))


def test_all_optional_outputs_and_decimal_groups_can_be_empty() -> None:
    obs = observation('map')
    obs = replace(obs, entities=tuple(entity for entity in obs.entities
                                     if entity.entity_type in {'context', 'player'}), relations=())
    scene = SceneInputAdapter().encode(obs)
    vocabulary = Vocabulary.from_observations([obs])
    item = ArraySceneInput.from_scene(scene, vocabulary)
    empty = ArrayGroup(
        torch.empty(0, dtype=torch.int64), torch.empty((0, 3), dtype=torch.int64),
        {'amount': ArrayDecimal(torch.empty((0, 2), dtype=torch.int64),
                                torch.empty(0, dtype=torch.uint8),
                                torch.empty(0, dtype=torch.uint8),
                                torch.empty(0, dtype=torch.uint8))},
    )
    item = replace(item, groups={**item.groups, 'power': empty})
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    expected = model([scene])
    torch.autograd.backward(loss(expected))
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    actual = model.forward_arrays([item])
    assert_vectors_equal(actual, expected)
    assert actual.maps.shape == actual.attachments.shape == (1, 0, 16)
    assert actual.map_mask.shape == (1, 0)
    assert actual.map_references == actual.attachment_references == ((),)
    torch.autograd.backward(loss(actual))
    assert model.summary_queries.grad is not None
    assert {name for name, parameter in model.named_parameters()
            if parameter.grad is not None} == gradients.keys()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_array_input_vocabulary_and_resource_boundaries() -> None:
    obs = observation('map')
    vocabulary = Vocabulary.from_observations([obs])
    scene = SceneInputAdapter().encode(obs)
    item = ArraySceneInput.from_scene(scene, vocabulary)
    with pytest.raises(ProtocolError, match='empty array'):
        batch_arrays([], vocabulary)
    with pytest.raises(ProtocolError, match='empty array'):
        SceneInputEncoder(vocabulary).forward_arrays([])
    with pytest.raises(ProtocolError, match='resource limit'):
        ArraySceneInput.from_scene(scene, vocabulary, max_entities=1)
    with pytest.raises(ProtocolError, match='resource limit'):
        SceneInputEncoder(vocabulary, max_entities=1).forward_arrays([item])
    with pytest.raises(ProtocolError, match='vocabulary fingerprint mismatch'):
        batch_arrays([replace(item, vocabulary_fingerprint='0' * 64)], vocabulary)
    with pytest.raises(ProtocolError, match='version mismatch'):
        ArraySceneInput.from_scene(replace(scene, protocol='different'), vocabulary)


def test_learning_batches_transfer_only_consumed_numeric_columns() -> None:
    obs = decimal_observation()
    vocabulary = Vocabulary.from_observations([obs])
    scene = SceneInputAdapter().encode(obs)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    prepared = PreparedSceneInput.from_scene(scene, vocabulary)
    for batch in (collate([obs], vocabulary), batch_prepared([prepared], vocabulary),
                  batch_arrays([arrays], vocabulary)):
        moved = batch.to('meta')
        for group in moved.groups.values():
            for name, number in group.numbers.items():
                expected = {'status', 'quantity'}
                if name != 'amount':
                    expected.add('values')
                assert {field.name for field in fields(number)} == expected
        # Every byte in the transferred dtype pools belongs to an exposed,
        # consumed column; hidden legacy digits must not retain pooled storage.
        tensors = [moved.mask, moved.relations]
        for group in moved.groups.values():
            tensors.extend((group.locations, group.categories))
            tensors.extend(getattr(number, field.name)
                           for number in group.numbers.values() for field in fields(number))
        for dtype in {tensor.dtype for tensor in tensors}:
            columns = [tensor for tensor in tensors if tensor.dtype == dtype]
            expected_bytes = sum(tensor.numel() * tensor.element_size() for tensor in columns)
            assert all(tensor.untyped_storage().nbytes() == expected_bytes for tensor in columns)
