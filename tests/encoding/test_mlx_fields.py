"""Observable field preservation at the MLX entity encoder boundary."""

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import LAYOUTS, Vocabulary
from game.observation import Entity, Number, Observation, ProtocolError
from game.wire import Availability


def _input() -> tuple[Vocabulary, Entity]:
    entity = Entity('enemy:0', 'enemy', {'kind': 'MONSTER.TEST'},
                    {name: Number(value) for name, value in
                     (('hp', 30), ('max_hp', 40), ('block', 0), ('position', 0))})
    observation = Observation('24724944', 'autospire-v1', (entity,), ())
    return Vocabulary.from_observations((observation,)), entity


def test_entity_encoding_ignores_reference_and_preserves_numeric_availability() -> None:
    vocab, entity = _input()
    model = EntityFieldEncoder(vocab, dimension=16)
    renamed = replace(entity, ref='unrelated-address')
    unknown = replace(entity, numbers={**entity.numbers,
                                      'hp': Number(None, Availability.UNKNOWN)})
    na = replace(entity, numbers={**entity.numbers,
                                 'hp': Number(None, Availability.NOT_APPLICABLE)})
    zero = replace(entity, numbers={**entity.numbers, 'hp': Number(0)})
    output = model((entity, renamed, unknown, na, zero))
    mx.eval(output)
    np.testing.assert_array_equal(np.array(output[0]), np.array(output[1]))
    for left, right in ((0, 2), (2, 3), (2, 4), (3, 4)):
        assert not np.allclose(np.array(output[left]), np.array(output[right]))
    reordered = model((zero, entity))
    np.testing.assert_allclose(np.array(reordered), np.array(output)[[4, 0]], atol=1e-6)


def test_unknown_fields_fail_closed_and_field_gradient_reaches_parameters() -> None:
    vocab, entity = _input()
    model = EntityFieldEncoder(vocab, dimension=16)
    with pytest.raises(ProtocolError, match='unknown category'):
        model((replace(entity, categories={'kind': 'MONSTER.UNSEEN'}),))
    with pytest.raises(ProtocolError, match='fields'):
        model((replace(entity, numbers={**entity.numbers, 'hidden': Number(1)}),))
    loss, grads = nn.value_and_grad(model, lambda m: mx.sum(m((entity,)) ** 2))(model)
    mx.eval(loss, grads)
    leaves = [value for _, value in tree_flatten(grads)]
    assert all(bool(mx.all(mx.isfinite(value))) for value in leaves)
    assert any(bool(mx.any(value != 0)) for value in leaves)


def test_archived_arrays_preserve_field_outputs_and_gradients() -> None:
    from encoding.arrays import ArraySceneInput
    from encoding.scene_input import SceneInputAdapter
    from game.observation import ObservationAdapter

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())
    sample = next(iter(raw['characters'].values()))
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(sample['before'])
    vocabulary = Vocabulary.from_observations((observation,))
    scene = SceneInputAdapter().encode(observation)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    model = EntityFieldEncoder(vocabulary, dimension=16)
    expected = model(scene.all_entities)
    actual = model.encode_arrays(arrays)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=2e-6, rtol=2e-6)
    _, direct = nn.value_and_grad(model, lambda m: mx.sum(m(scene.all_entities).square()))(model)
    _, archived = nn.value_and_grad(model, lambda m: mx.sum(m.encode_arrays(arrays).square()))(model)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(archived), strict=True):
        assert name == other
        np.testing.assert_allclose(np.array(left), np.array(right), rtol=2e-5, atol=2e-5)


def test_exact_decimal_rounding_matches_raw_and_archived_fields() -> None:
    from encoding.arrays import ArraySceneInput
    from encoding.scene_input import SceneInputAdapter
    from tests.encoding.test_array_inputs import decimal_observation

    observation = decimal_observation()
    entities = tuple(replace(entity, numbers={'amount': Number(Decimal('0.49902345240116119384765625'))})
                     if entity.entity_type == 'attribute' else entity for entity in observation.entities)
    observation = replace(observation, entities=entities)
    vocabulary = Vocabulary.from_observations((observation,))
    scene = SceneInputAdapter().encode(observation)
    model = EntityFieldEncoder(vocabulary, dimension=16)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    groups, _ = model.prepare_many([arrays])
    attributes = groups[tuple(LAYOUTS).index('attribute')]
    amounts = np.asarray(attributes[1])[np.asarray(attributes[-1]),
                                        LAYOUTS['attribute'].numbers.index('amount')]
    np.testing.assert_array_equal(amounts, np.float32(float(
        Decimal('0.49902345240116119384765625'))))
    # The exact transport rounding precedes shape-dependent native matrix kernels.
    np.testing.assert_allclose(np.asarray(model.encode_arrays(arrays)),
                               np.asarray(model(scene.all_entities)), atol=2e-6, rtol=2e-6)


def test_batched_archives_preserve_separate_act_context_and_field_gradients() -> None:
    from encoding.arrays import ArraySceneInput
    from encoding.scene_input import SceneInputAdapter
    from tests.encoding.test_array_inputs import observation

    first = observation('map')
    second = replace(first, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'act': Number(3)})
        if entity.entity_type == 'context' else entity for entity in first.entities))
    vocabulary = Vocabulary.from_observations((first, second))
    scenes = [SceneInputAdapter().encode(item) for item in (first, second)]
    arrays = [ArraySceneInput.from_scene(scene, vocabulary) for scene in scenes]
    model = EntityFieldEncoder(vocabulary, dimension=16)
    expected = [model(scene.all_entities) for scene in scenes]
    actual = model.encode_arrays_many(arrays)
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=2e-6, rtol=2e-6)
    _, direct = nn.value_and_grad(model, lambda m: sum((m(scene.all_entities).square().sum()
        for scene in scenes), mx.array(0.)))(model)
    _, batched = nn.value_and_grad(model, lambda m: sum((value.square().sum()
        for value in m.encode_arrays_many(arrays)), mx.array(0.)))(model)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(batched), strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=3e-5, rtol=3e-5)
