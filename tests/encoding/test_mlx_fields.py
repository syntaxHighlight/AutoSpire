"""Observable field preservation at the MLX entity encoder boundary."""

from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import Vocabulary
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
