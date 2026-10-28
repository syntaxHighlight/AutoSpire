"""Vectorized public ownership and relation aggregation match the recursive reference."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from policy.mlx_subjects import SubjectEncoder
from tests.encoding.test_array_inputs import observation


@pytest.mark.parametrize('fixture', ['map', 'combat-extended', 'card-selection', 'crystal-sphere'])
def test_vectorized_ownership_preserves_outputs_and_all_parameter_gradients(fixture: str) -> None:
    observed = observation(fixture)
    vocabulary = Vocabulary.from_observations([observed])
    scene = SceneInputAdapter().encode(observed)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary)
    mx.random.seed(76)
    encoder = SubjectEncoder(16)
    fields = mx.random.normal((len(arrays.references), 16))
    expected, references = encoder(scene, fields, ())
    actual, routed = encoder.encode_layout(arrays, fields, layout)
    assert routed == references
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=2e-5, rtol=2e-5)
    _, direct = value_and_grad(encoder, lambda model: model(scene, fields, ())[0].square().sum())(encoder)
    _, vectorized = value_and_grad(encoder, lambda model: model.encode_layout(arrays, fields, layout)[0].square().sum())(encoder)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(vectorized), strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=4e-4, rtol=4e-5)
