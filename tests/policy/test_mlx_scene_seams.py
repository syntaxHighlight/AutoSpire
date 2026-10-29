"""Scene diagnostics expose independent numerical compilation boundaries."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from encoding.mlx_field_inputs import FieldGroupInputs
from encoding.vocabulary import LAYOUTS
from policy.mlx_bounded import Tape, scene
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import configure_execution
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import QuerySceneEncoder
from policy.mlx_scene_inputs import SceneArrayInputs
from tests.policy.test_mlx_scene_packed import _assert_arrays, _inputs


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_scene_bounded_vjp_matches_direct_nested_attachment_and_padding(dtype: mx.Dtype) -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(715)
    encoder = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    configure_compute_layers(encoder, dtype)
    groups = encoder.prepare_many(arrays, refs)
    configure_execution(encoder, 'global')
    for group in groups:
        def objective(model: QuerySceneEncoder) -> mx.array:
            summary, objects = model.forward_prepared(group.inputs)
            return summary.astype(mx.float32).square().mean() + objects.astype(mx.float32).square().mean()

        expected_loss, expected_gradients = value_and_grad(encoder, objective)(encoder)
        tape = Tape(encoder)
        encoded = scene(tape, encoder, group.inputs)
        summaries, objects = tape.unpack(encoded)
        loss = tape.call(lambda summary, values:
            summary.astype(mx.float32).square().mean() + values.astype(mx.float32).square().mean(),
            summaries, objects)
        actual_gradients = tape.backward(loss)
        assert isinstance(loss.value, mx.array)
        _assert_arrays(loss.value, expected_loss, dtype)
        actual_parameters = dict(tree_flatten(actual_gradients))
        expected_parameters = dict(tree_flatten(expected_gradients))
        assert actual_parameters.keys() == expected_parameters.keys()
        for name, expected in expected_parameters.items():
            _assert_arrays(actual_parameters[name], expected, dtype, gradients=True)
        expected = encoder.forward_prepared(group.inputs)
        assert isinstance(encoded.value, tuple)
        for actual, reference in zip(encoded.value, expected, strict=True):
            assert isinstance(actual, mx.array)
            _assert_arrays(actual, reference, dtype)
        invalid = ~group.inputs[1][-1]
        assert isinstance(objects.value, mx.array)
        np.testing.assert_array_equal(np.asarray(objects.value.astype(mx.float32))[np.asarray(invalid)], 0)


def _pad_group(group: FieldGroupInputs, sentinel: int) -> FieldGroupInputs:
    categories, numbers, statuses, act_values, act_statuses, locations, valid = group

    def pad(value: mx.array, fill: int = 0) -> mx.array:
        return mx.pad(value, [(0, value.shape[0]), *[(0, 0)] * (value.ndim - 1)],
                      constant_values=fill)

    return (pad(categories), pad(numbers), pad(statuses), pad(act_values), pad(act_statuses),
            pad(locations, sentinel), pad(valid))


def _field_padding(inputs: SceneArrayInputs, kinds: tuple[str, ...]) -> SceneArrayInputs:
    (fields, subjects, blocks, statuses, types, contexts, valid, queries, query_valid) = inputs
    groups, field_valid = fields
    padded = tuple(_pad_group(group, field_valid.shape[0] - 1) if kind in kinds else group
                   for kind, group in zip(LAYOUTS, groups, strict=True))
    return ((padded, field_valid), subjects, blocks, statuses, types, contexts,
            valid, queries, query_valid)


def test_independent_field_padding_preserves_outputs_and_regular_graphs() -> None:
    vocabulary, arrays, _, refs = _inputs()
    encoder = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    inputs = encoder.prepare_many([arrays[2]], [refs[2]])[0].inputs
    execution = configure_execution(encoder, 'global')
    expected = encoder.forward_prepared(inputs)

    def objective(model: QuerySceneEncoder) -> mx.array:
        summaries, objects = model.forward_prepared(inputs)
        return summaries.square().mean() + objects.square().mean()

    _, expected_gradients = value_and_grad(encoder, objective)(encoder)
    expected_parameters = dict(tree_flatten(expected_gradients))
    for kinds in ((), ('card',), ('enemy',), ('card', 'enemy')):
        tape = Tape(encoder)
        encoded = scene(tape, encoder, _field_padding(inputs, kinds))
        summaries, objects = tape.unpack(encoded)
        loss = tape.call(lambda summary, values: summary.square().mean() + values.square().mean(),
                         summaries, objects)
        gradients = tape.backward(loss)
        mx.eval(gradients)
        actual_parameters = dict(tree_flatten(gradients))
        assert actual_parameters.keys() == expected_parameters.keys()
        for name, reference in expected_parameters.items():
            _assert_arrays(actual_parameters[name], reference, mx.float32, gradients=True)
        assert isinstance(encoded.value, tuple)
        for actual, reference in zip(encoded.value, expected, strict=True):
            assert isinstance(actual, mx.array)
            _assert_arrays(actual, reference, mx.float32)
    kernels = execution.report()['kernels']
    assert isinstance(kernels, list)
    assert {kernel['method'] for kernel in kernels} == {'scene_core/forward', 'scene_core/vjp'}
    assert all(kernel['traces'] == 1 for kernel in kernels)
