"""Scene compilation consumes live array data, padding and model parameters."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from encoding.arrays import ArraySceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import Number, Observation
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import configure_execution
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import QuerySceneEncoder
from tests.encoding.test_array_inputs import observation
from tests.policy.test_mlx_scene_packed import _assert_arrays, _inputs, _loss


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_compiled_scene_preserves_outputs_parameter_gradients_and_checkpoint(dtype: mx.Dtype) -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(240)
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    configure_compute_layers(model, dtype)
    expected = model.encode_many(arrays, refs)
    _, eager_gradients = value_and_grad(model, lambda encoder: _loss(
        encoder.encode_many(arrays, refs)))(model)
    configure_execution(model, 'modules', ('scene',))
    actual = model.encode_many(arrays, refs)
    for left_scene, right_scene in zip(actual, expected, strict=True):
        assert left_scene.references == right_scene.references
        assert left_scene.summary.dtype == left_scene.objects.dtype == dtype
        _assert_arrays(left_scene.summary, right_scene.summary, dtype)
        _assert_arrays(left_scene.objects, right_scene.objects, dtype)
    for recompute in (False, True):
        _, compiled_gradients = value_and_grad(model, lambda encoder: _loss(
            encoder.encode_many(arrays, refs, recompute=recompute)))(model)
        for (name, left), (other, right) in zip(
            tree_flatten(compiled_gradients), tree_flatten(eager_gradients), strict=True,
        ):
            assert name == other
            assert isinstance(left, mx.array) and isinstance(right, mx.array)
            _assert_arrays(left, right, dtype, gradients=True)


def _combat(count: int) -> Observation:
    source = observation('combat-extended')
    enemy = next(entity for entity in source.entities if entity.entity_type == 'enemy')
    roots = tuple(entity for entity in source.entities if entity.entity_type in {'context', 'player'})
    enemies = tuple(replace(enemy, ref=f'enemy-{index}', numbers={
        **enemy.numbers, 'position': Number(index), 'hp': Number(10 + count + index),
    }) for index in range(count))
    return replace(source, entities=(*roots, *enemies), relations=())


def _leaves(value: object) -> tuple[mx.array, ...]:
    if isinstance(value, mx.array):
        return (value,)
    if isinstance(value, tuple):
        return tuple(leaf for child in value for leaf in _leaves(child))
    raise TypeError('expected a tuple tree containing only arrays')


def _trace_counts(report: dict[str, object]) -> tuple[int, ...]:
    kernels = report['kernels']
    assert isinstance(kernels, list)
    result: list[int] = []
    for kernel in kernels:
        assert isinstance(kernel, dict)
        traces = kernel['traces']
        assert isinstance(traces, int)
        result.append(traces)
    return tuple(result)


def test_same_bucket_updates_count_content_and_weights_without_cross_scene_leaks() -> None:
    first, second = _combat(3), _combat(4)
    vocabulary = Vocabulary.from_observations([first, second])
    arrays = [ArraySceneInput.from_scene(SceneInputAdapter().encode(item), vocabulary)
              for item in (first, second)]
    mx.random.seed(241)
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    before = model.prepare_many([arrays[0], arrays[0]], [(), ()])[0]
    after = model.prepare_many(arrays, [(), ()])[0]
    assert [(value.shape, value.dtype) for value in _leaves(before.inputs)] == [
        (value.shape, value.dtype) for value in _leaves(after.inputs)]
    execution = configure_execution(model, 'modules', ('scene',))
    model.execute_prepared(before.inputs)
    initial = model.execute_prepared(before.inputs)
    traces = _trace_counts(execution.report())
    changed = model.execute_prepared(after.inputs)
    assert _trace_counts(execution.report()) == traces
    for actual, expected in zip(changed, model.forward_prepared(after.inputs), strict=True):
        _assert_arrays(actual, expected, mx.float32)
    np.testing.assert_allclose(np.asarray(initial[0][0]), np.asarray(changed[0][0]), atol=2e-6)
    assert not np.allclose(np.asarray(initial[0][1]), np.asarray(changed[0][1]))
    model.output.weight = model.output.weight + .03
    updated = model.execute_prepared(after.inputs)
    _assert_arrays(updated[0], model.forward_prepared(after.inputs)[0], mx.float32)
    assert not np.allclose(np.asarray(updated[0]), np.asarray(changed[0]))


def test_scene_preparation_and_wrapping_remain_outside_array_boundary() -> None:
    vocabulary, arrays, _, refs = _inputs()
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    groups = model.prepare_many(arrays, refs, max_scenes=2, entity_slots=64)
    assert sorted(index for group in groups for index in group.scene_indices) == list(range(len(arrays)))
    for group in groups:
        assert _leaves(group.inputs)
        wrapped = model.wrap_prepared(group, model.forward_prepared(group.inputs))
        assert tuple(scene.references for scene in wrapped) == group.references
        assert tuple(scene.crystal for scene in wrapped) == group.crystals
        assert tuple(scene.objects.shape[0] for scene in wrapped) == tuple(
            stop - start for start, stop in zip(group.object_offsets[:-1],
                                                group.object_offsets[1:], strict=True))
