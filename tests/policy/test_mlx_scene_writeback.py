"""Packed final entity writeback matches independent per-scene dense attention."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from policy.mlx_config import MLXPolicyConfig
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import EntityWriteback, QuerySceneEncoder
from tests.policy.test_mlx_scene_packed import _assert_arrays, _inputs


def _dense_writeback(model: EntityWriteback, entities: mx.array, queries: mx.array,
                     offsets: tuple[int, ...]) -> mx.array:
    result = []
    for scene, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        if start == stop:
            continue
        values = entities[start:stop]
        values = values + model.cross(model.entity_norm(values)[None],
                                      model.query_norm(queries[scene:scene + 1]))[0]
        result.append(values + model.ffn(model.ffn_norm(values)))
    result.append(mx.zeros_like(entities[offsets[-1]:]))
    return mx.concatenate(result)


def _weighted(values: mx.array) -> mx.array:
    weights = mx.cos(mx.arange(values.size, dtype=mx.float32) * .17).reshape(values.shape)
    return (values.astype(mx.float32) * weights).sum() / values.shape[0]


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_writeback_matches_dense_outputs_parameter_and_input_gradients(dtype: mx.Dtype) -> None:
    mx.random.seed(931)
    model = EntityWriteback(16, 2)
    configure_compute_layers(model, dtype)
    entities = mx.random.normal((13, 16)).astype(dtype)
    queries = mx.random.normal((4, 3, 16)).astype(dtype)
    # Unequal scenes, a repeated interior offset, an empty trailing scene, and
    # extra entity capacity all exercise ownership without any host readback.
    offsets = (0, 3, 3, 9, 9)
    packed_offsets = mx.array(offsets, dtype=mx.int32)
    valid = mx.arange(entities.shape[0]) < offsets[-1]
    actual = model(entities, queries, packed_offsets, valid)
    expected = _dense_writeback(model, entities, queries, offsets)
    assert actual.dtype == dtype
    _assert_arrays(actual, expected, dtype)
    _, actual_gradients = value_and_grad(model, lambda module:
        _weighted(module(entities, queries, packed_offsets, valid)))(model)
    _, expected_gradients = value_and_grad(model, lambda module:
        _weighted(_dense_writeback(module, entities, queries, offsets)))(model)
    for (name, left), (other, right) in zip(tree_flatten(actual_gradients),
                                           tree_flatten(expected_gradients), strict=True):
        assert name == other
        assert isinstance(left, mx.array) and isinstance(right, mx.array)
        _assert_arrays(left, right, dtype, gradients=True)
    actual_inputs = mx.grad(lambda values, summaries: _weighted(
        model(values, summaries, packed_offsets, valid)), argnums=(0, 1))(entities, queries)
    expected_inputs = mx.grad(lambda values, summaries: _weighted(
        _dense_writeback(model, values, summaries, offsets)), argnums=(0, 1))(entities, queries)
    for left, right in zip(actual_inputs, expected_inputs, strict=True):
        _assert_arrays(left, right, dtype, gradients=True)
    np.testing.assert_array_equal(np.asarray(actual[offsets[-1]:].astype(mx.float32)), 0)
    np.testing.assert_array_equal(np.asarray(actual_inputs[0][offsets[-1]:].astype(mx.float32)), 0)
    np.testing.assert_array_equal(np.asarray(actual_inputs[1][mx.array([1, 3])].astype(mx.float32)), 0)
    assert float(mx.linalg.norm(actual_inputs[1][0].astype(mx.float32))) > 0
    assert float(mx.linalg.norm(actual_inputs[1][2].astype(mx.float32))) > 0

    # Neither a different scene, an empty scene's summary, nor arbitrary tail
    # values may influence the first scene's entities or receive its gradient.
    changed_queries = queries.at[1:].add(10.)
    changed_entities = entities.at[3:].add(20.)
    changed = model(changed_entities, changed_queries, packed_offsets, valid)
    np.testing.assert_array_equal(np.asarray(actual[:3].astype(mx.float32)),
                                  np.asarray(changed[:3].astype(mx.float32)))
    isolated_gradients = mx.grad(lambda summaries:
        _weighted(model(entities, summaries, packed_offsets, valid)[:3]))(queries)
    np.testing.assert_array_equal(np.asarray(isolated_gradients[1:].astype(mx.float32)), 0)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_scene_returns_one_writeback_from_final_queries_and_object_loss_trains_queries(
        dtype: mx.Dtype) -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(932)
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=2))
    configure_compute_layers(model, dtype)
    group = model.prepare_many(arrays[:3], refs[:3])[0]
    fields, subjects, blocks, statuses, types, contexts, scene_valid, offsets = group.inputs
    values = model.forward_subjects(fields, subjects)
    valid = subjects[-1]
    local = (values + model.blocks(blocks)) * valid[:, None]
    context = model.block_projection(model.block_status(statuses).reshape(statuses.shape[0], -1))
    context = (context + model.scene_types(types)) * scene_valid[:, None]
    local = model.entity_norm(local.at[contexts].add(context))
    queries = mx.broadcast_to(model.queries.astype(dtype)[None],
                              (scene_valid.shape[0], *model.queries.shape))
    for _ in range(model.repeats):
        for layer in model.layers:
            queries = layer(queries, local, offsets)
    actual_summary, actual_objects = model.forward_entities(
        values, valid, blocks, statuses, types, contexts, scene_valid, offsets)
    _assert_arrays(actual_summary, model.output(queries.reshape(scene_valid.shape[0], -1))
                   * scene_valid[:, None], dtype)
    dense_offsets = (*group.object_offsets, *([group.object_offsets[-1]]
                    * (scene_valid.shape[0] - len(group.scene_indices))))
    _assert_arrays(actual_objects, _dense_writeback(model.writeback, local, queries, dense_offsets),
                   dtype)
    assert not np.allclose(np.asarray(actual_objects.astype(mx.float32)),
                           np.asarray(local.astype(mx.float32)))
    _, gradients = value_and_grad(model, lambda encoder:
        _weighted(encoder.forward_prepared(group.inputs)[1]))(model)
    parameters = dict(tree_flatten(gradients))
    assert float(mx.linalg.norm(parameters['queries'])) > 0
    assert float(mx.linalg.norm(parameters['layers.1.cross.query.weight'])) > 0
    assert float(mx.linalg.norm(parameters['writeback.cross.key.weight'])) > 0
