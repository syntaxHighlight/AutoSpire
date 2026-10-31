"""Shared Scene passes match an explicit ABCDABCD network and final writeback."""

import mlx.core as mx
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from policy.mlx_config import MLXPolicyConfig
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import EntityWriteback, QueryBlock, QuerySceneEncoder
from policy.mlx_scene_inputs import SceneArrayInputs, SceneArrayOutputs
from tests.policy.test_mlx_scene_packed import _assert_arrays, _inputs


def _explicit(model: QuerySceneEncoder, inputs: SceneArrayInputs) -> SceneArrayOutputs:
    fields, subjects, blocks, statuses, types, contexts, scene_valid, offsets = inputs
    values = model.forward_subjects(fields, subjects)
    valid = subjects[-1]
    values = (values + model.blocks(blocks)) * valid[:, None]
    context = model.block_projection(model.block_status(statuses).reshape(statuses.shape[0], -1))
    context = (context + model.scene_types(types)) * scene_valid[:, None]
    values = model.entity_norm(values.at[contexts].add(context))
    queries = mx.broadcast_to(model.queries.astype(values.dtype)[None],
                              (scene_valid.shape[0], *model.queries.shape))
    a, b, c, d = model.layers
    for layer in (a, b, c, d, a, b, c, d):
        queries = layer(queries, values, offsets)
    objects = model.writeback(values, queries, offsets, valid)
    return model.output(queries.reshape(scene_valid.shape[0], -1)) * scene_valid[:, None], objects


def _loss(outputs: SceneArrayOutputs) -> mx.array:
    return mx.stack([(value.astype(mx.float32) * mx.cos(mx.arange(value.size, dtype=mx.float32)
                     .reshape(value.shape) * .17)).mean() for value in outputs]).sum()


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_shared_passes_match_explicit_unroll_outputs_and_parameter_gradients(dtype: mx.Dtype) -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(710)
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=4, scene_repeats=2))
    configure_compute_layers(model, dtype)
    inputs = model.prepare_many(arrays[:3], refs[:3])[0].inputs
    for actual_output, expected_output in zip(model.forward_prepared(inputs), _explicit(model, inputs),
                                               strict=True):
        assert actual_output.dtype == dtype
        _assert_arrays(actual_output, expected_output, dtype)
    _, actual_gradients = value_and_grad(model, lambda encoder:
        _loss(encoder.forward_prepared(inputs)))(model)
    _, expected_gradients = value_and_grad(model, lambda encoder:
        _loss(_explicit(encoder, inputs)))(model)
    for (name, actual), (other, expected) in zip(tree_flatten(actual_gradients),
                                               tree_flatten(expected_gradients), strict=True):
        assert name == other
        assert isinstance(actual, mx.array) and isinstance(expected, mx.array)
        _assert_arrays(actual, expected, dtype, gradients=True)
    gradients = dict(tree_flatten(actual_gradients))
    for index in range(4):
        assert float(mx.linalg.norm(gradients[f'layers.{index}.cross.query.weight'])) > 0


@pytest.mark.parametrize('repeats', [1, 2, 3])
def test_shared_blocks_run_in_stack_order_then_writeback_once(
        monkeypatch: pytest.MonkeyPatch, repeats: int) -> None:
    vocabulary, arrays, _, refs = _inputs()
    model = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=4, scene_repeats=repeats))
    calls: list[int | str] = []
    query_call = QueryBlock.__call__
    writeback_call = EntityWriteback.__call__

    def query(block: QueryBlock, queries: mx.array, entities: mx.array,
              offsets: mx.array) -> mx.array:
        calls.append(next(index for index, layer in enumerate(model.layers) if layer is block))
        return query_call(block, queries, entities, offsets)

    def writeback(block: EntityWriteback, entities: mx.array, queries: mx.array,
                  offsets: mx.array, valid: mx.array) -> mx.array:
        calls.append('writeback')
        return writeback_call(block, entities, queries, offsets, valid)

    monkeypatch.setattr(QueryBlock, '__call__', query)
    monkeypatch.setattr(EntityWriteback, '__call__', writeback)
    model.forward_prepared(model.prepare_many(arrays[:1], refs[:1])[0].inputs)
    assert calls == [0, 1, 2, 3] * repeats + ['writeback']
