from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from autospire.mlx_model.history import HistoryTransformer, RecurrentPrefix
from autospire.mlx_model.scene import (
    ActionDecoderTransformer,
    SceneExecution,
    SceneForwardInput,
    SceneTransformer,
)

pytestmark = pytest.mark.metal


@dataclass(frozen=True)
class SceneEdge:
    source: int
    target: int
    kind: int


@dataclass(frozen=True)
class ActionEdge:
    action_position: int
    scene_position: int
    role: int


def _tokens(rows: int, *, seed: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    return mx.random.normal((rows, 16), key=mx.random.key(seed)).astype(dtype)


def _equal(actual: mx.array, expected: mx.array, *, atol: float = 1e-5) -> None:
    np.testing.assert_allclose(
        np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)),
        atol=atol, rtol=atol,
    )


@pytest.mark.parametrize(("precision", "execution"), [
    ("float32", "eager"), ("bfloat16", "eager"), ("bfloat16", "compiled"),
])
def test_scene_uses_packed_swiglu_projections(precision: str, execution: SceneExecution) -> None:
    model = SceneTransformer(width=16, heads=2, layers=1, feed_forward_width=2, precision=precision)
    block = model.layers.blocks[0]
    assert block.feed_forward_in.weight.shape == (4, 16)
    assert block.feed_forward_out.weight.shape == (16, 2)
    block.self_attention.out_proj.weight = mx.zeros((16, 16))
    block.feed_forward_in.weight = mx.zeros((4, 16))
    block.feed_forward_in.bias = mx.array([1.0, 0.0, 3.0, 9.0])
    block.feed_forward_out.weight = mx.eye(16)[:, :2]
    block.feed_forward_out.bias = mx.zeros((16,))
    model.segment_embeddings = mx.zeros((3, 16))
    scene = _tokens(3, seed=17)
    history = mx.zeros((0, 16))

    (encoded, _), = model.forward([SceneForwardInput(scene, history)], execution=execution)

    # The first unit contributes 3 * sigmoid(1), and the zero gate disables the other unit.
    expected = model.layers.final_norm(scene.at[:, 0].add(2.1931757))
    _equal(encoded, expected, atol=0.015625 if precision == "bfloat16" else 1e-5)
    if execution == "compiled":
        assert model.numeric_metrics.forward_traces == 1


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_scene_mixed_views_keep_original_rows_and_segment_isolation(precision: str) -> None:
    model = SceneTransformer(width=16, heads=2, layers=2, precision=precision)
    scene1, scene2 = _tokens(3, seed=1), _tokens(7, seed=2)
    history1, history2 = _tokens(0, seed=7), _tokens(2, seed=8)
    relation = SceneEdge(0, 1, 0)
    view1 = model.action_view(scene1, history1, (relation, relation))
    view2 = SceneForwardInput(scene2, history2, _tokens(1, seed=3), (), (ActionEdge(0, 0, 0),))
    reference1 = model.action_readout(scene1, history1, (relation,))
    reference2 = model.forward([view2])[0]

    assert model.forward([]) == []
    (scene1_output, query_vectors), (scene2_output, action_vectors) = model.forward([view1, view2])
    assert query_vectors.shape == (3, 16)
    assert action_vectors.shape == (1, 16)
    tolerance = 0.025 if precision == "bfloat16" else 1e-5
    _equal(scene1_output, reference1[0], atol=tolerance)
    _equal(query_vectors, reference1[1], atol=tolerance)
    _equal(scene2_output, reference2[0], atol=tolerance)
    _equal(action_vectors, reference2[1], atol=tolerance)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_relation_vjp_reaches_directional_weights(precision: str) -> None:
    model = SceneTransformer(width=16, heads=2, layers=1, precision=precision)
    scene = _tokens(4, seed=10)
    action = _tokens(1, seed=11)
    history = _tokens(1, seed=12)
    probe = _tokens(4, seed=13)

    def loss(module: SceneTransformer) -> mx.array:
        encoded = module(scene, history, action, (SceneEdge(0, 1, 0),), (ActionEdge(0, 1, 0),))
        return mx.sum(encoded.astype(mx.float32) * probe)

    loss_value, grads = nn.value_and_grad(model, loss)(model)
    relation_grad = np.asarray(grads["relation_weights"])
    assert mx.isfinite(loss_value).item()
    assert np.all(np.isfinite(relation_grad))
    assert np.any(relation_grad[0] != 0)
    # Both action relation directions are in the graph. The entity-to-action
    # row contributes to this loss even with only one layer.
    assert np.any(relation_grad[3] != 0)
    assert np.all(relation_grad[[1, *range(4, 20)]] == 0)
    with pytest.raises(ValueError, match="scene relation"):
        model(scene, history, scene_relations=(SceneEdge(6, 1, 0),))
    with pytest.raises(ValueError, match="action relation"):
        model(scene, history, action_relations=(ActionEdge(0, 1, 0),))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_history_bucketed_pooling_retains_original_order(dtype: mx.Dtype) -> None:
    model = HistoryTransformer(width=16, heads=2, layers=2, slots=3)
    sizes = [2, 1, 7, 4, 5, 1, 3]
    records = [_tokens(length, dtype=dtype, seed=i) for i, length in enumerate(sizes)]
    baseline = mx.stack([model.encode_step(step) for step in records])
    pooled = model.encode_steps(records, strategy="bucketed")
    _equal(pooled, baseline, atol=0.01 if dtype == mx.bfloat16 else 1e-5)
    metrics = model.pooling_metrics(sizes, dtype, "bucketed")
    if dtype == mx.bfloat16:
        assert (metrics.projected_records, metrics.projection_batches) == (sum(sizes), 1)
    assert sum(metrics.batch_widths) == len(records)


@pytest.mark.parametrize("architecture", ["transformer", "gru"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_history_cache_matches_rebuilt_causal_prefix(architecture: str, dtype: mx.Dtype) -> None:
    model = HistoryTransformer(width=16, heads=2, layers=2, slots=3, architecture=architecture)
    tokens = _tokens(41, dtype=dtype, seed=10)
    shorter = _tokens(3, dtype=dtype, seed=12)
    packed, blank, small = model.read_packed([tokens, shorter[:0], shorter])
    assert blank.shape == (1, 3, 16)
    assert packed.shape == (42, 3, 16)
    assert small.shape == (4, 3, 16)
    tolerance = 0.015 if dtype == mx.bfloat16 else 1e-5
    _equal(small[-1], model.read(shorter), atol=tolerance)
    _equal(packed[0], mx.zeros((3, 16), dtype=dtype))
    _equal(packed[-1], model.read(tokens), atol=tolerance)
    cache = model.extend_cache(None, list(tokens[:35]))
    cache = model.extend_cache(cache, list(tokens[35:]))
    assert cache.count == tokens.shape[0]
    assert cache.bytes == model.cache_bytes(cache.count, dtype)
    _equal(cache.latest, packed[-1], atol=tolerance)

    if architecture == "gru":
        old = model.extend_cache(None, list(tokens[:1]))
        results = model.extend_recurrent_caches([
            RecurrentPrefix(old, list(tokens[1:3])),
            RecurrentPrefix(None, list(shorter[:2])),
            RecurrentPrefix(None, list(shorter[:1])),
        ])
        assert [result.count for result in results] == [3, 2, 1]
        _equal(results[0].latest, packed[3], atol=tolerance)
        _equal(results[1].latest, small[2], atol=tolerance)
        _equal(results[2].latest, small[1], atol=tolerance)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_compiled_recurrent_readout_vjp_uses_live_parameters_and_cotangents(dtype: mx.Dtype) -> None:
    model = HistoryTransformer(width=16, heads=2, layers=2, slots=3, architecture="gru")
    assert model.gru is not None
    vectors = mx.stack([_tokens(4, seed=17, dtype=dtype), _tokens(4, seed=18, dtype=dtype)])
    vectors[1, 2:] = 0
    cotangents = mx.random.normal((2, 4, 3, 16), key=mx.random.key(19))
    cotangents[1, 2:] = 0
    active = mx.array([[True, True, True, True], [True, True, False, False]])

    def check(probe: mx.array) -> None:
        assert model.gru is not None
        parameters = {"gru": model.gru.parameters(), "readout": model.readout.parameters()}

        def objective(batch: mx.array, bound: dict[str, object]) -> mx.array:
            model.update(bound)
            return mx.sum(model.read_prefix_batch(batch).astype(mx.float32) * probe)

        try:
            expected_value, (expected_vectors, expected_parameters) = mx.value_and_grad(
                objective, argnums=(0, 1),
            )(vectors, parameters)
        finally:
            model.update(parameters)
        value, vector_grads, parameter_grads = model.recurrent_readout_vjp(vectors, probe, active)
        tolerance = 0.025 if dtype == mx.bfloat16 else 1e-5
        _equal(value, expected_value, atol=tolerance)
        _equal(vector_grads, expected_vectors, atol=tolerance)
        expected = dict(tree_flatten(expected_parameters))
        actual = dict(tree_flatten(parameter_grads))
        assert actual.keys() == expected.keys()
        for key, expected_gradient in expected.items():
            _equal(actual[key], expected_gradient, atol=tolerance)
        _equal(vector_grads[1, 2:], mx.zeros_like(vectors[1, 2:]))

    check(cotangents)
    model.gru.layers[0].Wx = model.gru.layers[0].Wx * 0.5
    model.readout.weight = model.readout.weight * -0.7
    check(-cotangents[:, :, ::-1])


def test_compiled_recurrent_readout_does_not_contract_padding() -> None:
    model = HistoryTransformer(width=1, heads=1, layers=1, slots=1, architecture="gru")
    assert model.gru is not None
    layer = model.gru.layers[0]
    layer.Wx = mx.array([[0.0], [0.0], [1.0]])
    layer.Wh = mx.zeros((3, 1))
    layer.b = mx.array([0.0, -20.0, 1.0])
    layer.bhn = mx.zeros((1,))
    model.readout.weight = mx.array([[3e38]])
    model.readout.bias = mx.array([3e38])
    vectors = mx.array([[[-3.0], [0.0]]])
    projected = model.read_prefix_batch(vectors)
    assert mx.isinf(projected[0, 1]).item()
    value, _, _ = model.recurrent_readout_vjp(
        vectors, mx.array([[[[1e-37]], [[0.0]]]]), mx.array([[True, False]]),
    )
    _equal(value, projected[0, 0].sum() * 1e-37)


def test_action_decoder_does_not_observe_future_prefix_positions() -> None:
    model = ActionDecoderTransformer(width=16, heads=2, layers=2)
    action, scene = _tokens(7, seed=1), _tokens(4, seed=2)
    _equal(model(action, scene)[:3], model(action[:3], scene))
    assert not mx.array_equal(model(action, scene), model(action, _tokens(4, seed=3))).item()
