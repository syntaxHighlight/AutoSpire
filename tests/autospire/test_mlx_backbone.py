from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from autospire.mlx_model.history import HistoryEncoder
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


def _tokens(rows: int, *, seed: int, dtype: mx.Dtype = mx.float32, width: int = 16) -> mx.array:
    return mx.random.normal((rows, width), key=mx.random.key(seed)).astype(dtype)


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
    model = HistoryEncoder(width=16, heads=2, layers=2, slots=3, input_width=12, feed_forward_width=21)
    sizes = [2, 1, 7, 4, 5, 1, 3]
    records = [_tokens(length, dtype=dtype, seed=i, width=12) for i, length in enumerate(sizes)]
    baseline = mx.stack([model.encode_step(step) for step in records])
    pooled = model.encode_steps(records, strategy="bucketed")
    _equal(pooled, baseline, atol=0.01 if dtype == mx.bfloat16 else 1e-5)
    metrics = model.pooling_metrics(sizes, dtype, "bucketed")
    if dtype == mx.bfloat16:
        assert (metrics.projected_records, metrics.projection_batches) == (sum(sizes), 1)
    assert sum(metrics.batch_widths) == len(records)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_history_pooling_ignores_right_padding(dtype: mx.Dtype) -> None:
    model = HistoryEncoder(width=16, heads=4, layers=1, slots=3, input_width=7, feed_forward_width=11)
    first = _tokens(2, dtype=dtype, seed=23, width=7)
    second = _tokens(5, dtype=dtype, seed=25, width=7)
    padding = _tokens(3, dtype=dtype, seed=24, width=7) * 100
    records = mx.stack((mx.concatenate((first, padding)), second))
    pooled = model.encode_padded_steps(records, lengths=(2, 5))
    _equal(pooled, model.encode_steps((first, second)), atol=0.01 if dtype == mx.bfloat16 else 1e-5)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_history_cache_matches_rebuilt_causal_prefix(dtype: mx.Dtype) -> None:
    model = HistoryEncoder(width=16, heads=2, layers=2, slots=3)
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
    assert cache.bytes == model.cache_bytes(dtype)
    _equal(cache.latest, packed[-1], atol=tolerance)


def test_packed_history_discards_padded_readouts() -> None:
    model = HistoryEncoder(width=1, heads=1, layers=1, slots=1)
    layer = model.mingru.layers[0]
    layer.weight = mx.array([[0.0], [1.0]])
    layer.bias = mx.zeros((2,))
    model.readout.weight = mx.array([[3e38]])
    model.readout.bias = mx.array([3e38])
    short = mx.array([[-3.0]])
    long = mx.array([[-3.0], [-3.0]])
    padded_prefix = model.read_prefix_batch(mx.array([[[-3.0], [0.0]]]))
    assert mx.isinf(padded_prefix[0, 1]).item()

    packed_short, packed_long = model.read_packed((short, long))
    assert packed_short.shape == (2, 1, 1)
    assert packed_long.shape == (3, 1, 1)
    contraction = (packed_short[1:] * 1e-37).sum() + (packed_long[1:] * 1e-37).sum()
    expected = mx.stack([model.read(short), model.read(short), model.read(long)])
    _equal(contraction, (expected * 1e-37).sum())


def test_action_decoder_does_not_observe_future_prefix_positions() -> None:
    model = ActionDecoderTransformer(width=16, heads=2, layers=2)
    action, scene = _tokens(7, seed=1), _tokens(4, seed=2)
    _equal(model(action, scene)[:3], model(action[:3], scene))
    assert not mx.array_equal(model(action, scene), model(action, _tokens(4, seed=3))).item()
