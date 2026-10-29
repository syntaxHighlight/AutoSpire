"""Mixed precision preserves trainable master weights and public history semantics."""

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.nn.layers.embedding import Embedding
from mlx.nn.utils import value_and_grad

from policy.flow_iql import FlowIQLModel
from policy.mlx_model import MLXPolicy
from policy.mlx_precision import ComputeEmbedding
from tests.policy.test_mlx_policy import decision, model_for
from training.model_setup import configure_model_runtime


def runtime_options(precision: str = 'bf16') -> argparse.Namespace:
    return argparse.Namespace(precision=precision, scene_batch_size=4, scene_entity_slots=1024)


def test_bf16_compute_keeps_fp32_masters_and_differentiable_small_updates() -> None:
    model = model_for(decision())
    configure_model_runtime(model, runtime_options())
    assert {value.dtype for value in model.parameter_arrays().values()} == {mx.float32}
    model.scene_input.weight = mx.ones_like(model.scene_input.weight)

    def objective() -> mx.array:
        return model.scene_input(mx.ones((1, 64))).astype(mx.float32).sum()

    output = model.scene_input(mx.ones((1, 64)))
    assert output.dtype == mx.bfloat16
    _, gradients = value_and_grad(model, objective)()
    gradient = gradients['scene_input']['weight']
    assert gradient.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(gradient), np.ones((64, 64), dtype=np.float32))
    # 1e-5 is well below the BF16 spacing at 1.0 (~0.0078).
    optimizer = optim.SGD(learning_rate=1e-5)
    optimizer.update(model, {'scene_input': {'weight': gradient}})
    actual = np.asarray(model.scene_input.weight)
    np.testing.assert_allclose(actual, .99999, atol=2e-8, rtol=0)
    assert bool(mx.all(model.scene_input.weight < 1))


def test_bf16_public_history_and_value_readouts_keep_their_precision_boundaries() -> None:
    step = decision()
    policy = model_for(step)
    model = FlowIQLModel(policy.vocabulary, policy.policy_config)
    reference = model.features([(step,)], recompute=False)
    reference_q, reference_v = model.predict_q(reference), model.predict_v(reference)
    configure_model_runtime(model, runtime_options())
    features = model.features([(step,)], recompute=False)
    assert features.decisions[0].scene.objects.dtype == mx.bfloat16
    assert features.decisions[0].scene.summary.dtype == mx.bfloat16
    assert features.decisions[0].state.dtype == mx.bfloat16
    assert {layer.memory.dtype for layer in features.history} == {mx.float32}
    assert {layer.convolution.dtype for layer in features.history} == {mx.bfloat16}
    actual_q, actual_v = model.predict_q(features), model.predict_v(features)
    assert actual_q.q1.dtype == actual_q.q2.dtype == actual_v.dtype == mx.float32
    for actual, expected in ((actual_q.q1, reference_q.q1),
                             (actual_q.q2, reference_q.q2), (actual_v, reference_v)):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=.025, rtol=.05)


def test_export_restores_compute_precision_with_fp32_master_weights(tmp_path: Path) -> None:
    step = decision()
    model = model_for(step)
    configure_model_runtime(model, runtime_options())
    features = model.decision_features(step.observation, step.space)
    noisy = mx.zeros((len(features.layout.roles),), dtype=mx.int32)
    expected = model.flow_endpoint_logits(features, noisy, mx.array(.5))
    model.save_pretrained(tmp_path)
    restored = MLXPolicy.from_pretrained(tmp_path)
    assert restored.compute_dtype == mx.bfloat16
    assert {value.dtype for value in restored.parameter_arrays().values()} == {mx.float32}
    actual = restored.flow_endpoint_logits(
        restored.decision_features(step.observation, step.space), noisy, mx.array(.5))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_compute_embedding_shapeless_lookup_keeps_multidimensional_indices_and_gradients() -> None:
    source = Embedding(5, 3)
    source.weight = mx.arange(15, dtype=mx.float32).reshape(5, 3)
    embedding = ComputeEmbedding(source, mx.bfloat16)
    mx.eval(embedding.parameters())
    lookup = mx.compile(embedding, inputs=embedding.state, shapeless=True)
    for indices in (mx.array([1, 3]), mx.array([[1, 3], [0, 1]]),
                    mx.array([[1, 3], [0, 1], [4, 2]])):
        actual = lookup(indices)
        assert actual.dtype == mx.bfloat16
        expected = np.arange(15, dtype=np.float32).reshape(5, 3)[np.asarray(indices)]
        np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), expected)
        _, gradients = value_and_grad(embedding, lambda model:
            model(indices).astype(mx.float32).sum())(embedding)
        counts = np.bincount(np.asarray(indices).reshape(-1), minlength=5)
        np.testing.assert_array_equal(np.asarray(gradients['weight']),
                                      np.broadcast_to(counts[:, None], (5, 3)))
