"""Flow conditions are differentiable and scoped to one complete-action solve."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from policy.mlx_flow import endpoint_loss, training_noise
from policy.mlx_model import DecisionFeatures, MLXPolicy
from policy.mlx_session import PolicySession, generate
from tests.policy.test_mlx_policy import decision
from tests.policy.test_mlx_precision import runtime_options
from tests.policy.test_mlx_special_actions import (
    crystal_decision,
    selection_decision,
    special_model,
)
from tests.policy.test_mlx_unordered_actions import unordered_decision
from training.model_setup import configure_model_runtime


def unprepared_endpoint(model: MLXPolicy, features: DecisionFeatures,
                        current: mx.array, time: mx.array) -> mx.array:
    """Ordinary public forward, without reuse of prepared conditions."""
    return model.flow_endpoint_logits(features, current, time)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('kind', ['ordinary', 'ordered', 'unordered', 'crystal'])
def test_prepared_endpoints_match_ordinary_forward_and_solve_is_legal(
        precision: str, kind: str) -> None:
    step = {'ordinary': decision, 'ordered': selection_decision,
            'unordered': unordered_decision, 'crystal': crystal_decision}[kind]()
    model = special_model((step,))
    model.policy_config = replace(model.policy_config, flow_steps=8)
    configure_model_runtime(model, runtime_options(precision))
    features = model.decision_features(step.observation, step.space)
    prepared = model.prepare_flow(features)
    assert step.action is not None
    tolerance = 2e-6 if precision == 'fp32' else .015
    for index in range(8):
        noise = training_noise(features.layout, step.action, mx.random.key(index))
        actual = model.flow_endpoint_logits_prepared(prepared, noise.categories, noise.time)
        expected = unprepared_endpoint(model, features, noise.categories, noise.time)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected),
                                   atol=tolerance, rtol=tolerance)
    for sample in (False, True):
        path: list[mx.array] = []
        action, score, key = generate(
            model, features, mx.random.key(7), sample=sample, on_iteration=path.append)
        step.space.command(action, revision=step.space.revision)
        assert bool(mx.isfinite(score)) and bool(mx.all(path[-1] >= 0))
        assert key.shape == (2,)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_preparation_inside_training_preserves_all_static_condition_gradients(precision: str) -> None:
    step = decision()
    model = special_model((step,))
    configure_model_runtime(model, runtime_options(precision))
    assert step.action is not None
    features = model.decision_features(step.observation, step.space)
    noise = training_noise(features.layout, step.action, mx.random.key(3))

    def objective(online: MLXPolicy, prepared: bool) -> mx.array:
        current = online.decision_features(step.observation, step.space)
        logits = (online.flow_endpoint_logits_prepared(
            online.prepare_flow(current), noise.categories, noise.time) if prepared else
            online.flow_endpoint_logits(current, noise.categories, noise.time))
        return endpoint_loss(logits, noise.target, current.layout)

    value, gradient_tree = value_and_grad(model, lambda online: objective(online, True))(model)
    expected, expected_tree = value_and_grad(model, lambda online: objective(online, False))(model)
    np.testing.assert_allclose(np.asarray(value), np.asarray(expected), atol=2e-6, rtol=2e-6)
    gradients: list[tuple[str, mx.array]] = []
    reference: list[tuple[str, mx.array]] = []
    tree_flatten(gradient_tree, destination=gradients)
    tree_flatten(expected_tree, destination=reference)
    for (name, actual), (other, expected_gradient) in zip(gradients, reference, strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected_gradient),
                                   atol=2e-5 if precision == 'bf16' else 2e-6,
                                   rtol=.01 if precision == 'bf16' else 2e-5, err_msg=name)
    by_name = dict(gradients)
    for name in ('flow.objects.weight', 'flow.context.weight', 'flow.roles.weight',
                 'flow.key.weight', 'flow.candidate_modulation.weight', 'scene_input.weight'):
        assert bool(mx.all(mx.isfinite(by_name[name])))
        assert bool(mx.any(by_name[name] != 0)), name


@pytest.mark.parametrize('sample', [False, True])
def test_session_rejects_weight_changes_and_reset_rebuilds_conditions(sample: bool) -> None:
    from game.observation import ProtocolError

    step = decision()
    model = special_model((step,))
    session = PolicySession(model, seed=1)
    if sample:
        action, score = session.sample(step.observation, step.space)
        assert bool(mx.isfinite(score))
    else:
        action = session.act(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    model.flow.objects.weight = model.flow.objects.weight + .01
    with pytest.raises(ProtocolError, match='stale'):
        session.act(step.observation, step.space)
    session.reset()
    action = session.act(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert session.history_length == 1
