"""Flow conditions are differentiable and scoped to one complete-action solve."""

import math
from dataclasses import replace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.layers.activations import silu
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from policy.mlx_actions import ROLES
from policy.mlx_flow import PreparedFlow, endpoint_loss, training_noise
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
    """Original single-decision equations, including independent entity projections."""
    head, layout = model.flow, features.layout
    candidates, valid = head.candidates(layout, features.scene.objects, features.scene.references)
    length, _, width = candidates.shape
    positions = mx.arange(length)[:, None]
    frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
    angles = positions * frequencies[None]
    order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(length, -1)[:, :width]
    selected = mx.take_along_axis(candidates, current[:, None, None], axis=1).squeeze(1)
    roles = head.roles(mx.array([ROLES.index(role) for role in layout.roles]))
    time_input = mx.stack([time, mx.sin(math.pi * time), mx.cos(math.pi * time)])
    context = head.context(features.state)
    values = (selected + roles + (0 if layout.unordered else order.astype(selected.dtype))
              + head.time_output(silu(head.time_input(time_input))) + context)[None]
    keys = mx.concatenate([context[None], head.objects(features.scene.objects)], axis=0)[None]
    values = values + head.cross(values, keys)
    for layer in head.layers:
        values = layer(values)
    logits = mx.sum(head.output(head.norm(values))[0, :, None, :] * candidates, axis=-1) / width ** .5
    return mx.where(valid, logits.astype(mx.float32), -float('inf'))


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('kind', ['ordinary', 'ordered', 'unordered', 'crystal'])
def test_prepared_endpoints_and_same_key_solve_match_ordinary_forward(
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
        expected_path: list[mx.array] = []
        actual_action, actual_score, actual_key = generate(
            model, features, mx.random.key(7), sample=sample, on_iteration=path.append)

        def ordinary(conditions: PreparedFlow, current: mx.array, time: mx.array) -> mx.array:
            return unprepared_endpoint(model, features, current, time)

        with patch.object(model, 'flow_endpoint_logits_prepared', side_effect=ordinary):
            expected_action, expected_score, expected_key = generate(
                model, features, mx.random.key(7), sample=sample, on_iteration=expected_path.append)
        assert actual_action == expected_action
        np.testing.assert_array_equal(np.asarray(actual_key), np.asarray(expected_key))
        np.testing.assert_allclose(np.asarray(actual_score), np.asarray(expected_score),
                                   atol=tolerance, rtol=tolerance)
        for actual, expected in zip(path, expected_path, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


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
                                   atol=2e-6, rtol=2e-5, err_msg=name)
    by_name = dict(gradients)
    for name in ('flow.objects.weight', 'flow.context.weight', 'flow.roles.weight',
                 'flow.cross.key.weight', 'flow.cross.value.weight', 'scene_input.weight'):
        assert bool(mx.all(mx.isfinite(by_name[name])))
        assert bool(mx.any(by_name[name] != 0)), name


@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('sample', [False, True])
def test_sessions_prepare_once_per_decision_and_rebuild_after_update(
        batched: bool, sample: bool) -> None:
    step = decision()
    model = special_model((step,))
    model.policy_config = replace(model.policy_config, flow_steps=8)
    parameter_shapes = {name: value.shape for name, value in model.parameter_arrays().items()}
    sessions = [PolicySession(model, seed=index) for index in range(2 if batched else 1)]
    object_calls = 0
    linear_type = type(model.flow.objects)
    original_linear = linear_type.__call__

    def linear(layer: Linear, values: mx.array) -> mx.array:
        nonlocal object_calls
        if layer is model.flow.objects:
            object_calls += 1
        return original_linear(layer, values)

    def act() -> None:
        if batched:
            PolicySession.act_batch(sessions, [step.observation] * len(sessions),
                                    [step.space] * len(sessions), sample=sample)
        elif sample:
            sessions[0].sample(step.observation, step.space)
        else:
            sessions[0].act(step.observation, step.space)

    with (patch.object(model.flow, 'prepare_batch', wraps=model.flow.prepare_batch) as prepare,
          patch.object(model.flow, '_candidates', wraps=model.flow._candidates) as candidates,
          patch.object(model.flow.cross, 'project_kv', wraps=model.flow.cross.project_kv) as kv,
          patch.object(linear_type, '__call__', new=linear)):
        act()
        assert prepare.call_count == candidates.call_count == kv.call_count == len(sessions)
        assert object_calls == len(sessions)
        act()
        assert prepare.call_count == candidates.call_count == kv.call_count == 2 * len(sessions)
        assert object_calls == 2 * len(sessions)
        model.flow.objects.weight = model.flow.objects.weight + .01
        for session in sessions:
            session.reset()
        act()
        assert prepare.call_count == candidates.call_count == kv.call_count == 3 * len(sessions)
        assert object_calls == 3 * len(sessions)
    assert {name: value.shape for name, value in model.parameter_arrays().items()} == parameter_shapes
    assert all(session.history_length == 1 for session in sessions)
