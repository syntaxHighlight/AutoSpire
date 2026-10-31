"""Whole-model numerical compilation preserves live inputs, weights and sessions."""

from dataclasses import replace
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from game.observation import integer
from policy.mlx_bounded import bc_gradient
from policy.mlx_execution import configure_execution
from policy.mlx_flow import training_noise
from policy.mlx_model import RawDecision
from policy.mlx_session import PolicySession
from tests.policy.test_mlx_policy import decision, model_for

GradResult = tuple[tuple[mx.array, tuple[mx.array, ...]], dict[str, object]]


def _grad_arrays(result: GradResult) -> dict[str, mx.array]:
    flattened: list[tuple[str, mx.array]] = []
    tree_flatten(result[1], destination=flattened)
    return dict(flattened)


def _changed(step: RawDecision) -> RawDecision:
    return replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'hp': integer(1)})
        if entity.entity_type == 'player' else entity for entity in step.observation.entities)))


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_global_forward_backward_uses_dynamic_scene_noise_action_and_weights(dtype: mx.Dtype) -> None:
    step = decision()
    model = model_for(step)
    model.set_compute_dtype(dtype)
    model.set_graph_options(2, True)
    runtime = configure_execution(model, 'global')

    def compute(rows: tuple[RawDecision, ...], *, seed: int, compiled: bool) -> GradResult:
        prepared = model.prepare_array_trajectory([rows])
        noises = tuple(training_noise(layout, item.action or (), mx.random.key(seed + index))
                       for index, (layout, item) in enumerate(zip(prepared.layouts, rows, strict=True)))
        groups = model.prepare_array_flow(prepared, noises)
        arguments = (prepared.inputs, tuple(group.inputs for group in groups), mx.array(float(len(rows))))
        result = (bc_gradient(model, prepared, arguments[1], arguments[2]) if compiled else
                  value_and_grad(model, model.bc_objective_arrays)(*arguments))
        mx.eval(result)
        return cast(GradResult, result)

    expected = compute((step, step), seed=3, compiled=False)
    actual = compute((step, step), seed=3, compiled=True)
    tolerance = 3e-3 if dtype == mx.bfloat16 else 3e-5
    np.testing.assert_allclose(np.array(actual[0][0]), np.array(expected[0][0]),
                               atol=tolerance, rtol=tolerance)
    expected_gradients, actual_gradients = _grad_arrays(expected), _grad_arrays(actual)
    assert expected_gradients.keys() == actual_gradients.keys()
    for name in expected_gradients:
        np.testing.assert_allclose(np.array(actual_gradients[name]), np.array(expected_gradients[name]),
                                   atol=tolerance, rtol=tolerance, err_msg=name)
    initial_traces = tuple(kernel['traces'] for kernel in runtime.report()['kernels'])
    first_loss = float(actual[0][0])
    changed = compute((_changed(step), step), seed=17, compiled=True)
    expected_changed = compute((_changed(step), step), seed=17, compiled=False)
    np.testing.assert_allclose(np.array(changed[0][0]), np.array(expected_changed[0][0]),
                               atol=tolerance, rtol=tolerance)
    assert abs(float(changed[0][0]) - first_loss) > 1e-5
    alternatives = [action for action, _ in step.space.structure.commands
                    if action != step.action and len(action) == len(step.action or ())]
    assert alternatives
    different_action = replace(step, action=alternatives[0])
    changed_action = compute((different_action, step), seed=17, compiled=True)
    expected_action = compute((different_action, step), seed=17, compiled=False)
    np.testing.assert_allclose(np.array(changed_action[0][0]), np.array(expected_action[0][0]),
                               atol=tolerance, rtol=tolerance)
    model.scene_input.weight = model.scene_input.weight + .05
    live_weights = compute((step, step), seed=3, compiled=True)
    expected_live = compute((step, step), seed=3, compiled=False)
    np.testing.assert_allclose(np.array(live_weights[0][0]), np.array(expected_live[0][0]),
                               atol=tolerance, rtol=tolerance)
    assert abs(float(live_weights[0][0]) - first_loss) > 1e-5
    kernels = runtime.report()['kernels']
    assert isinstance(kernels, list)
    assert {kernel['scope'] for kernel in kernels} == {'scene', 'trace', 'flow'}
    # Ordinary card choices, changing fields, noise and weights reuse a bucket.
    assert all(kernel['calls'] >= 4 for kernel in kernels)
    assert tuple(kernel['traces'] for kernel in kernels) == initial_traces


@pytest.mark.parametrize('sample', [False, True])
def test_global_session_batches_history_projection_rng_and_branch_rollback(sample: bool) -> None:
    step = decision()
    eager, global_model = model_for(step), model_for(step)
    runtime = configure_execution(global_model, 'global')
    expected = [PolicySession(eager, seed=20 + index) for index in range(3)]
    actual = [PolicySession(global_model, seed=20 + index) for index in range(3)]
    for _ in range(2):
        actions, scores = PolicySession.act_batch(expected, [step.observation] * 3,
                                                   [step.space] * 3, sample=sample)
        compiled_actions, compiled_scores = PolicySession.act_batch(actual, [step.observation] * 3,
                                                                     [step.space] * 3, sample=sample)
        assert compiled_actions == actions
        np.testing.assert_allclose(np.array(compiled_scores), np.array(scores), atol=2e-5, rtol=2e-5)
        for compiled, ordinary in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.array(compiled.key), np.array(ordinary.key))
            assert compiled.history_length == ordinary.history_length
    before = np.array(actual[0].key)
    with actual[0].branch():
        actual[0].act(step.observation, step.space)
        assert actual[0].history_length == 3
    assert actual[0].history_length == 2
    np.testing.assert_array_equal(np.array(actual[0].key), before)
    actual[0].crop(1)
    expected[0].crop(1)
    compiled_action, compiled_score = actual[0].sample(step.observation, step.space)
    action, score = expected[0].sample(step.observation, step.space)
    assert compiled_action == action
    np.testing.assert_allclose(np.array(compiled_score), np.array(score), atol=2e-5, rtol=2e-5)
    kernels = runtime.report()['kernels']
    assert isinstance(kernels, list)
    assert {kernel['method'] for kernel in kernels} >= {
        'scene_core/forward', 'online_history_arrays', 'prepare_arrays', 'generation_step_arrays', 'finish_generation_arrays',
        'commit_actions_arrays'}
    assert {kernel['scope'] for kernel in kernels} == {'scene', 'global'}


def test_global_history_indices_reset_and_padding_are_dynamic_within_one_bucket() -> None:
    step = decision()
    ordinary, compiled = model_for(step), model_for(step)
    runtime = configure_execution(compiled, 'global')
    examples = (([(step, step)], 0, False), ([(step,), (step,)], 2, False),
                ([(step, step)], 0, True))
    for trajectories, padding, last_action in examples:
        expected = ordinary.trajectory_features(trajectories, chunk_size=2, padding=padding,
            include_last_action=last_action, recompute=True)
        actual = compiled.trajectory_features(trajectories, chunk_size=2, padding=padding,
            include_last_action=last_action, recompute=True)
        for first, second in zip(actual.decisions, expected.decisions, strict=True):
            np.testing.assert_allclose(np.array(first.state), np.array(second.state),
                                       atol=2e-5, rtol=2e-5)
        for actual_layer, expected_layer in zip(actual.history, expected.history, strict=True):
            np.testing.assert_allclose(np.array(actual_layer.memory), np.array(expected_layer.memory),
                                       atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(np.array(actual_layer.convolution), np.array(expected_layer.convolution),
                                       atol=2e-5, rtol=2e-5)
    kernels = runtime.report()['kernels']
    assert isinstance(kernels, list)
    assert {kernel['scope'] for kernel in kernels} == {'scene', 'trace'}
    by_name = {kernel['method']: kernel for kernel in kernels}
    assert by_name['scene_core/forward']['calls'] == 3
    assert by_name['bounded_chunk/forward']['calls'] == 6
    assert by_name['scene_core/forward']['traces'] == 1
    assert by_name['bounded_chunk/forward']['traces'] == 1


def test_online_flow_batches_same_capacity_decisions_and_preserves_individual_random_streams() -> None:
    step = decision()
    model = model_for(step)
    runtime = configure_execution(model, 'global')
    singles = [PolicySession(model, seed=130 + index) for index in range(8)]
    batched = [PolicySession(model, seed=130 + index) for index in range(8)]
    for sample in (False, True):
        expected = [session.sample(step.observation, step.space) if sample else
                    (session.act(step.observation, step.space), mx.array(0.)) for session in singles]
        before = sum(kernel['calls'] for kernel in runtime.report()['kernels']
                     if kernel['method'] == 'prepare_arrays')
        actions, scores = PolicySession.act_batch(batched, [step.observation] * 8,
                                                   [step.space] * 8, sample=sample)
        after = sum(kernel['calls'] for kernel in runtime.report()['kernels']
                    if kernel['method'] == 'prepare_arrays')
        # The numerical preparation boundary is observable compiler accounting:
        # one same-capacity group must retain batch work instead of eight solves.
        assert after - before == 1
        assert actions == [action for action, _ in expected]
        if sample:
            np.testing.assert_allclose(np.asarray(scores),
                np.asarray(mx.stack([score for _, score in expected])), atol=3e-5, rtol=3e-5)
        for individual, grouped in zip(singles, batched, strict=True):
            np.testing.assert_array_equal(np.asarray(grouped.key), np.asarray(individual.key))
            assert grouped.history_length == individual.history_length


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_mixed_generation_groups_and_reordering_keep_each_sessions_single_decision_stream(
        dtype: mx.Dtype) -> None:
    from tests.policy.test_mlx_special_actions import (
        crystal_decision,
        selection_decision,
        special_model,
    )
    from tests.policy.test_mlx_unordered_actions import large_unordered_decision

    steps = (decision(), crystal_decision(), selection_decision(), large_unordered_decision(7))
    model = special_model(steps)
    model.set_compute_dtype(dtype)
    configure_execution(model, 'global')
    singles = [PolicySession(model, seed=51 + index) for index in range(len(steps))]
    batched = [PolicySession(model, seed=51 + index) for index in range(len(steps))]
    for order in ((0, 1, 2, 3), (3, 1, 0, 2)):
        expected = [session.sample(step.observation, step.space)
                    for session, step in zip(singles, steps, strict=True)]
        actions, scores = PolicySession.act_batch([batched[index] for index in order],
            [steps[index].observation for index in order], [steps[index].space for index in order],
            sample=True)
        assert actions == [expected[index][0] for index in order]
        tolerance = .015 if dtype == mx.bfloat16 else 3e-5
        np.testing.assert_allclose(np.asarray(scores),
            np.asarray(mx.stack([expected[index][1] for index in order])),
            atol=tolerance, rtol=tolerance)
        for individual, grouped in zip(singles, batched, strict=True):
            np.testing.assert_array_equal(np.asarray(grouped.key), np.asarray(individual.key))
            assert grouped.history_length == individual.history_length
