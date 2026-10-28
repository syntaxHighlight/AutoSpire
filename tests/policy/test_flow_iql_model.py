"""Shared MLX features preserve action causality and independent complete Q targets."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from encoding.vocabulary import Vocabulary
from policy.flow_iql import FlowIQLModel
from tests.policy.test_mlx_policy import decision, model_for
from tests.policy.test_mlx_unordered_actions import unordered_decision


def test_value_is_pre_action_q_reads_tail_and_target_covers_full_history() -> None:
    step = decision()
    model = FlowIQLModel(model_for(step).vocabulary, model_for(step).policy_config)
    alternative = next(action for action in step.space.commands if action != step.action)
    features = model.features([(step, step)])
    changed = model.features([(replace(step, action=alternative), replace(step, action=alternative))])
    # Independent batched Scene reductions may differ by FP32 rounding.
    np.testing.assert_allclose(np.array(model.predict_v(features)[0]),
                               np.array(model.predict_v(changed)[0]), atol=2e-6, rtol=2e-6)
    assert not np.allclose(np.array(model.predict_q(features).q1[0]), np.array(model.predict_q(changed).q1[0]))
    assert not np.allclose(np.array(model.predict_v(features)[1]), np.array(model.predict_v(changed)[1]))
    assert model.predict_q(features).q1.shape == (2,)
    ema = model.make_q_target(rate=.5)
    expected = model.predict_q(features)
    actual = ema.target.predict_q(ema.target.features([(step, step)]))
    np.testing.assert_allclose(np.array(actual.q1), np.array(expected.q1), atol=1e-6)
    np.testing.assert_allclose(np.array(actual.q2), np.array(expected.q2), atol=1e-6)
    assert not any('flow.' in name or 'value_head.' in name for name in ema.parameter_arrays())
    trainable = ema.target.trainable_parameters()  # type: ignore[no-untyped-call]  # Native tree API.
    assert not tree_flatten(trainable)
    initial = dict(ema.parameter_arrays())
    model.load_weights([(name, value + .01) for name, value in model.parameter_arrays().items()])
    ema.update(model, optimizer_step_succeeded=False)
    assert ema.update_count == 0
    ema.update(model, optimizer_step_succeeded=True)
    assert ema.update_count == 1
    for name, value in ema.parameter_arrays().items():
        np.testing.assert_allclose(np.array(value), np.array(initial[name] + .005), atol=1e-6, err_msg=name)
    updated = ema.target.predict_q(ema.target.features([(step, step)]))
    assert not np.allclose(np.array(updated.q1), np.array(actual.q1))


def test_q_and_history_use_the_same_unordered_action_semantics() -> None:
    step = unordered_decision()
    assert step.action is not None
    shape = model_for(decision()).policy_config
    model = FlowIQLModel(Vocabulary.from_observations([step.observation]), shape)
    reverse = (step.action[0], *reversed(step.action[1:-1]), 'finish')
    expected = model.features([(step, step)])
    changed = model.features([(replace(step, action=reverse), replace(step, action=reverse))])
    np.testing.assert_allclose(np.array(model.predict_v(changed)), np.array(model.predict_v(expected)), atol=2e-6)
    np.testing.assert_allclose(np.array(model.predict_q(changed).q1), np.array(model.predict_q(expected).q1), atol=2e-6)
    assert bool(mx.all(mx.isfinite(model.predict_q(changed).q2)))


def test_nonfinite_ema_source_leaves_all_target_features_and_count_unchanged() -> None:
    import pytest

    step = decision()
    base = model_for(step)
    model = FlowIQLModel(base.vocabulary, base.policy_config)
    ema = model.make_q_target(rate=.2)
    before = {name: np.array(value) for name, value in ema.parameter_arrays().items()}
    model.policy.scene_input.weight = model.policy.scene_input.weight + .1
    model.q_head.q2.output.weight = mx.full(model.q_head.q2.output.weight.shape, float('nan'))
    with pytest.raises(ValueError, match='nonfinite'):
        ema.update(model, optimizer_step_succeeded=True)
    assert ema.update_count == 0
    for name, value in ema.parameter_arrays().items():
        np.testing.assert_array_equal(np.array(value), before[name])


def test_ordered_unknown_and_crystal_q_keep_complete_action_identity() -> None:
    from tests.policy.test_mlx_special_actions import (
        native_crystal_decision,
        selection_decision,
        special_model,
    )

    for order in ('ordered', 'unknown'):
        step = selection_decision(order)
        assert step.action is not None
        base = special_model((step,))
        model = FlowIQLModel(base.vocabulary, base.policy_config)
        reverse = (step.action[0], *reversed(step.action[1:-1]), 'finish')
        expected = model.features([(step,)])
        changed = model.features([(replace(step, action=reverse),)])
        np.testing.assert_allclose(np.array(model.predict_v(expected)),
                                   np.array(model.predict_v(changed)), atol=2e-6, rtol=2e-6)
        assert not np.allclose(np.array(model.predict_q(expected).q1), np.array(model.predict_q(changed).q1))
    step = native_crystal_decision()
    base = special_model((step,))
    model = FlowIQLModel(base.vocabulary, base.policy_config)
    alternative = next(action for action in step.space.commands if action != step.action)
    expected = model.features([(step,)])
    changed = model.features([(replace(step, action=alternative),)])
    np.testing.assert_allclose(np.array(model.predict_v(expected)),
                                   np.array(model.predict_v(changed)), atol=2e-6, rtol=2e-6)
    assert not np.allclose(np.array(model.predict_q(expected).q1), np.array(model.predict_q(changed).q1))
