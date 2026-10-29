"""Hand-worked MLX complete-action IQL and MC numerical contracts."""

import mlx.core as mx
import numpy as np
import pytest

from policy.iql import TwinQHead, ValueHead, finite_many, iql_losses, mc_losses, parameter_arrays


def example(q: mx.array, v: mx.array, rewards: mx.array, next_values: mx.array,
            target: mx.array) -> mx.array:
    result = iql_losses(q, q, v, rewards=rewards, next_values=next_values,
        target_q1=target, target_q2=target + 1,
        td_valid=mx.array([True, True, True, True]),
        terminated=mx.array([False, True, False, False]),
        has_successor=mx.array([True, False, False, True]))
    return result.q.mean() + result.v.mean()


def test_iql_terminal_unknown_successor_and_stopped_targets() -> None:
    q = mx.array([0., 0., float('nan'), 0.])
    rewards = mx.array([1., 2., float('nan'), 3.])
    next_values = mx.array([4., float('nan'), float('nan'), 5.])
    target = mx.array([2., 2., float('nan'), 6.])
    result = iql_losses(q, q, q, rewards=rewards, next_values=next_values,
        target_q1=target, target_q2=target + 1,
        td_valid=mx.array([True] * 4), terminated=mx.array([False, True, False, False]),
        has_successor=mx.array([True, False, False, True]))
    np.testing.assert_array_equal(np.array(result.td_targets), [5., 2., 0., 8.])
    assert result.q.count == result.v.count == 3
    assert float(result.q.loss_sum) == 186.
    np.testing.assert_allclose(float(result.v.loss_sum), 30.8, rtol=1e-6)
    assert float(result.advantage_weights[2]) == 1.
    gradients = mx.grad(example, argnums=(0, 1, 2, 3, 4))(q, q, rewards, next_values, target)
    assert float(gradients[0][2]) == float(gradients[1][2]) == 0.
    for gradient in gradients[2:]:
        np.testing.assert_array_equal(np.array(gradient), 0.)


def test_reward_mean_and_value_expectile_have_independent_stationary_points() -> None:
    def objective(q: mx.array, v: mx.array) -> mx.array:
        result = iql_losses(mx.broadcast_to(q, (2,)), mx.broadcast_to(q, (2,)),
            mx.broadcast_to(v, (2,)), rewards=mx.array([0., 2.]), next_values=mx.zeros(2),
            target_q1=mx.array([0., 2.]), target_q2=mx.array([1., 3.]),
            td_valid=mx.array([True, True]), terminated=mx.array([True, True]),
            has_successor=mx.array([False, False]))
        return result.q.mean() + result.v.mean()
    q, v = mx.array(1.), mx.array(1.4)
    gradients = mx.grad(objective, argnums=(0, 1))(q, v)
    np.testing.assert_allclose([float(value) for value in gradients], 0., atol=1e-7)
    assert float(objective(q, v)) < float(objective(q + .1, v))
    assert float(objective(q, v)) < float(objective(q, v - .1))


def test_mc_is_trajectory_balanced_and_microbatch_gradients_are_additive() -> None:
    returns = mx.array([2., 0., 0., 0., float('nan')])
    valid = mx.array([True, True, True, True, False])
    lengths = mx.array([1, 3, 3, 3, 0])
    def objective(q: mx.array, target: mx.array, split: bool) -> mx.array:
        parts = (slice(0, 2), slice(2, None)) if split else (slice(None),)
        terms = [mc_losses(q[part], q[part], q[part], target[part], valid=valid[part],
                           trajectory_lengths=lengths[part]) for part in parts]
        count = sum(term.q.count for term in terms)
        return sum((term.q.mean(count) + term.v.mean(count) for term in terms), mx.array(0.))
    q = mx.zeros(5)
    full = mc_losses(q, q, q, returns, valid=valid, trajectory_lengths=lengths)
    assert full.valid_count == 4 and abs(float(full.q.count) - 2.) < 1e-6
    assert float(full.q.mean()) == 4. and float(full.v.mean()) == 2.
    expected = mx.grad(lambda prediction, target: objective(prediction, target, False), argnums=(0, 1))(q, returns)
    actual = mx.grad(lambda prediction, target: objective(prediction, target, True), argnums=(0, 1))(q, returns)
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_allclose(np.array(left), np.array(right), atol=1e-7)
    np.testing.assert_array_equal(np.array(actual[1]), 0.)


def test_iql_clipping_empty_masks_and_nonfinite_active_inputs() -> None:
    common = dict(td_valid=mx.array([True, True]), terminated=mx.array([True, True]),
                  has_successor=mx.array([False, False]), next_values=mx.zeros(2), rewards=mx.zeros(2))
    result = iql_losses(mx.zeros(2), mx.zeros(2), mx.zeros(2),
                        target_q1=mx.array([-1000., 1000.]), target_q2=mx.array([-999., 1001.]),
                        td_valid=common['td_valid'], terminated=common['terminated'],
                        has_successor=common['has_successor'], next_values=common['next_values'], rewards=common['rewards'])
    np.testing.assert_allclose(np.array(result.advantage_weights), [.2, 5.], rtol=1e-6)
    def empty(q: mx.array) -> mx.array:
        losses = iql_losses(q, q, q, rewards=q, next_values=q, target_q1=q, target_q2=q,
            td_valid=mx.array([False]), terminated=mx.array([False]), has_successor=mx.array([False]))
        assert losses.q.count == 0 and float(losses.advantage_weights[0]) == 1.
        return losses.q.mean() + losses.v.mean()
    bad = mx.array([float('nan')])
    assert float(empty(bad)) == float(mx.grad(empty)(bad)[0]) == 0.
    for field in ('q1', 'q2', 'values', 'rewards', 'next_values', 'target_q1', 'target_q2'):
        tensors = {name: mx.zeros(1) for name in
                   ('q1', 'q2', 'values', 'rewards', 'next_values', 'target_q1', 'target_q2')}
        tensors[field] = bad
        losses = iql_losses(tensors['q1'], tensors['q2'], tensors['values'], rewards=tensors['rewards'],
                       next_values=tensors['next_values'], target_q1=tensors['target_q1'],
                       target_q2=tensors['target_q2'], td_valid=mx.array([True]), terminated=mx.array([False]),
                       has_successor=mx.array([True]))
        with pytest.raises(ValueError, match='nonfinite'):
            finite_many([('Q loss', losses.q.loss_sum), ('V loss', losses.v.loss_sum)])
    with pytest.raises(ValueError, match='nonfinite Q loss'):
        losses = iql_losses(mx.array([1e30]), mx.zeros(1), mx.zeros(1), rewards=mx.zeros(1),
            next_values=mx.zeros(1), target_q1=mx.zeros(1), target_q2=mx.zeros(1),
            td_valid=mx.array([True]), terminated=mx.array([True]), has_successor=mx.array([False]))
        finite_many([('Q loss', losses.q.loss_sum)])


def test_iql_microbatch_gradients_and_advantage_weights_stop_all_label_gradients() -> None:
    def objective(q: mx.array, v: mx.array, split: bool) -> mx.array:
        parts = (slice(0, 1), slice(1, None)) if split else (slice(None),)
        terms = [iql_losses(q[part], q[part] + 1, v[part],
            rewards=mx.array([0., 1., 2., 3.])[part], next_values=mx.zeros(q[part].shape),
            target_q1=q[part] + 2, target_q2=q[part] + 1,
            td_valid=mx.array([True, False, True, True])[part],
            terminated=mx.array([True] * 4)[part], has_successor=mx.array([False] * 4)[part],
            tau=.8, gamma=.5) for part in parts]
        count = sum(term.q.count for term in terms)
        assert count == 3
        return sum((term.q.mean(count) + term.v.mean(count) for term in terms), mx.array(0.))
    q, v = mx.array([.5, 1., 2., 3.]), mx.array([.1, .2, .3, .4])
    full = mx.grad(lambda first, value: objective(first, value, False), argnums=(0, 1))(q, v)
    split = mx.grad(lambda first, value: objective(first, value, True), argnums=(0, 1))(q, v)
    for actual, expected in zip(split, full, strict=True):
        np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-7)
    def weights(q: mx.array, v: mx.array) -> mx.array:
        return iql_losses(q, q, v, rewards=q, next_values=q, target_q1=q, target_q2=q,
            td_valid=mx.array([True] * 4), terminated=mx.array([True] * 4),
            has_successor=mx.array([False] * 4)).advantage_weights.sum()
    for gradient in mx.grad(weights, argnums=(0, 1))(q, v):
        np.testing.assert_array_equal(np.array(gradient), 0.)


def test_both_q_readouts_backpropagate_through_state_and_complete_tail_action() -> None:
    mx.random.seed(4)
    critic = TwinQHead(4, 3, hidden_dimension=8)
    states, actions = mx.random.normal((2, 4)), mx.random.normal((2, 3))
    predicted = critic(states, actions)
    assert not np.array_equal(np.array(predicted.q1), np.array(predicted.q2))
    for head in ('q1', 'q2'):
        gradients = mx.grad(lambda state, action: getattr(critic(state, action), head).sum(),
                            argnums=(0, 1))(states, actions)
        for gradient in gradients:
            assert bool(mx.all(mx.sum(mx.abs(gradient), axis=-1) > 0))


def test_default_critics_have_independent_256_wide_fp32_readouts() -> None:
    value = ValueHead(768)
    critic = TwinQHead(768, 768)
    expected_shapes = {
        'input.weight': (256, 768), 'input.bias': (256,),
        'output.weight': (1, 256), 'output.bias': (1,),
    }
    assert {name: array.shape for name, array in parameter_arrays(value).items()} == expected_shapes
    expected_shapes['input.weight'] = (256, 1536)
    assert {name: array.shape for name, array in parameter_arrays(critic.q1).items()} == expected_shapes
    assert {name: array.shape for name, array in parameter_arrays(critic.q2).items()} == expected_shapes
    assert all(parameter_arrays(critic.q1)[name] is not array
               for name, array in parameter_arrays(critic.q2).items())
    states = mx.ones((2, 768), dtype=mx.bfloat16)
    predicted = critic(states, states)
    assert predicted.q1.shape == predicted.q2.shape == value(states).shape == (2,)
    assert predicted.q1.dtype == predicted.q2.dtype == value(states).dtype == mx.float32


def test_value_readout_is_linear_silu_linear_with_unbounded_scalar_output() -> None:
    value = ValueHead(3, hidden=2)
    value.input.weight = mx.array([[1., 2., 3.], [-1., -2., -3.]])
    value.input.bias = mx.array([.5, -.5])
    value.output.weight = mx.array([[2., -1.]])
    value.output.bias = mx.array([-10.])
    states = mx.array([[1., 0., 0.], [0., 1., 0.]], dtype=mx.bfloat16)
    projected = np.array([[1.5, -1.5], [2.5, -2.5]])
    expected = (projected / (1 + np.exp(-projected))) @ np.array([2., -1.]) - 10
    np.testing.assert_allclose(np.array(value(states)), expected, atol=1e-6)
    assert bool(mx.all(value(states) < 0))


def test_mc_fractional_trajectory_mass_is_not_rounded_up() -> None:
    loss = mc_losses(mx.zeros(1), mx.zeros(1), mx.zeros(1), mx.array([2.]),
        valid=mx.array([True]), trajectory_lengths=mx.array([3]))
    assert float(loss.q.mean()) == pytest.approx(8.)
    assert float(loss.v.mean()) == pytest.approx(4.)
