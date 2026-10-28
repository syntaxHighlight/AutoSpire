"""Muon retains decoupled decay and both configured learning-rate adjustments."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from training.mlx_optimizers import DecoupledMuon, PerParameterAdamW


@pytest.mark.parametrize('shape', [(2, 3), (3, 2)])
@pytest.mark.parametrize('adjustment', ['original', 'match_rms_adamw'])
def test_muon_two_updates_match_independent_recurrence(
    shape: tuple[int, int], adjustment: str,
) -> None:
    initial = np.arange(1, 7, dtype=np.float32).reshape(shape) / 10
    expected = initial.copy()
    momentum = np.zeros_like(initial)
    optimizer = DecoupledMuon(.03, momentum=.9, weight_decay=.2, adjust_lr_fn=adjustment)
    parameters = {'weight': mx.array(initial)}
    for gradient in (initial[::-1].copy(), initial * -.7 + .1):
        momentum = .9 * momentum + .1 * gradient
        direction = .1 * gradient + .9 * momentum
        transposed = shape[0] > shape[1]
        matrix = direction.T if transposed else direction
        matrix = matrix / (np.linalg.norm(matrix) + 1e-7)
        for _ in range(5):
            gram = matrix @ matrix.T
            matrix = 3.4445 * matrix + (-4.7750 * gram + 2.0315 * gram @ gram) @ matrix
        direction = matrix.T if transposed else matrix
        ratio = (max(1, shape[0] / shape[1]) ** .5 if adjustment == 'original'
                 else .2 * max(shape) ** .5)
        expected = expected * (1 - .03 * .2) - .03 * ratio * direction
        parameters = optimizer.apply_gradients({'weight': mx.array(gradient)}, parameters)
        mx.eval(parameters, optimizer.state)
        np.testing.assert_allclose(np.asarray(parameters['weight']), expected, rtol=2e-5, atol=2e-6)


def test_muon_zero_gradient_only_decays_and_rejects_nonmatrix() -> None:
    optimizer = DecoupledMuon(.1, weight_decay=.2)
    result = optimizer.apply_gradients({'weight': mx.zeros((2, 3))}, {'weight': mx.ones((2, 3))})
    np.testing.assert_allclose(np.asarray(result['weight']), .98, rtol=1e-6)
    with pytest.raises(ValueError, match='matrix'):
        DecoupledMuon(.1).apply_gradients({'bias': mx.zeros((3,))}, {'bias': mx.ones((3,))})


def test_late_adamw_head_first_update_matches_fresh_optimizer_at_current_learning_rate() -> None:
    from mlx.optimizers import AdamW

    optimizer = PerParameterAdamW(.02, weight_decay=.2)
    parameters = {'shared': mx.array([.5, -.7]), 'head': mx.array([.3, -.2])}
    optimizer.init(parameters)
    for _ in range(3):
        parameters.update(optimizer.apply_gradients({'shared': mx.array([.4, .1])}, parameters))
    optimizer.learning_rate = .005
    updated = optimizer.apply_gradients({'head': mx.array([-.2, .6])}, parameters)
    fresh = AdamW(.005, weight_decay=.2, bias_correction=True)
    expected = fresh.apply_gradients({'head': mx.array([-.2, .6])}, {'head': parameters['head']})
    np.testing.assert_allclose(np.asarray(updated['head']), np.asarray(expected['head']),
                               rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('algorithm', ['adamw', 'muon'])
def test_later_list_module_gets_state_without_resetting_existing_history(algorithm: str) -> None:
    optimizer = (PerParameterAdamW(.02, weight_decay=.2) if algorithm == 'adamw'
                 else DecoupledMuon(.02, weight_decay=.2))
    first = {'layers': [{'weight': mx.array([[.3, -.2], [.7, .1]])}]}
    initial = mx.array([[.6, -.1], [.2, -.8]])
    parameters = {'layers': [first['layers'][0], {'weight': initial}]}
    optimizer.apply_gradients(first, parameters)
    previous = optimizer.state['layers'][0]['weight'].copy()
    later = {'layers': [{}, {'weight': mx.array([[.1, -.2], [.3, .4]])}]}
    updated = optimizer.apply_gradients(later, parameters)
    mx.eval(updated, optimizer.state)
    assert not np.array_equal(np.asarray(updated['layers'][1]['weight']), np.asarray(initial))
    for field, value in previous.items():
        np.testing.assert_array_equal(np.asarray(optimizer.state['layers'][0]['weight'][field]),
                                      np.asarray(value))


def test_freeze_unfreeze_preserves_adamw_history_and_skips_decay() -> None:
    from mlx.nn.layers.linear import Linear
    from mlx.optimizers import AdamW

    model = Linear(2, 1)
    model.update({'weight': mx.array([[.2, -.5]]), 'bias': mx.array([.7])})
    optimizer = PerParameterAdamW(.02, weight_decay=.4)
    reference = AdamW(.02, weight_decay=.4, bias_correction=True)
    expected = {'bias': model.bias}
    first = mx.array([-.3])
    optimizer.update(model, {'bias': first})
    expected.update(reference.apply_gradients({'bias': first}, expected))
    before = np.asarray(model.bias).copy()
    state = optimizer.state['bias'].copy()
    for _ in range(3):
        optimizer.update(model, {'weight': mx.array([[.1, -.2]])})
    np.testing.assert_array_equal(np.asarray(model.bias), before)
    for field, value in state.items():
        np.testing.assert_array_equal(np.asarray(optimizer.state['bias'][field]), np.asarray(value))
    second = mx.array([.6])
    optimizer.update(model, {'bias': second})
    expected.update(reference.apply_gradients({'bias': second}, expected))
    np.testing.assert_allclose(np.asarray(model.bias), np.asarray(expected['bias']),
                               rtol=1e-6, atol=1e-7)
    assert int(optimizer.state['bias']['updates']) == 2
    assert int(optimizer.state['weight']['updates']) == 3
    assert int(optimizer.step) == 5


def test_adamw_schedule_uses_global_updates_while_bias_correction_uses_parameter_updates() -> None:
    from mlx.optimizers import AdamW

    optimizer = PerParameterAdamW(lambda step: mx.array(.04) / (step + 1), weight_decay=.2)
    parameters = {'shared': mx.array([.2, -.7]), 'head': mx.array([.5, -.3])}
    for _ in range(2):
        parameters.update(optimizer.apply_gradients({'shared': mx.array([.1, .2])}, parameters))
    gradient = {'head': mx.array([-.4, .3])}
    parameters.update(optimizer.apply_gradients(gradient, parameters))
    expected = {'head': mx.array([.5, -.3])}
    reference = AdamW(.04 / 3, weight_decay=.2, bias_correction=True)
    expected.update(reference.apply_gradients(gradient, expected))
    np.testing.assert_allclose(np.asarray(parameters['head']), np.asarray(expected['head']),
                               rtol=1e-6, atol=1e-7)
    assert int(optimizer.step) == 3
    assert int(optimizer.state['head']['updates']) == 1
    assert float(optimizer.learning_rate) == pytest.approx(.04 / 3)


@pytest.mark.parametrize('algorithm', ['adamw', 'muon'])
def test_state_save_restore_keeps_next_sparse_update_and_frozen_list_history(
    tmp_path: Path, algorithm: str,
) -> None:
    from mlx.utils import tree_flatten, tree_unflatten

    optimizer = (PerParameterAdamW(.02, weight_decay=.2) if algorithm == 'adamw'
                 else DecoupledMuon(.02, weight_decay=.2))
    parameters = {'layers': [{'weight': mx.array([[.3, -.2], [.7, .1]])},
                              {'weight': mx.array([[.6, -.1], [.2, -.8]])}]}
    gradients = {'layers': [{'weight': mx.array([[.1, -.2], [.3, .4]])},
                             {'weight': mx.array([[.2, .3], [-.5, .1]])}]}
    parameters = optimizer.apply_gradients(gradients, parameters)
    mx.eval(parameters, optimizer.state)
    saved = tmp_path / 'optimizer.npz'
    mx.savez(str(saved), **dict(tree_flatten(optimizer.state)))
    restored = (PerParameterAdamW(.02, weight_decay=.2) if algorithm == 'adamw'
                else DecoupledMuon(.02, weight_decay=.2))
    loaded = mx.load(str(saved))
    assert isinstance(loaded, dict)
    restored.state = tree_unflatten(list(loaded.items()))
    next_gradient = {'layers': [{'weight': mx.array([[-.3, .2], [.1, -.2]])}]}
    # The gradient tree is shorter than the state list. Its missing tail must
    # retain the saved state, not be reinitialized, shortened, or decayed.
    expected = optimizer.apply_gradients(next_gradient, parameters)
    actual = restored.apply_gradients(next_gradient, parameters)
    mx.eval(expected, actual, optimizer.state, restored.state)
    for (name, left), (other, right) in zip(tree_flatten(expected), tree_flatten(actual), strict=True):
        assert name == other
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    expected_state: dict[str, mx.array] = dict(tree_flatten(optimizer.state))
    actual_state: dict[str, mx.array] = dict(tree_flatten(restored.state))
    assert expected_state.keys() == actual_state.keys()
    for name, value in expected_state.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(actual_state[name]))


def test_native_multioptimizer_keeps_empty_group_schedule_and_parameter_age_separate() -> None:
    from mlx.optimizers import AdamW
    from mlx.optimizers.optimizers import MultiOptimizer

    adamw = PerParameterAdamW(lambda step: mx.array(.03) / (step + 1), weight_decay=.2)
    optimizer = MultiOptimizer([DecoupledMuon(.02), adamw], [lambda name, _: name == 'shared'])
    parameters = {'shared': mx.ones((2, 2)), 'head': mx.array([.2, -.3])}
    for _ in range(2):
        parameters.update(optimizer.apply_gradients({'shared': mx.ones((2, 2)) * .1}, parameters))
    updated = optimizer.apply_gradients({'head': mx.array([-.2, .7])}, parameters)
    reference = AdamW(.01, weight_decay=.2, bias_correction=True)
    expected = reference.apply_gradients({'head': mx.array([-.2, .7])}, parameters)
    np.testing.assert_allclose(np.asarray(updated['head']), np.asarray(expected['head']),
                               rtol=1e-6, atol=1e-7)
    assert int(adamw.step) == 3
    assert int(adamw.state['head']['updates']) == 1
