"""Muon retains decoupled decay and both configured learning-rate adjustments."""

import mlx.core as mx
import numpy as np
import pytest

from training.mlx_optimizers import DecoupledMuon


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
