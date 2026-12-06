"""Independent float64 recurrence and analytic VJP protect the FP32 scan."""

import mlx.core as mx
import numpy as np
import pytest
from numpy.typing import NDArray

from kernels.mlx_affine_scan import affine_scan


def _oracle(gate: mx.array, candidate: mx.array, state: mx.array,
            reset: mx.array, valid: mx.array, cotangent: mx.array
            ) -> tuple[NDArray[np.float64], ...]:
    # This oracle neither calls a production scan nor differentiates MLX code.
    g, c, initial, dh = (np.asarray(value).astype(np.float64)
                         for value in (gate, candidate, state, cotangent))
    restart, active = np.asarray(reset), np.asarray(valid)
    a = np.exp(-np.logaddexp(0., g))
    z = np.exp(-np.logaddexp(0., -g))
    sigmoid_c = np.exp(-np.logaddexp(0., -c))
    p = np.where(c >= 0, c + .5, sigmoid_c)
    hidden = np.empty_like(g)
    previous = initial.copy()
    for time in range(g.shape[1]):
        carry = np.where(restart[:, time, None], 0., previous)
        update = z[:, time] * p[:, time] + a[:, time] * carry
        previous = np.where(active[:, time, None], update, previous)
        hidden[:, time] = previous
    dg, dc = np.zeros_like(g), np.zeros_like(c)
    adjoint = np.zeros_like(initial)
    for time in reversed(range(g.shape[1])):
        adjoint += dh[:, time]
        carry = initial if time == 0 else hidden[:, time - 1]
        carry = np.where(restart[:, time, None], 0., carry)
        dg[:, time] = np.where(active[:, time, None],
            adjoint * z[:, time] * a[:, time] * (p[:, time] - carry), 0.)
        dc[:, time] = np.where(active[:, time, None], adjoint * z[:, time] * np.where(
            c[:, time] >= 0, 1., sigmoid_c[:, time] * (1. - sigmoid_c[:, time])), 0.)
        adjoint *= np.where(active[:, time, None],
                            np.where(restart[:, time, None], 0., a[:, time]), 1.)
    return hidden, dg, dc, adjoint


def _assert_oracle(gate: mx.array, candidate: mx.array, state: mx.array,
                   reset: mx.array, valid: mx.array, cotangent: mx.array) -> None:
    expected = _oracle(gate, candidate, state, reset, valid, cotangent)
    outputs, gradients = mx.vjp(lambda g, c, s: affine_scan(g, c, s, reset, valid),
                                [gate, candidate, state], [cotangent])
    for actual, reference in zip([outputs[0], *gradients], expected, strict=True):
        assert actual.dtype == mx.float32
        assert np.isfinite(np.asarray(actual)).all()
        np.testing.assert_allclose(np.asarray(actual), reference, atol=3e-5, rtol=5e-4)


@pytest.mark.parametrize('length', [1, 2, 7, 64, 65, 129, 1025])
@pytest.mark.parametrize('masks', ['no-reset', 'reset-padding', 'all-padding'])
@pytest.mark.parametrize('final_only', [False, True])
def test_hidden_and_all_three_vjps_match_independent_oracle(
    length: int, masks: str, final_only: bool,
) -> None:
    shape = (2, length, 8)
    gate = mx.broadcast_to(mx.array([-1000., -40., -8., 0., 8., 40., 1000., 1.]), shape)
    candidate = mx.broadcast_to(mx.array([-1000., -10., -.001, 0., .001, 1., 1e4, 1.]),
                                shape)
    state = mx.array([[1., -.5, .25, 1.5, -1., .5, .75, 2.]] * 2)
    valid = mx.ones((2, length), mx.bool_)
    reset = mx.zeros((2, length), mx.bool_)
    if masks == 'reset-padding':
        time = mx.arange(length)[None]
        valid = mx.broadcast_to((time % 5 != 2) & (time < max(1, length - 3)), (2, length))
        reset = mx.broadcast_to(time % 11 == 3, (2, length)) | ~valid
    elif masks == 'all-padding':
        reset, valid = ~reset, ~valid
    rng = np.random.default_rng(802 + length)
    cotangent = mx.array(rng.normal(size=shape).astype(np.float32))
    if final_only:
        cotangent = mx.where(mx.arange(length)[None, :, None] == length - 1, cotangent, 0.)
    _assert_oracle(gate, candidate, state, reset, valid, cotangent)


def test_large_steady_candidate_roundoff_is_bounded_in_input_scale() -> None:
    # FP32 hidden at scale 1e4 has an ulp near 1e-3. Its use in p-previous
    # can give tiny gate VJPs that absolute 3e-5 cannot resolve. Compare all
    # outputs and analytic VJPs in units of the candidate's scale instead.
    shape = (2, 129, 1)
    gate, candidate = mx.ones(shape), mx.full(shape, 1e4)
    state = mx.ones((2, 1))
    reset = mx.broadcast_to(mx.arange(129)[None] % 11 == 3, (2, 129))
    valid = mx.broadcast_to(mx.arange(129)[None] % 5 != 2, (2, 129))
    cotangent = mx.array(np.random.default_rng(86).normal(size=shape).astype(np.float32))
    expected = _oracle(gate, candidate, state, reset, valid, cotangent)
    outputs, gradients = mx.vjp(lambda g, c, s: affine_scan(g, c, s, reset, valid),
                                [gate, candidate, state], [cotangent])
    for actual, reference in zip([outputs[0], *gradients], expected, strict=True):
        np.testing.assert_allclose(np.asarray(actual) / 1e4, reference / 1e4,
                                   atol=3e-7, rtol=5e-4)


def test_saturated_gate_gradient_does_not_cancel_to_zero() -> None:
    gate = mx.array([[[40., -40.]]])
    candidate = mx.ones_like(gate)
    state = mx.zeros((1, 2), mx.float32)
    mask = mx.ones((1, 1), mx.bool_)
    gradient = mx.grad(lambda g: affine_scan(g, candidate, state, ~mask, mask).sum())(gate)
    # Allclose's absolute tolerance would otherwise allow an incorrect zero VJP.
    reference = 1.5 * np.exp(-40.) / (1. + np.exp(-40.)) ** 2
    np.testing.assert_allclose(np.asarray(gradient), reference, atol=0., rtol=5e-5)


def test_noncontiguous_primals_masks_and_cotangent_match_oracle() -> None:
    rng = np.random.default_rng(84)
    gate, candidate = (mx.array(rng.normal(size=(2, 14, 16)).astype(np.float32))[:, ::2, ::2]
                       for _ in range(2))
    state = mx.array(rng.normal(size=(2, 16)).astype(np.float32))[:, ::2]
    reset = mx.array([[False, True] * 7, [True, False] * 7])[:, ::2]
    valid = mx.array([[True, False, False, True, True, True, True] * 2] * 2)[:, ::2]
    cotangent = mx.array(rng.normal(size=(7, 2, 8)).astype(np.float32)).transpose(1, 0, 2)
    _assert_oracle(gate, candidate, state, reset, valid, cotangent)


def test_compiled_scan_and_vjp_keep_runtime_masks_and_initial_state_live() -> None:
    rng = np.random.default_rng(85)
    gate, candidate, cotangent = (mx.array(rng.normal(size=(2, 9, 5)).astype(np.float32))
                                   for _ in range(3))
    state = mx.array(rng.normal(size=(2, 5)).astype(np.float32))
    compiled = mx.compile(affine_scan)
    gradient = mx.compile(mx.grad(lambda g, c, s, r, v:
        (affine_scan(g, c, s, r, v) * cotangent).sum(), argnums=(0, 1, 2)))
    for boundary in (3, 6):
        reset = mx.broadcast_to(mx.arange(9)[None] == boundary, (2, 9))
        valid = mx.broadcast_to(mx.arange(9)[None] != boundary - 1, (2, 9))
        initial = state + boundary
        expected = _oracle(gate, candidate, initial, reset, valid, cotangent)
        actual = compiled(gate, candidate, initial, reset, valid)
        gradients = gradient(gate, candidate, initial, reset, valid)
        for value, reference in zip([actual, *gradients], expected, strict=True):
            np.testing.assert_allclose(np.asarray(value), reference, atol=3e-5, rtol=5e-4)


@pytest.mark.parametrize('shape', [(2, 0, 4), (0, 3, 4), (2, 3, 0), (3, 4)])
def test_empty_or_non_sequence_projection_is_rejected(shape: tuple[int, ...]) -> None:
    projection = mx.zeros(shape)
    with pytest.raises(ValueError, match='nonempty'):
        affine_scan(projection, projection, mx.zeros((2, 4)),
                    mx.zeros((2, 3), mx.bool_), mx.ones((2, 3), mx.bool_))


@pytest.mark.parametrize('bad_input', ['candidate', 'state', 'reset', 'valid', 'dtype', 'mask'])
def test_invalid_kernel_shapes_and_dtypes_fail_before_dispatch(bad_input: str) -> None:
    gate, candidate = mx.zeros((2, 3, 4)), mx.zeros((2, 3, 4))
    state = mx.zeros((2, 4))
    reset, valid = mx.zeros((2, 3), mx.bool_), mx.ones((2, 3), mx.bool_)
    if bad_input == 'candidate':
        candidate = candidate[:, :2]
    elif bad_input == 'state':
        state = state[:, :3]
    elif bad_input == 'reset':
        reset = reset[:, :2]
    elif bad_input == 'valid':
        valid = valid[:, :2]
    elif bad_input == 'dtype':
        state = state.astype(mx.bfloat16)
    else:
        valid = valid.astype(mx.int32)
    with pytest.raises(ValueError, match='affine scan'):
        affine_scan(gate, candidate, state, reset, valid)


def test_cpu_context_uses_native_operations_without_changing_active_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kernels import mlx_affine_scan

    def unexpected_kernel() -> None:
        raise AssertionError('CPU scan attempted to construct a Metal kernel')

    monkeypatch.setattr(mlx_affine_scan, '_kernels', unexpected_kernel)
    original = mx.default_device()
    with mx.stream(mx.cpu):
        device = mx.default_device()
        gate, candidate = mx.zeros((1, 3, 2)), mx.ones((1, 3, 2))
        state = mx.ones((1, 2))
        reset, valid = mx.zeros((1, 3), mx.bool_), mx.ones((1, 3), mx.bool_)
        _assert_oracle(gate, candidate, state, reset, valid, mx.ones_like(gate))
        assert mx.default_device() == device
    assert mx.default_device() == original


def test_active_gpu_without_metal_matches_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    if mx.default_device().type != mx.gpu:
        pytest.skip('requires an active GPU')
    from kernels import mlx_affine_scan

    def unexpected_kernel() -> None:
        raise AssertionError('GPU scan without Metal attempted to construct a Metal kernel')

    monkeypatch.setattr(mx.metal, 'is_available', lambda: False)
    monkeypatch.setattr(mlx_affine_scan, '_kernels', unexpected_kernel)
    gate = mx.array([[[0.], [1.], [-2.]], [[1.], [0.], [-1.]]])
    candidate = mx.array([[[1.], [-2.], [3.]], [[-1.], [2.], [-3.]]])
    state = mx.array([[1.], [-1.]])
    reset = mx.array([[False, True, True], [True, False, False]])
    valid = mx.array([[True, False, True], [True, True, False]])
    device = mx.default_device()
    _assert_oracle(gate, candidate, state, reset, valid, mx.ones_like(gate))
    assert mx.default_device() == device


def test_metal_kernel_failure_is_not_replaced_by_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if mx.default_device().type != mx.gpu or not mx.metal.is_available():
        pytest.skip('requires active Metal')
    from kernels import mlx_affine_scan

    def broken_kernel() -> None:
        raise RuntimeError('intentional Metal kernel construction failure')

    monkeypatch.setattr(mlx_affine_scan, '_kernels', broken_kernel)
    mask = mx.ones((1, 1), mx.bool_)
    with pytest.raises(RuntimeError, match='intentional Metal kernel construction failure'):
        affine_scan(mx.zeros((1, 1, 1)), mx.zeros((1, 1, 1)), mx.zeros((1, 1)), ~mask, mask)


def test_metal_higher_order_gradient_is_explicitly_unsupported() -> None:
    if mx.default_device().type != mx.gpu or not mx.metal.is_available():
        pytest.skip('Only the fused Metal path restricts differentiation to first order')
    mask = mx.ones((1, 2), mx.bool_)

    def objective(gate: mx.array) -> mx.array:
        return affine_scan(gate, mx.ones_like(gate), mx.zeros((1, 3)), ~mask, mask).sum()

    with pytest.raises(ValueError, match='[Vv][Jj][Pp]|[Dd]erivative|[Gg]radient'):
        mx.eval(mx.grad(lambda gate: mx.grad(objective)(gate).sum())(mx.zeros((1, 2, 3))))
