"""Native GDN matches an independently written recursive delta rule."""

import mlx.core as mx
import numpy as np
import pytest

from policy.mlx_gdn import gated_delta


def recursive(q: mx.array, k: mx.array, v: mx.array, gamma: mx.array,
              beta: mx.array) -> tuple[mx.array, mx.array]:
    state = mx.zeros((1, 16, 128, 128))
    outputs = []
    for position in range(q.shape[1]):
        state = state * gamma[:, position, :, None, None]
        error = v[:, position] - (state * k[:, position, :, None, :]).sum(-1)
        state = state + beta[:, position, :, None, None] * error[..., None] * k[:, position, :, None, :]
        outputs.append((state * q[:, position, :, None, :]).sum(-1))
    return mx.stack(outputs, axis=1), state


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_native_forward_and_all_five_input_gradients_match_recursive_rule(dtype: mx.Dtype) -> None:
    keys = mx.random.split(mx.random.key(9), 3)
    q, k, v = (mx.random.normal((1, 3, 16, 128), key=key) for key in keys)
    q = q / mx.linalg.norm(q, axis=-1, keepdims=True) / 128 ** .5
    k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    gamma = mx.full((1, 3, 16), .9)
    beta = mx.full((1, 3, 16), .3)
    inputs = (q.astype(dtype), k.astype(dtype), v.astype(dtype), gamma, beta)
    atol, rtol = (2e-6, 2e-4) if dtype == mx.float32 else (2e-3, 2e-2)
    actual, state = gated_delta(*inputs)
    assert state.dtype == mx.float32
    expected, expected_state = recursive(*inputs)
    np.testing.assert_allclose(np.array(actual.astype(mx.float32)), np.array(expected), atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.array(state), np.array(expected_state), atol=atol, rtol=rtol)
    native_grad = mx.grad(lambda *args: gated_delta(*args)[0].square().sum(), argnums=(0, 1, 2, 3, 4))
    reference_grad = mx.grad(lambda *args: recursive(*args)[0].square().sum(), argnums=(0, 1, 2, 3, 4))
    for actual_grad, expected_grad in zip(native_grad(*inputs), reference_grad(*inputs), strict=True):
        np.testing.assert_allclose(np.array(actual_grad.astype(mx.float32)),
                                   np.array(expected_grad.astype(mx.float32)), atol=atol, rtol=rtol)
