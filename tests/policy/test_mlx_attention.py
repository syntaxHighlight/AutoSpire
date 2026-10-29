"""MLX attention contracts at the public numerical boundary."""

import mlx.core as mx
import numpy as np
import pytest

from policy.mlx_attention import Attention, attention


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_unequal_query_key_lengths_masked_rows_and_gradients(dtype: mx.Dtype) -> None:
    queries = mx.zeros((1, 2, 3, 8), dtype=dtype)
    keys = mx.zeros((1, 2, 4, 8), dtype=dtype)
    values = mx.array([1., 3., 999., 999.], dtype=dtype)[None, None, :, None]
    values = mx.broadcast_to(values, (1, 2, 4, 8))
    key_valid = mx.array([[True, True, False, False]])
    query_valid = mx.array([[True, False, True]])

    def total(v: mx.array) -> mx.array:
        return attention(queries, keys, v, key_valid=key_valid,
                         query_valid=query_valid).astype(mx.float32).sum()

    actual = attention(queries, keys, values, key_valid=key_valid, query_valid=query_valid)
    np.testing.assert_allclose(np.array(actual.astype(mx.float32))[0, 0, :, 0], [2., 0., 2.])
    gradient = mx.grad(total)(values)
    np.testing.assert_allclose(np.array(gradient.astype(mx.float32))[0, 0, :, 0], [1., 1., 0., 0.])
    empty = attention(queries, keys[:, :, :0], values[:, :, :0])
    np.testing.assert_array_equal(np.array(empty.astype(mx.float32)), 0.)


def test_projected_kv_reuses_the_public_attention_path_and_preserves_gradients() -> None:
    module = Attention(16, 2)
    queries = mx.random.normal((2, 3, 16), key=mx.random.key(1))
    keys = mx.random.normal((2, 5, 16), key=mx.random.key(2))
    valid = mx.array([[True, False, True, True, False], [False] * 5])
    expected = module(queries, keys, key_valid=valid)
    actual = module.attend(queries, module.project_kv(keys), key_valid=valid)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    gradient = mx.grad(lambda source: module.attend(
        queries, module.project_kv(source), key_valid=valid).sum())(keys)
    assert bool(mx.all(mx.isfinite(gradient))) and bool(mx.any(gradient[0] != 0))
    np.testing.assert_array_equal(np.asarray(gradient[1]), 0.)
