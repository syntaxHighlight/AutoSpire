"""MLX attention contracts at the public numerical boundary."""

import mlx.core as mx
import numpy as np
import pytest

from policy.mlx_attention import attention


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
