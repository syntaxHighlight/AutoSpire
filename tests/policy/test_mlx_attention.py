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


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('width', [8, 24])
def test_segmented_scene_attention_matches_dense_outputs_and_qkv_gradients(
        dtype: mx.Dtype, width: int) -> None:
    from policy.mlx_segmented_attention import segmented_attention

    mx.random.seed(512)
    q = mx.random.normal((3, 2, 4, width)).astype(dtype)
    k = mx.random.normal((136, 2, width)).astype(dtype)
    v = mx.random.normal((136, 2, width)).astype(dtype)
    offsets = mx.array([0, 3, 134, 134], dtype=mx.int32)
    weight = mx.random.normal(q.shape)

    def reference(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        # Independent dense masked SDPA reference, including empty padding.
        indices = mx.array([[0, 1, 2] + [135] * 128, list(range(3, 134)), [135] * 131])
        valid = mx.array([[True] * 3 + [False] * 128, [True] * 131, [False] * 131])
        return attention(q, k[indices].transpose(0, 2, 1, 3),
                         v[indices].transpose(0, 2, 1, 3), key_valid=valid)

    actual = segmented_attention(q, k, v, offsets)
    expected = reference(q, k, v)
    atol, rtol = ((.015, .03) if dtype == mx.bfloat16 else (3e-6, 3e-5))
    np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                               np.asarray(expected.astype(mx.float32)), atol=atol, rtol=rtol)
    actual_grad = mx.grad(lambda q, k, v:
        (segmented_attention(q, k, v, offsets).astype(mx.float32) * weight).sum(), argnums=(0, 1, 2))(q, k, v)
    expected_grad = mx.grad(lambda q, k, v:
        (reference(q, k, v).astype(mx.float32) * weight).sum(), argnums=(0, 1, 2))(q, k, v)
    for left, right in zip(actual_grad, expected_grad, strict=True):
        np.testing.assert_allclose(np.asarray(left.astype(mx.float32)),
                                   np.asarray(right.astype(mx.float32)), atol=atol, rtol=rtol)
    changed = segmented_attention(q, k.at[3:134].add(100.), v.at[3:134].add(100.), offsets)
    np.testing.assert_array_equal(np.asarray(actual[0].astype(mx.float32)), np.asarray(changed[0].astype(mx.float32)))
    np.testing.assert_array_equal(np.asarray(actual[2].astype(mx.float32)), 0.)
    np.testing.assert_array_equal(np.asarray(actual_grad[1][134:].astype(mx.float32)), 0.)
    np.testing.assert_array_equal(np.asarray(actual_grad[2][134:].astype(mx.float32)), 0.)
