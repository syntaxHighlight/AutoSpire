"""Packed causal attention against an independent FP32 dense definition."""

from collections.abc import Callable

import mlx.core as mx
import numpy as np
import pytest

from kernels.mlx_causal_attention import causal_attention


def _dense(q: mx.array, k: mx.array, v: mx.array,
           lengths: tuple[int, ...]) -> mx.array:
    """Use explicit triangles, without SDPA or production tile/routing helpers."""
    outputs: list[mx.array] = []
    start = 0
    for length in lengths:
        if length:
            query, key, value = (x[start:start + length].astype(mx.float32).transpose(1, 0, 2)
                                 for x in (q, k, v))
            scores = (query @ key.transpose(0, 2, 1)) * (q.shape[-1] ** -0.5)
            positions = mx.arange(length)
            visible = positions[:, None] >= positions[None, :]
            probability = mx.softmax(mx.where(visible, scores, -mx.inf), axis=-1)
            outputs.append((probability @ value).transpose(1, 0, 2))
        start += length
    outputs.append(mx.zeros(q[start:].shape, dtype=mx.float32))
    return mx.concatenate(outputs, axis=0).astype(q.dtype)


def _assert_close(actual: mx.array, expected: mx.array, dtype: mx.Dtype) -> None:
    left, right = (np.asarray(x.astype(mx.float32)) for x in (actual, expected))
    assert np.all(np.isfinite(left))
    atol, rtol = ((1e-2, 2e-2) if dtype == mx.bfloat16 else
                  (2e-3, 3e-3) if dtype == mx.float16 else (2e-5, 2e-4))
    np.testing.assert_allclose(left, right, atol=atol, rtol=rtol)
    relative_l2 = np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-12)
    assert relative_l2 < (0.006 if dtype == mx.bfloat16 else
                          0.001 if dtype == mx.float16 else 1e-5)


@pytest.mark.parametrize('width', [2, 4, 7, 8, 24, 32, 64, 96, 128])
@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16, mx.float16])
def test_outputs_and_all_input_gradients_match_independent_dense(
        width: int, dtype: mx.Dtype) -> None:
    lengths = (0, 1, 8, 0, 35, 2, 0)
    capacity = sum(lengths) + 5
    q, k, v = (mx.random.normal((capacity, 2, width), key=mx.random.key(51 + i)).astype(dtype)
               for i in range(3))
    offsets = mx.array(np.cumsum((0, *lengths)), dtype=mx.int32)
    # This genuinely FP32 cotangent must not be quantized by BF16 staging.
    weight = mx.random.normal(q.shape, key=mx.random.key(61))

    def packed(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return causal_attention(q, k, v, offsets)

    def dense(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return _dense(q, k, v, lengths)

    def objective(operation: Callable[[mx.array, mx.array, mx.array], mx.array],
                  q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return (operation(q, k, v).astype(mx.float32) * weight).sum()

    actual, expected = packed(q, k, v), dense(q, k, v)
    assert actual.dtype == dtype and actual.shape == q.shape
    actual_gradients = mx.grad(lambda q, k, v: objective(packed, q, k, v),
                               argnums=(0, 1, 2))(q, k, v)
    expected_gradients = mx.grad(lambda q, k, v: objective(dense, q, k, v),
                                 argnums=(0, 1, 2))(q, k, v)
    for left, right in zip((actual, *actual_gradients),
                           (expected, *expected_gradients), strict=True):
        _assert_close(left, right, dtype)
        np.testing.assert_array_equal(np.asarray(left[sum(lengths):].astype(mx.float32)), 0.)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('width', [4, 64, 96])
def test_compiled_vjp_reads_dynamic_offsets_and_checkpoint_recomputation(
        dtype: mx.Dtype, checkpoint: bool, width: int) -> None:
    q, k, v = (mx.random.normal((40, 2, width), key=mx.random.key(81 + i)).astype(dtype)
               for i in range(3))
    weight = mx.random.normal(q.shape, key=mx.random.key(85))
    operation = mx.checkpoint(causal_attention) if checkpoint else causal_attention

    def objective(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array) -> mx.array:
        return (operation(q, k, v, offsets).astype(mx.float32) * weight).sum()

    compiled_forward = mx.compile(operation)
    compiled_gradient = mx.compile(mx.grad(objective, argnums=(0, 1, 2)))
    first = (1, 0, 33, 2)
    for lengths in (first, (0, 17, 18, 0), first):
        offsets = mx.array(np.cumsum((0, *lengths)), dtype=mx.int32)
        actual = compiled_forward(q, k, v, offsets)
        expected = _dense(q, k, v, lengths)
        gradients = compiled_gradient(q, k, v, offsets)
        oracle = mx.grad(lambda q, k, v:
            (_dense(q, k, v, lengths).astype(mx.float32) * weight).sum(),
            argnums=(0, 1, 2))(q, k, v)
        for left, right in zip((actual, *gradients), (expected, *oracle), strict=True):
            _assert_close(left, right, dtype)
            np.testing.assert_array_equal(np.asarray(left[sum(lengths):].astype(mx.float32)), 0.)


def test_future_other_segments_and_tail_cannot_affect_outputs_or_gradients() -> None:
    q, k, v = (mx.random.normal((77, 2, 64), key=mx.random.key(91 + i)) for i in range(3))
    offsets = mx.array([0, 35, 35, 72], dtype=mx.int32)
    actual = causal_attention(q, k, v, offsets)
    changed = causal_attention(q, k.at[34:].add(9.), v.at[34:].add(11.), offsets)
    np.testing.assert_array_equal(np.asarray(actual[:34]), np.asarray(changed[:34]))
    isolated = causal_attention(q, k.at[35:].add(9.), v.at[35:].add(11.), offsets)
    np.testing.assert_array_equal(np.asarray(actual[:35]), np.asarray(isolated[:35]))
    gradients = mx.grad(lambda q, k, v: causal_attention(q, k, v, offsets)[12].sum(),
                        argnums=(0, 1, 2))(q, k, v)
    for gradient in gradients:
        np.testing.assert_array_equal(np.asarray(gradient[13:]), 0.)
    for gradient in gradients[1:]:
        assert float(mx.linalg.norm(gradient[:13])) > 0


@pytest.mark.parametrize('capacity', [0, 5])
@pytest.mark.parametrize('offset_values', [[0], [0, 0, 0]])
@pytest.mark.parametrize('width', [4, 64, 96])
def test_empty_segments_and_capacity_have_zero_outputs_and_gradients(
        capacity: int, offset_values: list[int], width: int) -> None:
    q = mx.ones((capacity, 2, width), dtype=mx.bfloat16)
    offsets = mx.array(offset_values, dtype=mx.int32)
    output = causal_attention(q, q, q, offsets)
    gradients = mx.grad(lambda q, k, v: causal_attention(q, k, v, offsets).sum(),
                        argnums=(0, 1, 2))(q, q, q)
    for value in (output, *gradients):
        assert value.shape == q.shape and value.dtype == q.dtype
        np.testing.assert_array_equal(np.asarray(value.astype(mx.float32)), 0.)


def test_shape_dtype_and_offset_contracts_fail_at_boundary() -> None:
    q = mx.zeros((4, 2, 64))
    offsets = mx.array([0, 4], dtype=mx.int32)
    with pytest.raises(ValueError, match='matching'):
        causal_attention(q, q[:, :1], q, offsets)
    with pytest.raises(ValueError, match='matching float'):
        causal_attention(q, q.astype(mx.float16), q, offsets)
    with pytest.raises(ValueError, match='int32 offsets'):
        causal_attention(q, q, q, offsets.astype(mx.int64))
    with pytest.raises(ValueError, match='nonempty'):
        causal_attention(q, q, q, mx.array([], dtype=mx.int32))


def test_bfloat16_staging_preserves_unquantized_fp32_cotangents() -> None:
    # Test the raw FP32 gradients, since a BF16 public output necessarily rounds
    # its incoming cotangent when differentiating the final output cast.
    from kernels.mlx_causal_attention import _BACKWARD, _forward, _grid, _parameters

    lengths = (0, 3, 33)
    q, k, v = (mx.random.normal((40, 2, 64), key=mx.random.key(111 + i)).astype(mx.bfloat16)
               for i in range(3))
    offsets = mx.array(np.cumsum((0, *lengths)), dtype=mx.int32)
    tiles = mx.array(np.cumsum((0, *(int(np.ceil(n / 32)) for n in (*lengths, 4)))),
                     dtype=mx.int32)
    out, lse = _forward(q, k, v, offsets, tiles)
    dout = mx.random.normal(q.shape, key=mx.random.key(115))
    delta = mx.sum(out * dout, axis=-1)
    inputs = [q, k, v, offsets, tiles, lse, dout, delta]
    parameters = _parameters(q, offsets)
    dq, _ = _BACKWARD(inputs=inputs, template=[*parameters, ('KV', False)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[q.shape, (1,)], output_dtypes=[mx.float32, mx.float32])
    dk, dv = _BACKWARD(inputs=inputs, template=[*parameters, ('KV', True)],
        grid=_grid(q, offsets), threadgroup=(128, 1, 1),
        output_shapes=[k.shape, v.shape], output_dtypes=[mx.float32, mx.float32])
    oracle = mx.grad(lambda q, k, v: (_dense(q, k, v, lengths) * dout).sum(),
                     argnums=(0, 1, 2))(*(x.astype(mx.float32) for x in (q, k, v)))
    for actual, expected in zip((dq, dk, dv), oracle, strict=True):
        _assert_close(actual, expected, mx.float32)
