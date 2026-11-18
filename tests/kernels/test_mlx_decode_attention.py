"""Independent dense checks for one-query, slot-addressed decode attention."""

import mlx.core as mx
import numpy as np
import pytest

from kernels.mlx_decode_attention import (
    decode_attention,
    decode_attention_with_lse,
    validate_decode_metadata,
)


def _dense(q: mx.array, k: mx.array, v: mx.array, slots: list[int],
           lengths: list[int], positions: list[int], mask: mx.array | None = None
           ) -> tuple[mx.array, mx.array]:
    query, key, value = (np.asarray(x.astype(mx.float32)) for x in (q, k, v))
    outputs = np.zeros(query.shape, dtype=np.float32)
    lse = np.full(query.shape[:-1], -np.inf, dtype=np.float32)
    visible = None if mask is None else np.asarray(mask)
    for batch, (slot, length, position) in enumerate(zip(slots, lengths, positions, strict=True)):
        indices = (np.flatnonzero(visible[batch]) if visible is not None
                   else np.arange(min(length, max(position + 1, 0))))
        if indices.size == 0:
            continue
        selected_key = key[slot][:, indices]
        selected_value = value[slot][:, indices]
        scores = np.sum(query[batch, :, None] * selected_key, axis=-1)
        scores *= np.float32(query.shape[-1] ** -0.5)
        maximum = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - maximum)
        denominator = weights.sum(axis=-1, keepdims=True)
        outputs[batch] = np.sum(weights[..., None] * selected_value, axis=1) / denominator
        lse[batch] = maximum[:, 0] + np.log(denominator[:, 0])
    return mx.array(outputs).astype(q.dtype), mx.array(lse)


def _assert_close(actual: mx.array, expected: mx.array, dtype: mx.Dtype) -> None:
    atol, rtol = ((1e-2, 2e-2) if dtype == mx.bfloat16 else
                  (2e-3, 3e-3) if dtype == mx.float16 else (2e-5, 2e-4))
    left, right = (np.asarray(x.astype(mx.float32)) for x in (actual, expected))
    np.testing.assert_allclose(left, right, atol=atol, rtol=rtol)
    relative_l2 = np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-12)
    assert relative_l2 < (0.006 if dtype == mx.bfloat16 else
                          0.001 if dtype == mx.float16 else 1e-5)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize('width', [1, 7, 24, 32, 33, 64, 96, 128])
def test_independent_dense_with_heterogeneous_slots_lengths_and_positions(
        width: int, dtype: mx.Dtype) -> None:
    q = mx.random.normal((5, 2, width), key=mx.random.key(501)).astype(dtype)
    k, v = (mx.random.normal((7, 2, 521, width), key=mx.random.key(502 + i)).astype(dtype)
            for i in range(2))
    slots, lengths, positions = [4, 1, 5, 0, 2], [521, 257, 0, 9, 1], [510, 9, 40, -1, 0]
    validate_decode_metadata(slots, lengths, positions, slots=k.shape[0], capacity=k.shape[2])
    metadata = [mx.array(values, dtype=mx.int32) for values in (slots, lengths, positions)]
    actual, lse = decode_attention_with_lse(q, k, v, *metadata)
    expected, expected_lse = _dense(q, k, v, slots, lengths, positions)
    assert actual.dtype == dtype and lse.dtype == mx.float32
    _assert_close(actual, expected, dtype)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(expected_lse), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize('capacity', [1, 3, 63, 64, 65, 257, 4097])
def test_d32_partition_and_four_key_tail_boundaries(capacity: int, dtype: mx.Dtype) -> None:
    q = mx.random.normal((2, 2, 32), key=mx.random.key(506)).astype(dtype)
    k, v = (mx.random.normal((3, 2, capacity, 32), key=mx.random.key(507 + i)).astype(dtype)
            for i in range(2))
    slots, lengths, positions = [2, 0], [capacity, capacity], [capacity - 1, max(0, capacity - 3)]
    metadata = [mx.array(values, dtype=mx.int32) for values in (slots, lengths, positions)]
    actual, lse = decode_attention_with_lse(q, k, v, *metadata)
    expected, expected_lse = _dense(q, k, v, slots, lengths, positions)
    _assert_close(actual, expected, dtype)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(expected_lse), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16, mx.float16])
def test_d32_extreme_scores_keep_fp32_softmax_stable(dtype: mx.Dtype) -> None:
    q = (mx.random.normal((3, 16, 32), key=mx.random.key(511)) * 40).astype(dtype)
    k = (mx.random.normal((4, 16, 1025, 32), key=mx.random.key(512)) * 40).astype(dtype)
    v = mx.random.normal(k.shape, key=mx.random.key(513)).astype(dtype)
    slots, lengths, positions = [3, 0, 2], [1025, 257, 1], [1024, 256, 0]
    metadata = [mx.array(values, dtype=mx.int32) for values in (slots, lengths, positions)]
    actual, lse = decode_attention_with_lse(q, k, v, *metadata)
    expected, expected_lse = _dense(q, k, v, slots, lengths, positions)
    _assert_close(actual, expected, dtype)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(expected_lse), atol=.004, rtol=2e-6)


def test_future_capacity_and_other_slots_are_never_read() -> None:
    q = mx.random.normal((2, 2, 32), key=mx.random.key(521))
    k, v = (mx.random.normal((4, 2, 521, 32), key=mx.random.key(522 + i)) for i in range(2))
    metadata = [mx.array(values, dtype=mx.int32) for values in ([2, 0], [400, 5], [17, 4])]
    expected = decode_attention(q, k, v, *metadata)
    changed: list[mx.array] = []
    for source in (k, v):
        source = mx.array(source)
        source[2, :, 18:] = mx.nan
        source[0, :, 5:] = mx.nan
        source[1] = mx.nan
        source[3] = mx.nan
        changed.append(source)
    np.testing.assert_array_equal(np.asarray(decode_attention(q, *changed, *metadata)),
                                  np.asarray(expected))


def test_strided_caches_queries_and_metadata_reorder_without_repacking() -> None:
    q = mx.random.normal((2, 4, 66), key=mx.random.key(531)).transpose(1, 0, 2)[:, :, ::2]
    k = mx.random.normal((5, 521, 2, 66), key=mx.random.key(532)).transpose(0, 2, 1, 3)
    v = mx.random.normal((5, 2, 1042, 33), key=mx.random.key(533))[:, :, ::2]
    k = k[:, :, :, ::2]
    slots, lengths, positions = [3, 1, 4, 0], [521, 200, 1, 10], [520, 17, 0, 9]
    metadata = [mx.array([value for entry in values for value in (entry, -9)],
                         dtype=mx.int32)[::2] for values in (slots, lengths, positions)]
    expected, _ = _dense(q, k, v, slots, lengths, positions)
    _assert_close(decode_attention(q, k, v, *metadata), expected, mx.float32)
    order = mx.array([2, 0, 3, 1], dtype=mx.int32)
    reordered = decode_attention(q[order], k, v, *(value[order] for value in metadata))
    np.testing.assert_array_equal(np.asarray(reordered), np.asarray(
        decode_attention(q, k, v, *metadata)[order]))


def test_authoritative_strided_key_mask_handles_holes_and_empty_rows() -> None:
    q = mx.random.normal((3, 2, 32), key=mx.random.key(541))
    k, v = (mx.random.normal((4, 2, 521, 32), key=mx.random.key(542 + i)) for i in range(2))
    mask_values = np.zeros((3, 1042), dtype=np.bool_)
    mask_values[0, [0, 6, 1040]] = True
    mask_values[2, [4, 518, 1024]] = True
    mask = mx.array(mask_values)[:, ::2]
    slots, lengths, positions = [2, 0, 3], [1, 0, 0], [2, -1, 18]
    metadata = [mx.array(values, dtype=mx.int32) for values in (slots, lengths, positions)]
    actual, lse = decode_attention_with_lse(q, k, v, *metadata, key_mask=mask)
    expected, expected_lse = _dense(q, k, v, slots, lengths, positions, mask)
    _assert_close(actual, expected, mx.float32)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(expected_lse), atol=2e-5, rtol=2e-5)
    k, v = mx.array(k), mx.array(v)
    for batch, slot in enumerate(slots):
        k[slot] = mx.where(mask[batch, None, :, None], k[slot], mx.nan)
        v[slot] = mx.where(mask[batch, None, :, None], v[slot], mx.nan)
    changed = decode_attention(q, k, v, *metadata, key_mask=mask)
    np.testing.assert_array_equal(np.asarray(changed), np.asarray(actual))


def test_compiled_decode_reads_runtime_metadata() -> None:
    q = mx.random.normal((3, 2, 32), key=mx.random.key(551))
    k, v = (mx.random.normal((4, 2, 521, 32), key=mx.random.key(552 + i)) for i in range(2))
    operation = mx.compile(decode_attention)
    cases = (([2, 0, 3], [521, 200, 1], [520, 9, 0]),
             ([0, 3, 2], [12, 0, 259], [5, -1, 258]))
    for slots, lengths, positions in (*cases, cases[0]):
        metadata = [mx.array(values, dtype=mx.int32) for values in (slots, lengths, positions)]
        expected, _ = _dense(q, k, v, slots, lengths, positions)
        _assert_close(operation(q, k, v, *metadata), expected, mx.float32)


@pytest.mark.parametrize('batch,capacity', [(0, 0), (0, 7), (3, 0), (3, 521)])
def test_empty_storage_or_valid_lengths_return_zero_and_negative_infinity(
        batch: int, capacity: int) -> None:
    q = mx.ones((batch, 2, 32), dtype=mx.bfloat16)
    k = mx.full((3, 2, capacity, 32), mx.nan, dtype=mx.bfloat16)
    metadata = mx.zeros((batch,), dtype=mx.int32)
    out, lse = decode_attention_with_lse(q, k, k, metadata, metadata, metadata)
    np.testing.assert_array_equal(np.asarray(out.astype(mx.float32)), 0.)
    np.testing.assert_array_equal(np.asarray(lse), -np.inf)


@pytest.mark.parametrize('slots,lengths,positions', [([-1], [1], [0]), ([2], [1], [0]),
    ([0], [-1], [0]), ([0], [9], [0]), ([0], [1], [-2]), ([0], [1], [2**31]),
    ([0], [], [0]), ([True], [1], [0]), ([0], [1.0], [0])])
def test_invalid_host_metadata_fails_before_device_staging(
        slots: list[int], lengths: list[int], positions: list[int]) -> None:
    with pytest.raises(ValueError, match='decode'):
        validate_decode_metadata(slots, lengths, positions, slots=2, capacity=8)


def test_invalid_shape_dtype_and_mask_fail_at_entry() -> None:
    q, k = mx.ones((2, 2, 32)), mx.ones((3, 2, 8, 32))
    metadata = mx.zeros((2,), dtype=mx.int32)
    with pytest.raises(ValueError, match='matching K/V'):
        decode_attention(q, k[:, :1], k, metadata, metadata, metadata)
    with pytest.raises(ValueError, match='floating'):
        decode_attention(q, k.astype(mx.float16), k, metadata, metadata, metadata)
    with pytest.raises(ValueError, match='vectors'):
        decode_attention(q, k, k, metadata[:1], metadata, metadata)
    with pytest.raises(ValueError, match='int32'):
        decode_attention(q, k, k, metadata.astype(mx.int64), metadata, metadata)
    for mask in (mx.ones((2, 7), dtype=mx.bool_), mx.ones((2, 8), dtype=mx.int32)):
        with pytest.raises(ValueError, match='bool'):
            decode_attention(q, k, k, metadata, metadata, metadata, key_mask=mask)
    with pytest.raises(ValueError, match='cache slots'):
        decode_attention(q, k[:0], k[:0], metadata, metadata, metadata)
