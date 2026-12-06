"""Scene kernel checks with a per-scene FP32 reference."""

from collections.abc import Callable
from functools import cache, partial
from itertools import accumulate, pairwise
from math import prod

import mlx.core as mx
import numpy as np
import pytest

from kernels import mlx_scene_attention
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
)


def _pattern(shape: tuple[int, ...], stride: int) -> mx.array:
    return ((((mx.arange(prod(shape)) * stride + 17) % 97 - 48) / 64)
            .reshape(shape).astype(mx.bfloat16))


def _assert_close(actual: mx.array, expected: mx.array, atol: float) -> None:
    np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                               np.asarray(expected.astype(mx.float32)),
                               rtol=0, atol=atol)


type _CompiledSceneVJP = Callable[
    [mx.array, mx.array, mx.array, mx.array, mx.array], tuple[list[mx.array], list[mx.array]],
]


def _reference_self_attention(
    q: mx.array, k: mx.array, v: mx.array, *, starts: tuple[int, ...],
) -> mx.array:
    outputs: list[mx.array] = []
    for start, end in pairwise(starts):
        if start == end:
            continue
        rows = slice(start, end)
        queries, keys, values = (item[rows].astype(mx.float32).transpose(1, 0, 2) for item in (q, k, v))
        scores = (queries @ keys.transpose(0, 2, 1)) * q.shape[-1] ** -0.5
        result = (mx.softmax(scores, axis=-1, precise=True) @ values).transpose(1, 0, 2)
        outputs.append(result.astype(q.dtype))
    tail = mx.zeros((len(q) - starts[-1], *q.shape[1:]), dtype=q.dtype)
    return mx.concatenate([*outputs, tail])


_METAL_ONLY = (pytest.mark.metal, pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required"))


@pytest.mark.parametrize('device,width,expected_traces', [
    *(pytest.param(mx.gpu, width, 1, marks=_METAL_ONLY) for width in range(8, 65, 8)),
    (mx.cpu, 32, 3),
    pytest.param(mx.gpu, 12, 3, marks=_METAL_ONLY),
])
@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16, mx.float16])
def test_packed_scene_self_attention_matches_independent_scenes_and_vjp(
    device: mx.DeviceType, width: int, expected_traces: int, dtype: mx.Dtype,
) -> None:
    capacity, heads = 73, 2
    shape = (capacity, heads, width)
    traces = 0

    @cache
    def program(layout: PackedSceneAttention) -> _CompiledSceneVJP:
        @mx.compile
        def compiled(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                     cotangent: mx.array) -> tuple[list[mx.array], list[mx.array]]:
            nonlocal traces
            traces += 1
            return mx.vjp(layout.bind(offsets), [q, k, v], [cotangent])

        return compiled

    with mx.stream(device):
        q, k, v, cotangent = (_pattern(shape, step).astype(dtype) for step in (7, 41, 83, 23))
        tolerance = 2e-6 if dtype == mx.float32 else 0.004
        for starts in ((0, 33, 33, 38, 38), (0, 0, 5, 40, 73), (0, 0, 0, 0, 0)):
            layout = PackedSceneAttention.for_layout(starts, head_width=width, dtype=dtype)
            outputs, gradients = program(layout)(q, k, v, mx.array(starts, dtype=mx.int32), cotangent)
            expected, expected_gradients = mx.vjp(
                partial(_reference_self_attention, starts=starts), [q, k, v], [cotangent])
            for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
                assert actual.dtype == dtype
                _assert_close(actual, target, atol=tolerance)
                assert mx.all(actual[starts[-1]:] == 0).item()
    assert traces == expected_traces


@pytest.mark.parametrize('device', [mx.cpu, pytest.param(
    mx.gpu, marks=pytest.mark.skipif(not mx.cuda.is_available(), reason="CUDA GPU required"),
)])
def test_cuda_scene_self_attention_batches_variable_lengths_and_preserves_vjp(
    device: mx.DeviceType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == mx.cpu:
        monkeypatch.setattr(mlx_scene_attention, 'cuda_active', lambda: True)
    rectangles: list[tuple[int, int]] = []
    sdpa = mx.fast.scaled_dot_product_attention

    def record_rectangle(q: mx.array, k: mx.array, v: mx.array, *,
                         scale: float, mask: mx.array | None = None) -> mx.array:
        rectangles.append((q.shape[0], q.shape[-2]))
        return sdpa(q, k, v, scale=scale, mask=mask)

    monkeypatch.setattr(mx.fast, 'scaled_dot_product_attention', record_rectangle)
    lengths = (6, 129, 0, 4, 128, 0, 72, 5, 0)
    starts = tuple(accumulate(lengths, initial=0))
    with mx.stream(device):
        shape = (starts[-1] + 13, 2, 32)
        q, k, v, seed = (_pattern(shape, step) for step in (7, 41, 83, 23))
        layout = PackedSceneAttention.for_layout(starts, head_width=shape[-1], dtype=mx.bfloat16)

        @mx.compile
        def compiled(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
                     cotangent: mx.array) -> tuple[list[mx.array], list[mx.array]]:
            return mx.vjp(layout.bind(offsets), [q, k, v], [cotangent])

        outputs, gradients = compiled(q, k, v, mx.array(starts, dtype=mx.int32), seed)
        expected, expected_gradients = mx.vjp(
            partial(_reference_self_attention, starts=starts), [q, k, v], [seed],
        )
        for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
            assert actual.dtype == mx.bfloat16
            _assert_close(actual, target, atol=0.004)
            assert mx.all(actual[starts[-1]:] == 0).item()
    assert sorted(rectangles) == [(1, 4), (1, 129), (2, 6), (2, 128)]


_GPU_MARKS = (pytest.mark.metal if mx.metal.is_available() else
              pytest.mark.skipif(not mx.cuda.is_available(), reason="CUDA GPU required"))


@pytest.mark.parametrize('device', [mx.cpu, pytest.param(mx.gpu, marks=_GPU_MARKS)])
@pytest.mark.parametrize('dtype,width', [(mx.float32, 12), (mx.float32, 64), (mx.bfloat16, 32)])
@pytest.mark.parametrize('lengths,selections', [
    ((3, 9, 193), ((1,), (3,), (192,))),
    ((3, 9, 193), ((0, 1), (3, 5), (10, 192))),
    ((3, 9, 193), ((0, 1), (3,), (10, 192))),
    ((7, 7, 7), ((0, 6), (2,), (1, 3, 6))),
    ((7, 16, 35), ((0, 6), (15,), (1, 9, 31))),
    ((193, 8, 59, 21, 32), ((1, 3), (2,), (1, 9), (17, 3, 17, 1), (3, 4, 31))),
])
def test_packed_scene_readout_matches_dense_rows_and_vjp(
    device: mx.DeviceType, dtype: mx.Dtype, width: int,
    lengths: tuple[int, ...], selections: tuple[tuple[int, ...], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with mx.stream(device):
        key_starts = tuple(accumulate(lengths, initial=0))
        query_starts = tuple(accumulate(map(len, selections), initial=0))
        if device == mx.gpu and mx.metal.is_available() and max(map(len, selections)) <= 2:
            def reject_padded_attention(*args: object, **kwargs: object) -> mx.array:
                pytest.fail("GPU readout with up to two queries per scene must attend directly to packed K/V")

            monkeypatch.setattr(mx.fast, 'scaled_dot_product_attention', reject_padded_attention)
        selected = mx.array([start + row for start, rows in zip(key_starts[:-1], selections, strict=True)
                             for row in rows], dtype=mx.int32)
        shape = (key_starts[-1] + 5, 2, width)
        q, k, v = (_pattern(shape, step).astype(dtype) for step in (7, 41, 83))
        seed = _pattern((query_starts[-1], *shape[1:]), 23).astype(dtype)
        attend = packed_scene_readout_attention(key_starts, query_starts)

        def readout(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            return attend(queries[selected], keys, values)

        def reference(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            results = []
            for (start, stop), rows in zip(pairwise(key_starts), selections, strict=True):
                a, b, c = (x[start:stop].astype(mx.float32).transpose(1, 0, 2)
                           for x in (queries, keys, values))
                probabilities = mx.softmax((a @ b.transpose(0, 2, 1)) * width ** -0.5,
                                           axis=-1, precise=True)
                results.append((probabilities @ c).transpose(1, 0, 2)[mx.array(rows)])
            return mx.concatenate(results).astype(dtype)

        outputs, gradients = mx.vjp(readout, [q, k, v], [seed])
        expected, expected_gradients = mx.vjp(reference, [q, k, v], [seed])
        tolerance = 2e-6 if dtype == mx.float32 else 0.004
        for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
            assert actual.dtype == dtype
            _assert_close(actual, target, atol=tolerance)
        assert all(mx.all(x[key_starts[-1]:] == 0).item() for x in gradients)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
@pytest.mark.metal
@pytest.mark.parametrize('device,keys,queries,rectangles', [
    (mx.gpu, (193, 8, 59, 21, 32), (2, 1, 2, 4, 3), ((1, 2, 193), (4, 4, 59))),
    (mx.cpu, (193, 8, 59, 21, 32), (2, 1, 2, 4, 3), ((5, 4, 193),)),
    (mx.gpu, (193, 8, 59, 21, 32), (3, 3, 3, 3, 3), ((5, 3, 193),)),
    (mx.gpu, (63, 62), (2, 3), ((2, 3, 63),)),
    (mx.gpu, (40, 200, 50, 40), (3, 2, 3, 4), ((3, 4, 50), (1, 2, 200))),
    (mx.gpu, (80, 80, 80, 80), (2, 6, 2, 2), ((3, 2, 80), (1, 6, 80))),
])
def test_packed_readout_buckets_only_useful_ragged_gpu_layouts(
    device: mx.DeviceType, keys: tuple[int, ...], queries: tuple[int, ...],
    rectangles: tuple[tuple[int, int, int], ...], monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []

    def echo_queries(q: mx.array, k: mx.array, v: mx.array, **kwargs: object) -> mx.array:
        observed.append((q.shape[0], q.shape[-2], k.shape[-2]))
        return q

    monkeypatch.setattr(mx.fast, 'scaled_dot_product_attention', echo_queries)
    with mx.stream(device):
        key_starts = tuple(accumulate(keys, initial=0))
        query_starts = tuple(accumulate(queries, initial=0))
        q = mx.arange(query_starts[-1], dtype=mx.float32).reshape(-1, 1, 1)
        kv = mx.zeros((key_starts[-1] + 5, 1, 1))
        attend = packed_scene_readout_attention(key_starts, query_starts)
        assert mx.array_equal(attend(q, kv, kv), q).item()
    assert tuple(observed) == rectangles


@_GPU_MARKS
def test_single_query_readout_supports_grouped_query_heads() -> None:
    with mx.stream(mx.gpu):
        q = _pattern((2, 4, 32), 7).astype(mx.float32)
        k, v = (_pattern((5, 2, 32), step).astype(mx.float32) for step in (41, 83))
        cotangent = _pattern(q.shape, 23).astype(mx.float32)
        starts = (0, 2, 5)
        attend = packed_scene_readout_attention(starts, (0, 1, 2))

        def reference(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
            grouped_keys = mx.repeat(keys, 2, axis=1)
            grouped_values = mx.repeat(values, 2, axis=1)
            outputs = []
            for i, (start, stop) in enumerate(pairwise(starts)):
                query = queries[i, :, None, :]
                key = grouped_keys[start:stop].transpose(1, 0, 2)
                value = grouped_values[start:stop].transpose(1, 0, 2)
                scores = (query @ key.transpose(0, 2, 1)) * 32 ** -0.5
                outputs.append((mx.softmax(scores, axis=-1, precise=True) @ value)[:, 0, :])
            return mx.stack(outputs)

        outputs, gradients = mx.vjp(attend, [q, k, v], [cotangent])
        expected, expected_gradients = mx.vjp(reference, [q, k, v], [cotangent])
        for actual, target in zip((*outputs, *gradients), (*expected, *expected_gradients), strict=True):
            _assert_close(actual, target, atol=2e-6)
