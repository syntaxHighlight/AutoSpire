"""Bucketed native workspaces and reuse across different logical lengths."""

from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from policy.gdn2 import _metal_forward
from policy.gdn2_layout import tile_dimensions, workspace_shapes


@pytest.mark.parametrize(('time', 'chunks'), [
    (0, 0), (1, 1), (32, 1), (33, 2), (64, 2), (65, 3), (96, 3),
    (97, 4), (128, 4), (129, 6), (192, 6), (193, 8), (512, 16),
    (513, 24), (768, 24), (769, 32), (32768, 1024),
])
def test_workspace_bucket_boundaries(time: int, chunks: int) -> None:
    assert tile_dimensions(time, 17, 7, 32) == (chunks, 32, 32, 16)
    assert workspace_shapes(2, time, 3, 17, 7, 32) == (
        (6, chunks, 32, 32), (6, chunks, 32, 32), (6, chunks, 32, 32),
        (6, chunks, 32, 16), (6, chunks + 1, 32, 16),
    )


def test_configured_time_limit_has_twenty_buckets_and_bounded_chunk_overhead() -> None:
    buckets = set()
    for time in range(1, 32769):
        chunks = (time + 31) // 32
        physical_chunks = tile_dimensions(time, 32, 32, 32)[0]
        assert chunks <= physical_chunks < 1.5 * chunks
        assert tile_dimensions(physical_chunks * 32, 32, 32, 32)[0] == physical_chunks
        buckets.add(physical_chunks)
    assert len(buckets) == 20


def _noop(*args: Tensor) -> None:
    pass


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_different_buckets_reuse_every_wy_forward_and_backward_kernel(dtype: torch.dtype) -> None:
    native = pytest.importorskip('policy.gdn2_tilelang')
    factories = (native._layout_library, native._prefix, native._scores, native._inverse,
                 native._matmul, native._transforms, native._key_transforms,
                 native._state_scan, native._reverse_scan, native._gradient)
    for factory in factories:
        factory.cache_clear()
    try:
        with (patch.object(native, '_compile', return_value=_noop) as compile_kernel,
              patch.object(native, '_layout_library')):
            counts = []
            for batch, time in ((1, 1), (1, 33), (2, 129), (3, 193), (1, 769)):
                q = torch.zeros((batch, time, 1, 16), dtype=dtype)
                padding = torch.zeros((batch, time), dtype=torch.bool)
                initial = torch.zeros((batch, 1, 16, 16))
                result = native.forward(q, q, q, q, q, q, initial, padding, 0.25, 32)
                assert result[0].shape == q.shape
                native.backward(q, q, q, q, q, padding, *result[2:],
                                torch.zeros_like(q), initial, 0.25, 32)
                counts.append(compile_kernel.call_count)
            assert counts[0] > 0
            assert counts == [counts[0]] * len(counts)
    finally:
        for factory in factories:
            factory.cache_clear()


def test_fake_outputs_keep_logical_lengths_and_bucketed_workspaces() -> None:
    with FakeTensorMode():
        q = torch.zeros((2, 129, 3, 17), dtype=torch.bfloat16)
        v = torch.zeros((2, 129, 3, 7), dtype=torch.bfloat16)
        initial = torch.zeros((2, 3, 17, 7))
        padding = torch.zeros((2, 129), dtype=torch.bool)
        result = _metal_forward(q, q, v, q.float(), q.float(), v.float(),
                                initial, padding, 0.25, 32)
        assert result[0].shape == v.shape
        assert result[0].dtype == torch.float32
        assert result[1].shape == initial.shape
        assert tuple(tensor.shape for tensor in result[2:]) == workspace_shapes(
            2, 129, 3, 17, 7, 32)


def _inputs(batch: int, time: int, heads: int, sequences: int,
            dtype: torch.dtype) -> tuple[Tensor, ...]:
    generator = torch.Generator().manual_seed(1049 + time + heads)
    key_shape, value_shape = (batch, time, heads, 3), (batch, time, heads, 5)
    return (torch.randn(key_shape, generator=generator).to(dtype) * .1,
            torch.randn(key_shape, generator=generator).to(dtype) * .1,
            torch.randn(value_shape, generator=generator).to(dtype) * .1,
            -torch.rand(key_shape, generator=generator) * .1, torch.rand(key_shape, generator=generator), torch.rand(value_shape, generator=generator),
            torch.randn(sequences, heads, 3, 5, generator=generator) * .1)


def _compare_gradients(actual: tuple[Tensor, Tensor], expected: tuple[Tensor, Tensor],
                       actual_inputs: tuple[Tensor, ...], expected_inputs: tuple[Tensor, ...],
                       dtype: torch.dtype) -> None:
    tolerance = 3e-3 if dtype == torch.bfloat16 else 2e-6
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result.cpu(), reference, atol=tolerance, rtol=tolerance)
    for output, state in (actual, expected):
        torch.autograd.backward(output.float().square().sum() + state.square().sum())
    for result, reference in zip(actual_inputs, expected_inputs, strict=True):
        assert result.grad is not None and reference.grad is not None
        torch.testing.assert_close(result.grad.cpu(), reference.grad,
                                   atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS required')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_real_dense_workloads_reuse_all_kernels_and_preserve_gradients(dtype: torch.dtype) -> None:
    native = pytest.importorskip('policy.gdn2_tilelang')
    from policy.gdn2 import gdn2
    from policy.gdn2_reference import gdn2_recurrent_reference

    factories = (native._prefix, native._scores, native._inverse, native._matmul,
                 native._transforms, native._key_transforms, native._state_scan,
                 native._reverse_scan, native._gradient)
    for factory in factories:
        factory.cache_clear()
    misses: tuple[int, ...] | None = None
    for batch, time, heads in ((1, 5, 1), (2, 33, 2), (1, 65, 3)):
        values = _inputs(batch, time, heads, batch, dtype)
        actual_inputs = tuple(value.to('mps').requires_grad_() for value in values)
        reference_inputs = tuple(value.clone().requires_grad_() for value in values)
        q, k, v, d, e, w, initial = actual_inputs
        actual = gdn2(q, k, v, d, e, w, initial, chunk_size=4)
        q, k, v, d, e, w, initial = reference_inputs
        expected = gdn2_recurrent_reference(q, k, v, d, e, w, initial)
        _compare_gradients(actual, expected, actual_inputs, reference_inputs, dtype)
        current = tuple(factory.cache_info().misses for factory in factories)
        if misses is not None:
            assert current == misses
        misses = current
    assert misses is not None
    assert sum(misses) == 12


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS required')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_real_packed_head_chunk_sequence_combinations_reuse_kernels(dtype: torch.dtype) -> None:
    native = pytest.importorskip('policy.gdn2_tilelang')
    packed = pytest.importorskip('policy.gdn2_packed_tilelang')
    from policy.gdn2 import gdn2_packed
    from policy.gdn2_reference import gdn2_packed_reference
    from policy.packed_trace import pack_trace

    factories = (native._prefix, native._scores, native._inverse, native._matmul,
                 native._transforms, native._key_transforms, native._gradient,
                 packed._state_scan, packed._reverse_scan)
    for factory in factories:
        factory.cache_clear()
    misses: tuple[int, ...] | None = None
    cases = (((5,), 1, 2, 1), ((1, 0, 5), 4, 4, 2),
             ((9, 3), 2, 6, 3), ((9, 0, 3), 4, 6, 1))
    for lengths, sequences, chunks, heads in cases:
        time = max(lengths)
        padding = torch.arange(time)[None] >= torch.tensor(lengths)[:, None]
        dummy = torch.zeros(len(lengths), time, 1)
        layouts = [pack_trace(dummy.to(device), padding.to(device), chunk_size=4,
                             lengths=lengths, token_capacity=32,
                             sequence_capacity=sequences, chunk_capacity=chunks)[1]
                   for device in ('mps', 'cpu')]
        values = _inputs(1, 32, heads, sequences, dtype)
        actual_inputs = tuple(value.to('mps').requires_grad_() for value in values)
        reference_inputs = tuple(value.clone().requires_grad_() for value in values)
        q, k, v, d, e, w, initial = actual_inputs
        actual = gdn2_packed(q, k, v, d, e, w, layouts[0], initial)
        q, k, v, d, e, w, initial = reference_inputs
        expected = gdn2_packed_reference(q, k, v, d, e, w, layouts[1], initial)
        _compare_gradients(actual, expected, actual_inputs, reference_inputs, dtype)
        current = tuple(factory.cache_info().misses for factory in factories)
        if misses is not None:
            assert current == misses
        misses = current
    assert misses is not None
    assert sum(misses) == 12
