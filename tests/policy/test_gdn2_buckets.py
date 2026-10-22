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
def test_same_bucket_reuses_every_wy_forward_and_backward_kernel(dtype: torch.dtype) -> None:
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
            for time in (513, 514, 516, 768, 769):
                q = torch.zeros((1, time, 1, 16), dtype=dtype)
                padding = torch.zeros((1, time), dtype=torch.bool)
                initial = torch.zeros((1, 1, 16, 16))
                result = native.forward(q, q, q, q, q, q, initial, padding, 0.25, 32)
                assert result[0].shape == q.shape
                native.backward(q, q, q, q, q, q, padding, *result[2:],
                                torch.zeros_like(q), initial, 0.25, 32)
                counts.append(compile_kernel.call_count)
            assert counts[0] > 0
            assert counts[:4] == [counts[0]] * 4
            assert counts[4] > counts[3]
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
