"""Batch-axis padding must not create shape-specific native padding graphs."""

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from policy.tensor_batching import _pad_batch_rows


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('rows', [0, 3, 4])
@pytest.mark.parametrize('trailing', [(5,), (2, 5)])
def test_batch_padding_preserves_values_and_gradients(
    dtype: torch.dtype, rows: int, trailing: tuple[int, ...],
) -> None:
    value = torch.randn(rows, *trailing, dtype=dtype).transpose(-1, -2) if len(trailing) > 1 else (
        torch.randn(rows, *trailing, dtype=dtype))
    value.requires_grad_()
    reference = value.detach().clone().requires_grad_()
    padding = [0] * (2 * value.ndim)
    padding[-1] = 4 - rows
    expected = F.pad(reference, padding)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = _pad_batch_rows(value, 4)
        gradient: Tensor = torch.autograd.grad(actual.sum(), value)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gradient, torch.autograd.grad(expected.sum(), reference)[0],
                               rtol=0, atol=0)
    assert not any(event.key == 'aten::constant_pad_nd' for event in profile.key_averages())


def test_batch_padding_rejects_truncation() -> None:
    with pytest.raises(ValueError, match='truncate'):
        _pad_batch_rows(torch.ones(3, 4), 2)
