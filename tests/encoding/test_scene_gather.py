"""Batched entity routing preserves the former per-Scene selection semantics."""

from collections.abc import Sequence

import pytest
import torch
from torch import Tensor

from encoding.scene_encoder import _gather_scene_rows


def _legacy_select(values: Tensor, indices: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    rows = [row.index_select(0, selected.to(values.device))
            for row, selected in zip(values.unbind(0), indices, strict=True)]
    vectors = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    lengths = torch.tensor([len(row) for row in indices], device=values.device)
    mask = torch.arange(vectors.shape[1], device=values.device)[None, :] < lengths[:, None]
    return vectors, mask


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('selections', [
    [[4, 1, 4], [], [2]],
    [[], [], []],
    [[0], [0], [0]],
])
def test_batched_selection_matches_old_outputs_padding_and_gradients(
    dtype: torch.dtype, selections: list[list[int]],
) -> None:
    torch.manual_seed(37)
    expected_input = torch.randn(3, 5, 8, dtype=dtype, requires_grad=True)
    actual_input = expected_input.detach().clone().requires_grad_()
    indices = [torch.tensor(selected, dtype=torch.int64) for selected in selections]
    expected, expected_mask = _legacy_select(expected_input, indices)
    actual, actual_mask = _gather_scene_rows(actual_input, indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)
    assert actual.dtype == dtype
    assert torch.count_nonzero(actual[~actual_mask]) == 0
    gradient = torch.randn_like(expected)
    torch.autograd.backward(expected, gradient)
    torch.autograd.backward(actual, gradient)
    torch.testing.assert_close(actual_input.grad, expected_input.grad, rtol=0, atol=0)


def test_padding_does_not_leak_nonfinite_unselected_rows() -> None:
    values = torch.tensor([[[float('nan')], [2.0]], [[3.0], [4.0]]], requires_grad=True)
    indices = [torch.tensor([1]), torch.tensor([], dtype=torch.int64)]
    actual, mask = _gather_scene_rows(values, indices)
    expected, expected_mask = _legacy_select(values, indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(mask, expected_mask)
    torch.autograd.backward(actual.sum())
    torch.testing.assert_close(values.grad, torch.tensor([[[0.0], [1.0]], [[0.0], [0.0]]]))


def test_empty_entity_batch_retains_empty_gradient_path() -> None:
    values = torch.empty(2, 0, 8, requires_grad=True)
    indices = [torch.empty(0, dtype=torch.int64) for _ in range(2)]
    actual, mask = _gather_scene_rows(values, indices)
    assert actual.shape == (2, 0, 8)
    assert mask.shape == (2, 0)
    torch.autograd.backward(actual.sum())
    assert values.grad is not None
    assert values.grad.shape == values.shape


@pytest.mark.parametrize('count', [1, 32])
def test_device_selection_dispatches_once_per_batch(count: int) -> None:
    values = torch.randn(count, 5, 8)
    indices = [torch.tensor([4, 1]) for _ in range(count)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        _gather_scene_rows(values, indices)
    operations = {event.key: event.count for event in profile.key_averages()}
    assert operations.get('aten::gather', 0) == 1
    assert operations.get('aten::index_select', 0) == 0
