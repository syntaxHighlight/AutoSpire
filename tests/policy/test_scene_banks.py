"""Persistent object buckets preserve ordering, masks and shared gradients."""

from collections.abc import Sequence
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from policy.scene_banks import SceneObjectBank
from policy.scene_trace import TraceMemory
from policy.tensor_batching import _pad_rows
from tests.policy.test_scene_encoding_batching import _model, _step


def _groups(dtype: torch.dtype) -> tuple[tuple[Tensor, ...], tuple[tuple[int, ...], ...]]:
    torch.manual_seed(31)
    values = tuple(torch.randn(shape, dtype=dtype, requires_grad=True)
                   for shape in ((2, 4, 3), (2, 2, 3), (2, 1, 3)))
    return values, ((2, 4), (2, 0), (0, 1))


def _expected_rows(groups: Sequence[Tensor], lengths: Sequence[Sequence[int]]) -> list[Tensor]:
    return [torch.cat([value[row, :sizes[row]]
                       for value, sizes in zip(groups, lengths, strict=True)])
            for row in range(groups[0].shape[0])]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_multibucket_gather_preserves_order_padding_repeats_and_gradients(dtype: torch.dtype) -> None:
    groups, lengths = _groups(dtype)
    first = SceneObjectBank.from_groups(groups, lengths)
    other_values = torch.randn((1, 3, 3), dtype=dtype, requires_grad=True)
    second = SceneObjectBank.from_groups((other_values,), ((3,),))
    bank = SceneObjectBank.combine(((first, 1), (second, 0), (first, 0)), groups[0])
    assert bank.lengths == (5, 3, 4)

    actual, valid = bank.gather((2, 0, 2, 1), 6, batch_capacity=5)
    rows = _expected_rows(groups, lengths)
    ordered = [rows[0], rows[1], rows[0], other_values[0]]
    expected = torch.stack([F.pad(row, (0, 0, 0, 6 - len(row))) for row in ordered]
                           + [groups[0].new_zeros((6, 3))])
    assert actual.shape == (5, 6, 3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(valid, torch.arange(6)[None] < torch.tensor((4, 5, 4, 3, 0))[:, None])
    selected = bank.gather_objects(((0, 4), (2, 2), (0, 4), (1, 1)))
    expected_selected = torch.stack((rows[1][4], rows[0][2], rows[1][4], other_values[0, 1]))
    torch.testing.assert_close(selected, expected_selected)
    assert '_rows' not in bank.__dict__
    assert '_rows' not in first.__dict__

    sources = (*groups, other_values)
    actual_gradients = torch.autograd.grad(
        actual.float().square().sum() + selected.float().square().sum(), sources,
        retain_graph=True)
    expected_gradients = torch.autograd.grad(
        expected.float().square().sum() + expected_selected.float().square().sum(), sources)
    for observed, wanted in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(observed, wanted)


def test_gather_zero_object_scenes_and_empty_requests_have_explicit_capacities() -> None:
    source = torch.empty((2, 0, 3), requires_grad=True)
    bank = SceneObjectBank.from_groups((source,), ((0, 0),))
    objects, valid = bank.gather((1, 0), 2, batch_capacity=3)
    assert objects.shape == (3, 2, 3)
    assert not valid.any()
    assert torch.count_nonzero(objects) == 0
    torch.autograd.backward(objects.sum())
    assert source.grad is not None
    assert source.grad.shape == source.shape
    empty, empty_valid = bank.gather((), 4, batch_capacity=2)
    assert empty.shape == (2, 4, 3)
    assert not empty_valid.any()
    with pytest.raises(ValueError, match='truncate requested rows'):
        bank.gather((0, 1), 0, batch_capacity=1)


def test_gather_rejects_object_truncation_and_out_of_scene_references() -> None:
    groups, lengths = _groups(torch.float32)
    bank = SceneObjectBank.from_groups(groups, lengths)
    with pytest.raises(ValueError, match='truncate a scene'):
        bank.gather((0, 1), 4)
    for index in (-1, 5):
        with pytest.raises(IndexError, match='outside its scene'):
            bank.gather_objects(((1, index),))


def test_scene_gather_uses_only_final_feature_capacities_for_changing_live_counts() -> None:
    groups, lengths = _groups(torch.float32)
    first = SceneObjectBank.from_groups(groups, lengths)
    other = SceneObjectBank.from_rows((torch.randn((3, 3)),), groups[0])
    bank = SceneObjectBank.combine(((first, 0), (other, 0), (first, 1)), groups[0])
    shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    original = Tensor.index_select

    def capture(values: Tensor, dimension: int, selected: Tensor) -> Tensor:
        result = original(values, dimension, selected)
        shapes.append((tuple(selected.shape), tuple(result.shape)))
        return result

    with patch.object(Tensor, 'index_select', capture), patch(
        'torch.nn.functional.pad', side_effect=AssertionError('unexpected feature padding'),
    ), patch('torch.cat', side_effect=AssertionError('unexpected live-row concatenation')):
        for scenes in ((0,), (1, 0), (2, 1, 0), (2, 2, 0, 1)):
            values, valid = bank.gather(scenes, 8, batch_capacity=4)
            assert values.shape == (4, 8, 3)
            assert valid.shape == (4, 8)
    assert shapes
    assert all(selected == (32,) and result == (32, 3) for selected, result in shapes)


def test_public_legacy_rows_first_read_under_no_grad_keeps_later_gradients() -> None:
    raw = (torch.randn((3, 4), requires_grad=True), torch.randn((1, 4), requires_grad=True))
    memory = TraceMemory((), (), torch.empty((0, 4)), (), raw, (('a', 'b', 'c'), ('d',)))
    with torch.no_grad():
        bank = memory.object_bank
        legacy = bank[0]
    assert legacy.requires_grad
    gathered, _ = bank.gather((0, 1, 0), 3)
    torch.autograd.backward(gathered.sum())
    torch.testing.assert_close(raw[0].grad, torch.full_like(raw[0], 2))
    torch.testing.assert_close(raw[1].grad, torch.ones_like(raw[1]))


@pytest.mark.parametrize('first_dtype', [torch.float32, torch.bfloat16])
def test_legacy_mixed_precision_rows_keep_precision_until_first_request_conversion(
    first_dtype: torch.dtype,
) -> None:
    second_dtype = torch.bfloat16 if first_dtype == torch.float32 else torch.float32
    rows = tuple((torch.arange(length * 3).reshape(length, 3) * 0.01234567).to(dtype).requires_grad_()
                 for length, dtype in ((2, first_dtype), (3, second_dtype), (1, first_dtype)))
    bank = SceneObjectBank.from_rows(rows, rows[0])
    assert bank.lengths == (2, 3, 1)
    for index, original in enumerate(rows):
        assert bank[index].dtype == original.dtype
        torch.testing.assert_close(bank[index], original, rtol=0, atol=0)
        gathered, _ = bank.gather((index,), 4)
        assert gathered.dtype == original.dtype
        torch.testing.assert_close(gathered[0, :len(original)], original, rtol=0, atol=0)
        if gathered.dtype == torch.float32:
            assert torch.nn.Linear(3, 2)(gathered).dtype == torch.float32
    for indices in ((0, 1, 2, 0), (1, 2, 0)):
        actual, _ = bank.gather(indices, 4, batch_capacity=4)
        expected = _pad_rows([rows[index] for index in indices], length=4)
        expected = torch.cat((expected, expected.new_zeros((4 - len(indices), 4, 3))))
        assert actual.dtype == rows[indices[0]].dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        observed = torch.autograd.grad(actual.float().square().sum(), rows, retain_graph=True)
        wanted = torch.autograd.grad(expected.float().square().sum(), rows, retain_graph=True)
        for gradient, reference in zip(observed, wanted, strict=True):
            torch.testing.assert_close(gradient, reference)


def test_encoded_memory_and_teacher_actions_keep_buckets_lazy() -> None:
    step = _step()
    model = _model(step)
    memory = model.encode(((step, step), (step,)))
    bank = memory.object_bank
    assert memory.objects is bank
    assert bank.lengths == tuple(len(refs) for refs in memory.references)
    model._sequence(memory, None)
    assert '_rows' not in bank.__dict__
    prefix = memory.prefix(0, 1)
    assert prefix.object_bank is bank
    assert prefix.objects is bank
