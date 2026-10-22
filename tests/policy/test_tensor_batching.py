"""Differentiable batching keeps policy distributions and training gradients."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

import policy.complete_action as complete_action
import policy.scene_trace as scene_trace
from policy.tensor_batching import _pad_rows
from tests.policy.test_batched_complete_actions import _examples, _models


@pytest.mark.parametrize('lengths', [(3, 3), (3, 1, 0, 2), (0, 0)])
@pytest.mark.parametrize('trailing', [(), (4,), (2, 3)])
@pytest.mark.parametrize('padding_value', [0.0, -float('inf')])
@pytest.mark.parametrize('bucket_length', [None, 4])
def test_row_batching_keeps_values_and_input_gradients(
    lengths: tuple[int, ...], trailing: tuple[int, ...], padding_value: float,
    bucket_length: int | None,
) -> None:
    rows = [torch.randn(length, *trailing, requires_grad=True) for length in lengths]
    original = [row.detach().clone().requires_grad_() for row in rows]
    result = _pad_rows(rows, padding_value, length=bucket_length)
    expected = _legacy_pad_rows(original, padding_value, length=bucket_length)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    # Padded -inf logits must never enter the objective, just as in masked CE.
    weights = torch.randn_like(result)
    actual_loss = (result.masked_fill(~torch.isfinite(result), 0) * weights).sum()
    expected_loss = (expected.masked_fill(~torch.isfinite(expected), 0) * weights).sum()
    gradients = torch.autograd.grad(actual_loss, rows)
    reference = torch.autograd.grad(expected_loss, original)
    for left, right in zip(gradients, reference, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def _legacy_pad_rows(rows: Sequence[Tensor], padding_value: float = 0.0, *,
                     length: int | None = None) -> Tensor:
    result: Tensor = nn.utils.rnn.pad_sequence(list(rows), batch_first=True,
                                             padding_value=padding_value)
    if length is None or length == result.shape[1]:
        return result
    padding = [0] * (2 * (result.ndim - 1))
    padding[-1] = length - result.shape[1]
    return torch.nn.functional.pad(result, padding, value=padding_value)


@pytest.mark.parametrize('first_dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('bucket_length', [None, 4])
def test_row_batching_preserves_first_row_dtype_and_conversion_gradients(
    first_dtype: torch.dtype, bucket_length: int | None,
) -> None:
    second_dtype = torch.bfloat16 if first_dtype == torch.float32 else torch.float32
    rows = [torch.randn(2, dtype=first_dtype, requires_grad=True),
            torch.randn(3, dtype=second_dtype, requires_grad=True)]
    original = [row.detach().clone().requires_grad_() for row in rows]
    result = _pad_rows(rows, length=bucket_length)
    expected = _legacy_pad_rows(original, length=bucket_length)
    assert result.dtype == expected.dtype == first_dtype
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    weights = torch.randn_like(result)
    gradients = torch.autograd.grad((result * weights).sum(), rows)
    reference = torch.autograd.grad((expected * weights).sum(), original)
    for left, right in zip(gradients, reference, strict=True):
        assert left.dtype == right.dtype
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize('lengths', [(3, 3), (0, 3, 1), (1, 2)])
@pytest.mark.parametrize('bucket_length', [None, 4])
def test_row_batching_passes_numerical_first_and_second_derivative_checks(
    lengths: tuple[int, ...], bucket_length: int | None,
) -> None:
    rows = tuple(torch.randn(length, 2, dtype=torch.float64, requires_grad=True)
                 for length in lengths)

    def function(*values: Tensor) -> Tensor:
        return _pad_rows(values, length=bucket_length)

    assert torch.autograd.gradcheck(function, rows)
    assert torch.autograd.gradgradcheck(function, rows)


def test_row_bucket_rejects_truncation() -> None:
    with pytest.raises(ValueError, match='cannot truncate'):
        _pad_rows([torch.randn(3, 2)], length=2)


def test_row_batching_backward_avoids_full_batch_copies() -> None:
    rows = [torch.randn(index % 4, 16, requires_grad=True) for index in range(32)]
    output = _pad_rows(rows)
    objective = (output * torch.randn_like(output)).sum()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        torch.autograd.grad(objective, rows)
    calls = {event.key: event.count for event in profile.key_averages()}
    assert calls.get('aten::copy_', 0) == 0
    assert calls.get('aten::empty', 0) == 0
    assert calls.get('aten::unbind', 0) == 1


@pytest.mark.parametrize('amp', [False, True], ids=['fp32', 'bf16'])
@pytest.mark.parametrize('checkpointed', [False, True])
@pytest.mark.parametrize('forced_first', [False, True])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_policy_row_batching_preserves_loss_and_all_parameter_gradients(
    amp: bool, checkpointed: bool, forced_first: bool, device: str,
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None],
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    rows = _examples()
    if forced_first:
        rows[0] = [rows[0][2], *rows[0][:2], *rows[0][3:]]
    actual, _ = _models(rows)
    actual.to(device)
    reference = deepcopy(actual)
    actual.set_activation_checkpointing(checkpointed)
    reference.set_activation_checkpointing(checkpointed)
    with torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext():
        memory = actual.encode(rows)
        result = actual.supervise(memory)
    gradients = torch.autograd.grad(result.loss + result.value_loss, tuple(actual.parameters()),
                                    allow_unused=True)

    def legacy_operations(indices: Tensor) -> Tensor:
        operation_ids: list[int] = indices.tolist()
        return torch.stack([reference.action_head.operations.weight[index]
                            for index in operation_ids])

    with monkeypatch.context() as legacy:
        legacy.setattr(complete_action, '_pad_rows', _legacy_pad_rows)
        legacy.setattr(scene_trace, '_pad_rows', _legacy_pad_rows)
        legacy.setattr(reference.action_head.operations, 'forward', legacy_operations)
        with torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext():
            original = reference.encode(rows)
            # Restore the former separate indexing graph at every Scene row.
            original.__dict__['_summary_rows'] = tuple(
                original.summaries[index] for index in range(len(original.summaries)))
            expected = reference.supervise(original)
        original_gradients = torch.autograd.grad(
            expected.loss + expected.value_loss, tuple(reference.parameters()), allow_unused=True)
    assert result.scores.tokens == expected.scores.tokens
    assert result.choices == expected.choices
    assert result.value_count == expected.value_count
    assert result.value_position_count == expected.value_position_count
    atol, rtol = (0.0, 0.0) if device == 'cpu' else ((0.003, 0.02) if amp else (3e-6, 3e-5))
    torch.testing.assert_close(result.targets, expected.targets, rtol=0, atol=0)
    torch.testing.assert_close(result.scores.logits, expected.scores.logits, rtol=rtol, atol=atol)
    torch.testing.assert_close(result.loss, expected.loss, rtol=rtol, atol=atol)
    torch.testing.assert_close(result.value_loss, expected.value_loss, rtol=rtol, atol=atol)
    max_difference = 0.0
    grad_atol, grad_rtol = ((0.003, 0.03) if amp else (3e-6, 3e-5)) if device == 'mps' else (
        2e-7, 2e-5)
    for (name, _), gradient, original_gradient in zip(
        actual.named_parameters(), gradients, original_gradients, strict=True,
    ):
        assert (gradient is None) == (original_gradient is None), name
        if gradient is not None and original_gradient is not None:
            max_difference = max(max_difference, (gradient - original_gradient).abs().max().item())
            torch.testing.assert_close(gradient, original_gradient, rtol=grad_rtol, atol=grad_atol,
                                       msg=lambda message: f'{name}: {message}')
    record_property('max_gradient_abs_difference', max_difference)
    record_property('loss_abs_difference', abs((result.loss - expected.loss).item()))
    record_property('value_loss_abs_difference', abs((result.value_loss - expected.value_loss).item()))


def test_summary_rows_share_one_backward_join_across_prefix_views() -> None:
    rows = _examples()
    model, _ = _models(rows)
    memory = model.encode(rows)
    # Isolate this join from unrelated indexing inside the Scene encoder.
    memory = replace(memory, summaries=memory.summaries.detach().requires_grad_())
    prefix = memory.prefix(0, 2)
    assert prefix._summary_rows is memory._summary_rows
    # Prefix retains the original scene indices, including Scenes from other
    # trajectories; its views must continue to refer to the same summary rows.
    for index in prefix.scene_indices[0]:
        torch.testing.assert_close(prefix._summary_rows[index], memory.summaries[index])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        objective = torch.stack([row.square().sum() for row in memory._summary_rows]).sum()
        torch.autograd.grad(objective, memory.summaries)
    calls = {event.key: event.count for event in profile.key_averages()}
    assert calls.get('aten::select_backward', 0) == 0


@pytest.mark.parametrize('inference', [False, True])
def test_summary_cache_first_read_without_grad_preserves_training_graph(inference: bool) -> None:
    rows = _examples()
    actual, _ = _models(rows)
    reference = deepcopy(actual)
    memory = actual.encode(rows)
    with torch.inference_mode() if inference else torch.no_grad():
        memory.prefix(0, 2)
    loss = actual.supervise(memory).loss
    expected = reference.supervise(reference.encode(rows)).loss
    gradients = torch.autograd.grad(loss, tuple(actual.parameters()), allow_unused=True)
    originals = torch.autograd.grad(expected, tuple(reference.parameters()), allow_unused=True)
    for left, right in zip(gradients, originals, strict=True):
        assert (left is None) == (right is None)
        if left is not None and right is not None:
            torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_summary_cache_accepts_memory_created_in_inference_mode() -> None:
    rows = _examples()
    model, _ = _models(rows)
    model.eval()
    with torch.inference_mode():
        memory = model.encode(rows)
        assert memory.summaries.is_inference()
        for index, row in enumerate(memory._summary_rows):
            assert row.is_inference()
            torch.testing.assert_close(row, memory.summaries[index], rtol=0, atol=0)
        result = model.supervise(memory)
        assert torch.isfinite(result.loss + result.value_loss)
