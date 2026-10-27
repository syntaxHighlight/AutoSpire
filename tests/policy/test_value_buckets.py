"""Value learning keeps capacity shapes and preserves trajectory weighting."""

from copy import deepcopy

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from policy.value import ValueHead
from policy.value_buckets import ValueBucket


def _gradient(value: Tensor) -> Tensor:
    gradient = value.grad
    assert gradient is not None
    return gradient


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('kind', ['huber', 'mse'])
def test_value_bucket_matches_ragged_predictions_losses_weights_and_gradients(
    amp: bool, kind: str,
) -> None:
    torch.manual_seed(821)
    head = ValueHead(8)
    reference_head = deepcopy(head)
    hidden = torch.randn(7, 8, 13).transpose(1, 2).requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    batches = [5, 1, 6, 0, 3]
    returns = [(1.1, 0.7), (0.8, 0.3, 0.1), (0.5,) * 5, (0.2, 0.0), (1.0,)]
    lengths = [2 * len(row) for row in returns]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        bucket = ValueBucket.evaluate(head, hidden, batches, returns)
        actual_loss = bucket.loss_sum(kind=kind)
        expected_predictions = reference_head(torch.cat([
            reference_hidden[batch, :length]
            for batch, length in zip(batches, lengths, strict=True)])).float().split(lengths)
        expected_targets = tuple(torch.tensor(row).repeat_interleave(2) for row in returns)
        expected_loss = torch.stack([
            (F.huber_loss(prediction, target) if kind == 'huber' else
             0.5 * F.mse_loss(prediction, target)) for prediction, target in zip(
                expected_predictions, expected_targets, strict=True)]).sum()
    assert bucket.predictions.shape == (6, 12)
    predictions, targets = bucket.public_rows()
    atol, rtol = (3e-3, 3e-2) if amp else (3e-6, 3e-5)
    torch.testing.assert_close(actual_loss, expected_loss, atol=atol, rtol=rtol)
    weights = bucket.action_weights(strength=0.7, temperature=0.5, minimum=0.2, maximum=5)
    assert not weights.requires_grad
    for index, (prediction, target, expected_prediction, expected_target) in enumerate(zip(
            predictions, targets, expected_predictions, expected_targets, strict=True)):
        torch.testing.assert_close(prediction, expected_prediction, atol=atol, rtol=rtol)
        torch.testing.assert_close(target, expected_target, atol=0, rtol=0)
        advantage = (expected_target[::2] - expected_prediction[::2].detach()) / 0.5
        expected_weights = 1 + 0.7 * (advantage.exp().clamp(0.2, 5) - 1)
        torch.testing.assert_close(weights[index, :len(expected_weights)], expected_weights,
                                   atol=atol, rtol=rtol)
    torch.autograd.backward(actual_loss)
    torch.autograd.backward(expected_loss)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=atol, rtol=rtol)
    for parameter, reference in zip(head.parameters(), reference_head.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference.grad, atol=atol, rtol=rtol)
    assert torch.count_nonzero(_gradient(hidden)[[2, 4]]) == 0
    for batch, length in zip(batches, lengths, strict=True):
        assert torch.count_nonzero(_gradient(hidden)[batch, length:]) == 0


def test_mse_keeps_large_error_gradients_and_matches_huber_for_small_errors() -> None:
    predictions = torch.tensor([[0.5, 3.0, 100.0], [-2.0, 100.0, 100.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    bucket = ValueBucket(predictions, torch.zeros_like(predictions), valid, (0, 1), (2, 1))
    huber = bucket.loss_sum()
    torch.testing.assert_close(huber, bucket.loss_sum(kind='huber'))
    huber_gradient, = torch.autograd.grad(huber, predictions)
    mse = bucket.loss_sum(kind='mse')
    mse_gradient, = torch.autograd.grad(mse, predictions)
    # Each trajectory has equal total weight despite their unequal valid lengths.
    torch.testing.assert_close(huber, torch.tensor((0.125 + 2.5) / 2 + 1.5))
    torch.testing.assert_close(mse, torch.tensor((0.125 + 4.5) / 2 + 2.0))
    torch.testing.assert_close(huber_gradient, torch.tensor([[0.25, 0.5, 0.0], [-1.0, 0.0, 0.0]]))
    torch.testing.assert_close(mse_gradient, torch.tensor([[0.25, 1.5, 0.0], [-2.0, 0.0, 0.0]]))


def test_value_bucket_rejects_unknown_loss_kind() -> None:
    bucket = ValueBucket.evaluate(ValueHead(8), torch.zeros(1, 2, 8), [0], [(1.0,)])
    with pytest.raises(ValueError, match='value loss kind'):
        bucket.loss_sum(kind='mae')


class _ShapeValueHead(ValueHead):
    def __init__(self) -> None:
        super().__init__(8)
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, hidden: Tensor) -> Tensor:
        self.shapes.append(tuple(hidden.shape))
        return super().forward(hidden)


def test_value_head_keeps_both_bucket_axes_when_real_trajectory_lengths_change() -> None:
    head = _ShapeValueHead()
    for count in (5, 6):
        returns = [(0.4,)] * (count - 1) + [(0.2,) * count]
        bucket = ValueBucket.evaluate(head, torch.randn(count, 2 * count, 8),
                                      list(range(count)), returns)
        assert bucket.valid.sum().item() == 4 * count - 2
        assert len(bucket.public_rows()[0]) == count
    assert head.shapes == [(6, 12, 8), (6, 12, 8)]


@pytest.mark.parametrize(('batches', 'returns', 'message'), [
    ([], [], 'nonempty'),
    ([0], [()], 'nonempty'),
    ([0, 1], [(1.0,)], 'nonempty'),
    ([2], [(1.0,)], 'fit hidden'),
    ([0], [(1.0, 1.0)], 'fit hidden'),
])
def test_value_bucket_rejects_inconsistent_metadata(
    batches: list[int], returns: list[tuple[float, ...]], message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ValueBucket.evaluate(ValueHead(8), torch.zeros(2, 2, 8), batches, returns)
