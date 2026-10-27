"""Shared score buckets preserve distribution, gradients, and lazy public rows."""

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from policy.action_diagnostics import action_head_collapse_counts
from policy.complete_action import ActionRole, action_role
from policy.query_buckets import QueryBucket, QueryScores
from tests.policy.test_batched_complete_actions import _examples, _models


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_bucket_statistics_match_ragged_reference_and_ignore_all_inf_padding(dtype: torch.dtype) -> None:
    torch.manual_seed(73)
    values = torch.randn(4, 8, dtype=dtype)
    values[1].fill_(-float('inf'))
    values[3].fill_(float('nan'))
    logits = values.requires_grad_()
    original = values.detach().clone().requires_grad_()
    bucket = QueryBucket.create(logits, (1, -1, 0, -1), (3, 0, 5, 0))
    targets = [4, 1]
    actual, correct = bucket.selected_statistics(targets)
    expected = torch.stack((-F.cross_entropy(original[0, :3].float()[None], torch.tensor([1])),
                            -F.cross_entropy(original[2, :5].float()[None], torch.tensor([4]))))
    torch.testing.assert_close(actual[[0, 2]], expected)
    assert correct[[0, 2]].tolist() == [original[0, :3].argmax() == 1,
                                      original[2, :5].argmax() == 4]
    assert torch.isfinite(actual).all()
    torch.autograd.backward(actual.sum())
    torch.autograd.backward(expected.sum())
    torch.testing.assert_close(logits.grad, original.grad)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[[1, 3]].count_nonzero() == 0


def test_selection_remap_retains_order_and_sums_shared_gradients() -> None:
    logits = torch.tensor([[1., 2., 3., 4.], [8., 9., 0., 0.]], requires_grad=True)
    scores = QueryScores(2, [QueryBucket.create(logits, (0, 1), (4, 2))])
    remapped = scores.remap(3, ((0, 0, (2, 0, 3)), (1, 0, (3, 1)), (2, 1, None)))
    rows = list(remapped)
    assert all(isinstance(row, Tensor) for row in rows)
    for row, expected in zip(rows, ([3., 1., 4.], [4., 2.], [8., 9.]), strict=True):
        assert isinstance(row, Tensor)
        torch.testing.assert_close(row, torch.tensor(expected))
    torch.autograd.backward(torch.stack([row.sum() for row in rows if isinstance(row, Tensor)]).sum())
    torch.testing.assert_close(logits.grad, torch.tensor([[1., 1., 1., 2.], [1., 1., 0., 0.]]))


@pytest.mark.parametrize('inference', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_public_row_read_with_gradients_disabled_keeps_bucket_graph(
    inference: bool, dtype: torch.dtype,
) -> None:
    source = torch.randn(2, 4, dtype=dtype, requires_grad=True)
    scores = QueryScores(2, [QueryBucket.create(source * 2, (0, 1), (3, 2))])
    with torch.inference_mode() if inference else torch.no_grad():
        row = scores[0]
        remaining = scores[1:]
    assert isinstance(row, Tensor)
    assert row.grad_fn is not None
    other = remaining[0]
    assert isinstance(other, Tensor)
    assert other.grad_fn is not None
    torch.autograd.backward(row.sum() + other.sum())
    torch.testing.assert_close(source.grad, source.new_tensor([[2., 2., 2., 0.], [2., 2., 0., 0.]]))


def test_bucket_diagnostics_match_public_rows_with_nonfinite_values_and_padding() -> None:
    logits = torch.tensor([
        [0., 0., 0., float('nan')], [float('nan'), 0., 0., 0.],
        [1., 8., float('inf'), 0.], [-float('inf')] * 4,
    ], requires_grad=True)
    scores = QueryScores(3, [QueryBucket.create(logits, (2, 0, 1, -1), (3, 2, 2, 0))])
    roles: tuple[ActionRole, ...] = ('target', 'source', 'source')
    labels = torch.tensor([0, 1, 2])
    expected = action_head_collapse_counts(list(scores), roles, labels)
    actual = action_head_collapse_counts(scores, roles, labels)
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual).all()
    assert not actual.requires_grad


@pytest.mark.parametrize('amp', [False, True])
def test_training_statistics_and_collapse_never_materialize_or_repad_score_rows(amp: bool) -> None:
    rows = _examples()
    model, reference = _models(rows)
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        memory = model.encode(rows)
        hidden, queries = model._sequence(memory, None)
        targets = []
        for query in queries:
            batch, step, selection = query.choice
            action = memory.trajectories[batch][step].action
            assert action is not None
            targets.append(query.options.index(action[selection]))
        with patch.object(QueryScores, '__getitem__', side_effect=AssertionError('materialized row')), \
                patch.object(QueryScores, '__iter__', side_effect=AssertionError('iterated rows')), \
                patch('policy.scene_trace._pad_rows', side_effect=AssertionError('repadded logits')), \
                patch('policy.action_diagnostics._pad_rows', side_effect=AssertionError('repadded diagnostics')):
            scores, probabilities, correct = model._selected_statistics(memory, hidden, queries, targets)
            counts = action_head_collapse_counts(
                scores, tuple(action_role(query.prefix) for query in queries), torch.tensor(targets))
        expected = reference.supervise(reference.encode(rows))
    assert isinstance(scores, QueryScores)
    atol, rtol = (0.003, 0.02) if amp else (3e-6, 3e-5)
    torch.testing.assert_close(probabilities, expected.choice_log_probs, atol=atol, rtol=rtol)
    torch.testing.assert_close(correct, expected.choice_correct)
    # BF16 scalar and batched GEMMs can straddle the near-flat cutoff.
    # Compare the reduction paths on identical logits, while probabilities and
    # logits below retain their independent numerical reference.
    expected_counts = action_head_collapse_counts(
        list(scores), tuple(action_role(query.prefix) for query in queries), torch.tensor(targets))
    torch.testing.assert_close(counts, expected_counts, atol=atol, rtol=rtol)
    assert not counts.requires_grad
    for row, other in zip(scores, expected.score_rows, strict=True):
        assert isinstance(row, Tensor) and isinstance(other, Tensor)
        torch.testing.assert_close(row, other, atol=atol, rtol=rtol)


def test_bucket_confident_and_forced_actions_keep_balanced_gradients() -> None:
    logits = torch.tensor([[9., -9., -9., float('nan')],
                           [3., float('nan'), float('inf'), -float('inf')],
                           [float('nan')] * 4], requires_grad=True)
    bucket = QueryBucket.create(logits, (0, 1, -1), (3, 1, 0))
    probabilities, correct = bucket.selected_statistics([0, 0])
    assert probabilities[0] < 0
    torch.testing.assert_close(probabilities[1:], torch.zeros(2), rtol=0, atol=0)
    assert correct.all()
    gradient, = torch.autograd.grad(-probabilities.sum(), logits)
    assert gradient[0, 0] < 0
    assert gradient[0].sum().abs() < 1e-13
    assert torch.isfinite(gradient).all()
    assert gradient[1:].count_nonzero() == 0
    assert gradient[0, 3] == 0
