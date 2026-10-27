"""Terminal evidence stays outside the model's observable input sequence."""

import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import TraceStep
from tests.policy.test_complete_action_distribution import selection


def terminal(victory: bool) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/terminal.json').read_text())['state']
    raw['victory'] = victory
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    return TraceStep(observation, ActionSpace.from_response(raw), terminal_outcome=float(victory))


def test_terminal_evidence_needs_no_terminal_vocabulary_and_no_extra_history() -> None:
    model, step = selection()
    # The model vocabulary contains only the nonterminal decision's categories.
    short = model.supervise(model.encode([[step, terminal(True)]]))
    changed = model.supervise(model.encode([[step, terminal(False)]]))
    assert short.value_count == 1
    assert short.value_position_count == 2
    assert len(short.value_predictions[0]) == 2
    assert short.value_predictions[0].shape == (2,)
    torch.testing.assert_close(short.value_predictions[0], changed.value_predictions[0])
    torch.testing.assert_close(short.scores.logits, changed.scores.logits)


def test_value_huber_averages_positions_then_labelled_trajectories() -> None:
    model, step = selection()
    result = model.supervise(model.encode([
        [step, terminal(True)], [step, step, step, terminal(False)], [step],
    ]))
    assert result.value_count == 2
    assert result.value_position_count == 8
    assert tuple(len(row) for row in result.value_predictions) == (2, 6)
    assert tuple(tuple(row.shape) for row in result.value_predictions) == ((2,), (6,))
    assert tuple(row[0].item() for row in result.return_targets) == (1.0, 0.0)
    expected = torch.stack([
        F.huber_loss(logits, target)
        for logits, target in zip(result.value_predictions, result.return_targets, strict=True)
    ]).mean()
    torch.testing.assert_close(result.value_loss, expected)


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
@pytest.mark.parametrize('value_loss_kind', ['huber', 'mse'])
def test_value_supervision_matches_separate_predictions_and_gradients(
    amp: bool, checkpointed: bool, value_loss_kind: str,
) -> None:
    model, step = selection()
    model.train()
    reference = deepcopy(model)
    model.set_activation_checkpointing(checkpointed)
    reference.set_activation_checkpointing(checkpointed)
    rows = [[step, terminal(True)], [step, step, step, terminal(False)], [step]]
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        result = model.supervise(model.encode(rows), value_loss_kind=value_loss_kind)
        predictions = reference.predict_values(reference.encode(rows))
        expected = torch.stack([
            (F.huber_loss(prediction.values, torch.full_like(prediction.values, target))
             if value_loss_kind == 'huber' else
             0.5 * F.mse_loss(prediction.values, torch.full_like(prediction.values, target)))
            for prediction, target in zip(predictions[:2], (1.0, 0.0), strict=True)
        ]).mean()
    assert result.value_count == 2
    assert result.value_position_count == 8
    atol, rtol = (0.003, 0.03) if amp else (3e-6, 3e-5)
    torch.testing.assert_close(result.value_loss, expected, atol=atol, rtol=rtol)
    for logits, prediction in zip(result.value_predictions, predictions[:2], strict=True):
        torch.testing.assert_close(logits, prediction.values, atol=atol, rtol=rtol)
    actual_gradients = torch.autograd.grad(result.value_loss, tuple(model.parameters()),
                                          allow_unused=True)
    expected_gradients = torch.autograd.grad(expected, tuple(reference.parameters()),
                                            allow_unused=True)
    for actual, original in zip(actual_gradients, expected_gradients, strict=True):
        assert (actual is None) == (original is None)
        if actual is not None and original is not None:
            torch.testing.assert_close(actual, original, atol=atol, rtol=rtol)


def test_value_predictions_cannot_read_future_scene() -> None:
    model, step = selection()
    short = model.supervise(model.encode([[step, terminal(True)]]))
    longer = model.supervise(model.encode([[step, step, terminal(True)]]))
    torch.testing.assert_close(short.value_predictions[0], longer.value_predictions[0][:2])


def test_supervision_rejects_unknown_value_loss_kind_without_return_labels() -> None:
    model, step = selection()
    with pytest.raises(ValueError, match='value loss kind'):
        model.supervise(model.encode([[step]]), value_loss_kind='mae')


def test_unlabelled_and_pending_history_exposes_scalar_returns() -> None:
    from dataclasses import replace

    model, step = selection()
    complete = model.predict_values(model.encode([[step]]))[0]
    pending = model.predict_values(model.encode([[replace(step, action=None)]]))[0]
    assert complete.values.shape == (2,)
    assert pending.values.shape == (1,)
    torch.testing.assert_close(pending.values, complete.values[:1])
    assert complete.values.dtype == torch.float32
    assert torch.isfinite(complete.values).all()
