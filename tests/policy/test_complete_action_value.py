"""Terminal evidence stays outside the model's observable input sequence."""

import json
from pathlib import Path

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
    assert len(short.value_logits[0]) == 2
    assert short.value_logits[0].shape == (2, 4)
    torch.testing.assert_close(short.value_logits[0], changed.value_logits[0])
    torch.testing.assert_close(short.scores.logits, changed.scores.logits)


def test_value_bce_averages_positions_then_labelled_trajectories() -> None:
    model, step = selection()
    result = model.supervise(model.encode([
        [step, terminal(True)], [step, step, step, terminal(False)], [step],
    ]))
    assert result.value_count == 2
    assert result.value_position_count == 8
    assert tuple(len(row) for row in result.value_logits) == (2, 6)
    assert tuple(tuple(row.shape) for row in result.value_logits) == ((2, 4), (6, 4))
    assert result.value_targets == (1.0, 0.0)
    expected = torch.stack([
        F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target))
        for logits, target in zip(result.value_logits, result.value_targets, strict=True)
    ]).mean()
    torch.testing.assert_close(result.value_loss, expected)


def test_value_predictions_cannot_read_future_scene() -> None:
    model, step = selection()
    short = model.supervise(model.encode([[step, terminal(True)]]))
    longer = model.supervise(model.encode([[step, step, terminal(True)]]))
    torch.testing.assert_close(short.value_logits[0], longer.value_logits[0][:2])


def test_unlabelled_and_pending_history_exposes_four_probability_predictions() -> None:
    from dataclasses import replace

    model, step = selection()
    complete = model.predict_values(model.encode([[step]]))[0]
    pending = model.predict_values(model.encode([[replace(step, action=None)]]))[0]
    assert complete.logits.shape == (2, 4)
    assert pending.logits.shape == (1, 4)
    torch.testing.assert_close(pending.logits, complete.logits[:1])
    assert complete.mean.shape == complete.variance.shape == (2,)
    assert torch.all((complete.variance >= 0) & (complete.variance <= 0.25))
    assert torch.all((complete.mean >= 0) & (complete.mean <= 1))
