"""Retired combat evidence stays immutable across replay tracking lifecycles."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay.execution.blocked_auto_tracking import BlockedAutoTracking
from autospire.replay.execution.turn_end_card_tracking import TurnEndCardTracking
from tests.replay.evidence.test_blocked_auto import fixture as blocked_fixture
from tests.replay.evidence.test_turn_end_cards import fixture as turn_end_fixture


def require(condition, message):
    if not condition:
        raise ValueError(message)


def owned_tracking(kind, *, consumed):
    if kind == "blocked":
        timeline, _, evidence, source, proof = blocked_fixture()
        timeline.bind_after_input(evidence, proof)
        if consumed:
            timeline.consume_source(source, 1347, proof)
        tracker = BlockedAutoTracking(timeline=timeline, input=proof)
    else:
        timeline, evidence, flush, args = turn_end_fixture()
        timeline.observe(evidence)
        if consumed:
            timeline.consume_flush(flush, **args)
        tracker = TurnEndCardTracking(timeline=timeline)
    run = SimpleNamespace(
        state={"replay_evidence": evidence},
        check=require,
        blocked_auto=tracker if kind == "blocked" else BlockedAutoTracking(),
    )
    return tracker, run, evidence


@pytest.mark.parametrize("kind", ["blocked", "turn_end"])
def test_retirement_does_not_close_an_unconsumed_combat(kind):
    tracker, run, _ = owned_tracking(kind, consumed=False)
    timeline = tracker.timeline
    with pytest.raises(ValueError, match="unconsumed"):
        tracker.retire(run)
    assert tracker.timeline is timeline
    assert tracker.retired_evidence == {}


@pytest.mark.parametrize("kind", ["blocked", "turn_end"])
def test_retired_native_receipts_are_frozen_and_cannot_be_rewritten(kind):
    tracker, run, evidence = owned_tracking(kind, consumed=True)
    tracker.retire(run)
    frozen = deepcopy(tracker.retired_evidence)
    assert tracker.timeline is None
    # A later engine snapshot can share mutable containers with the previous
    # snapshot; retired validation must compare against the owned frozen copy.
    field = "blocked_auto_events" if kind == "blocked" else "turn_end_card_events"
    evidence[field][0]["card_ref"] = "rewritten-card"
    with pytest.raises(ValueError, match="retired .* history changed"):
        tracker.observe(run)
    assert tracker.retired_evidence == frozen
    fresh = BlockedAutoTracking() if kind == "blocked" else TurnEndCardTracking()
    assert fresh.available is False and fresh.retired_evidence == {}


@pytest.mark.parametrize("kind", ["blocked", "turn_end"])
def test_capability_remains_required_after_combat_retirement(kind):
    tracker, run, evidence = owned_tracking(kind, consumed=True)
    tracker.retire(run)
    field = "blocked_auto_history_version" if kind == "blocked" else "turn_end_card_history_version"
    del evidence[field]
    with pytest.raises(ValueError, match="capability disappeared"):
        tracker.observe(run)
