"""Event exit checks frozen page evidence rather than the final page alone."""

from collections import Counter
from types import SimpleNamespace

import pytest

from autospire.replay.execution.event_stage import EventChoiceStage, EventEffectJournal


def require(ok, message):
    if not ok:
        raise ValueError(message)


@pytest.mark.parametrize("fault", [None, "relic", "resource"])
def test_event_page_snapshot_cannot_be_rewritten_or_replaced_by_later_state(fault):
    choice = EventChoiceStage(1, 1, "EVENT", 0, 0, "EVENT:PAGE", Counter(), 1, 1)
    logs = [{"t": "outcome"}, {"t": "relic", "s": 2, "id": "TEST", "act": 1, "floor": 1}]
    native = {"autospire": {"relics": [] if fault == "relic" else [{"kind": "RELIC.TEST"}]}}
    errors = ["gold mismatch"] if fault == "resource" else []
    journal = EventEffectJournal()
    journal.capture(choice, logs, 2, native, [], 3, errors)
    native["autospire"]["relics"] = [{"kind": "RELIC.OTHER"}]
    logs[1]["id"] = "OTHER"
    choice.prior_relics["TEST"] = 99
    errors.clear()
    run = SimpleNamespace(check=require, checks=Counter(), validated_event_stages=[], seq=10)
    if fault:
        with pytest.raises(ValueError, match="gold mismatch" if fault == "resource" else "relic mismatch"):
            journal.settle(run)
        assert journal.pending and run.validated_event_stages == []
    else:
        journal.settle(run)
        assert not journal.pending
        assert run.validated_event_stages[0]["observed_at_sequence"] == 3
        assert run.validated_event_stages[0]["checked_at_sequence"] == 10
        assert run.checks["completed_event_relic"] == 1
