from dataclasses import replace

import pytest

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.history import (
    ActionSubmission,
    ArchiveContinuity,
    DecisionRef,
    DecisionSnapshot,
    PolicyHistory,
    PolicyHistoryDisposition,
    PolicyHistoryError,
    SessionResult,
    SessionStatus,
)
from autospire.json_types import JSONObject
from autospire.publication import ExecutionEvidence, NativeProgress


def test_history_settles_choice_and_forced_evidence_into_one_causal_entry() -> None:
    end = CompleteAction("end_turn")
    travel = CompleteAction("travel", row=1, col=1)
    battle: JSONObject = {"state": "known", "value": {
        "enemies": {"state": "known", "value": [{}, {}, {}]},
    }}
    start = DecisionSnapshot(
        DecisionRef("run", 0), "native-0", "catalog", "publication",
        {"scene": {"type": "combat", "battle": battle}}, ActionSpace([ActionRoot(action=end), ActionRoot(action=travel)]),
    )
    middle = replace(
        start, ref=DecisionRef("run", 1), native_revision="native-1",
        observation={"scene": {"type": "map", "battle": battle}}, actions=ActionSpace([ActionRoot(action=travel)]),
    )
    terminal = replace(
        start, ref=DecisionRef("run", 2), native_revision="native-2", actions=None,
        observation={"scene": {"type": "terminal", "result": "victory"}},
    )
    first = SessionResult(
        ActionSubmission(start.ref, "request-0", end), SessionStatus.ADVANCED,
        previous_native_revision=start.native_revision, next=middle, substantive=True,
        evidence=ExecutionEvidence(NativeProgress(), continuity=ArchiveContinuity(
            enemy_pairs=((0, 2), (1, 0)), removed_enemies=(2,),
        )),
    )
    reveal: JSONObject = {"kind": "merchant_purchase_failure", "shop_entry": "shop:2", "status": "FailureSpace"}
    last = SessionResult(
        ActionSubmission(middle.ref, "request-1", travel), SessionStatus.TERMINAL,
        previous_native_revision=middle.native_revision, next=terminal, automatic=True,
        evidence=ExecutionEvidence(NativeProgress(), (reveal,), "partial", continuity=ArchiveContinuity(
            removed_enemies=(0,),
        )),
        outcome_source="run_ended_victory", producer_id="producer",
    )
    history = PolicyHistory(start)
    prefix = history.policy_input().history

    assert history.apply(first) is PolicyHistoryDisposition.COMMITTED
    assert history.settled.count == 0
    assert history.policy_input().decision == middle
    assert history.apply(first) is PolicyHistoryDisposition.DUPLICATE
    with pytest.raises(PolicyHistoryError, match="different execution facts"):
        history.apply(replace(first, evidence=ExecutionEvidence(NativeProgress())))
    with pytest.raises(PolicyHistoryError, match="matching native outcome"):
        history.apply(replace(last, outcome_source=None))
    assert history.current == middle

    assert history.apply(last) is PolicyHistoryDisposition.COMMITTED
    entry, = history.settled
    assert (entry.before, entry.after) == (start.ref, terminal.ref)
    assert entry.action == end
    assert entry.disclosures == (reveal,)
    assert entry.continuity == ArchiveContinuity(removed_enemies=(1, 2))
    assert history.execution.entries(after=1) == [last]
    assert prefix.count == 0
    assert history.policy_input() is None
