"""Chronological ownership, mixed adapter budgets and bounded continuation."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay.recovery.in_process_checkpoint import ExternalCombatCheckpointExecution
from autospire.replay.recovery.recovery_session import (
    RecoveryHandoff,
    RecoverySession,
    reload_budget,
)
from tests.replay.recovery.test_external_combat_checkpoint import (
    abandoned_attempt,
    armed,
    entered,
    synthetic_restored_opening,
)


@pytest.mark.parametrize("limit", [1, 3, 8, 100])
def test_shared_budget_accepts_any_positive_integer(limit):
    assert reload_budget(limit) == limit


@pytest.mark.parametrize("limit", [True, False, None, 0, -1, 1.0, "2"])
def test_shared_budget_rejects_bad_types_and_nonpositive_values(limit):
    with pytest.raises(ValueError):
        reload_budget(limit)


def session_owners(limit=3):
    raw = b'\n'.join(json.dumps(row).encode() for row in [
        {"t": "header", "s": 0}, {"t": "resume", "s": 1},
        {"t": "resume", "s": 2}, {"t": "resume", "s": 3}])
    session = RecoverySession(raw, "build", limit=limit)
    owners = [SimpleNamespace(raw=raw, build_sha256="build", loads=[]) for _ in range(3)]
    return session, owners, object()


def test_shared_budget_counts_reward_and_combat_attempts_once():
    session, owners, client = session_owners(2)
    session.reserve(owners[0], 1, client)
    owners[0].loads.append({"status": "validated_ready"})
    session.reserve(owners[1], 2, client)
    owners[1].loads.append({"status": "validated_opening"})
    assert session.exhausted
    with pytest.raises(ValueError, match="budget exhausted"):
        session.reserve(owners[2], 3, client)


@pytest.mark.parametrize("fault", ["skip", "repeat", "client", "raw", "build", "failed"])
def test_reservation_rejects_skip_retries_and_changed_ownership(fault):
    session, owners, client = session_owners()
    if fault == "skip":
        with pytest.raises(ValueError, match="earliest"):
            session.reserve(owners[0], 2, client)
        assert session.attempts == []
        return
    session.reserve(owners[0], 1, client)
    owners[0].loads.append({"status": "validated_ready" if fault != "failed" else "attempted"})
    sequence = 1 if fault == "repeat" else 2
    if fault == "client":
        client = object()
    elif fault == "raw":
        owners[1].raw += b"\n"
    elif fault == "build":
        owners[1].build_sha256 = "foreign"
    with pytest.raises(ValueError):
        session.reserve(owners[1], sequence, client)
    assert len(session.attempts) == 1


def test_external_admission_does_not_depend_on_reward_budget():
    value, chain, client, frames = armed()
    chain.reload_limit = 1
    successor = ExternalCombatCheckpointExecution(chain, client)
    assert successor.resume_sequence == 1956


def test_validated_external_opening_arms_next_external_without_reward_owner():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    after = synthetic_restored_opening(value, frames)
    client.restore_replay_checkpoint = lambda *args, **kwargs: after
    value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    client.current = after
    following = ExternalCombatCheckpointExecution(value, client)
    assert following.resume_sequence == 2578
    assert following.armed["epoch"] == 4
    assert following.armed["native_reload_count"] == 3
    assert following.handoff.resume_indices == (352, 1679, 1956)
    assert following.lifecycle.capture is None and following.lifecycle.loads == []


def test_handoff_rejects_invented_resume_prefix_without_validated_owner():
    value, chain, client, frames = armed()
    with pytest.raises(ValueError, match="predecessor"):
        RecoveryHandoff(chain.raw, chain.build_sha256, client,
            json.dumps(client.current, sort_keys=True, separators=(",", ":")),
            json.dumps(value.prior_capture), (352, 1679), 1682).require_current(client)


def test_teardown_archives_nontrailing_unconsumed_power_callback():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    by = {row["s"]: row for row in value.rows}
    earlier, later = deepcopy(by[1950]), deepcopy(by[1951])
    by[1950].clear()
    by[1950].update(later, s=1950)
    by[1951].clear()
    by[1951].update(earlier, s=1951)
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    assert value.teardown["records"][2]["source"]["t"] == "power_lost"
    assert all(row["native_event_consumed"] is False for row in value.teardown["records"])


def test_teardown_uses_last_actual_input_receipt_without_card_name_or_command_gate():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.lifecycle.last_input["tokens"] = ("use_potion", "owned-native-potion")
    value.lifecycle.last_input["command"] = {"cmd": "action", "action": "use_potion", "args": {"potion_index": 0}}
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    assert value.teardown["command"]["action"] == "use_potion"
    assert all(row["native_event_consumed"] is False for row in value.teardown["records"])


def test_external_boundary_does_not_need_abandoned_effect_identity():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    assert "creature_binding_receipts" not in value.teardown
    assert all(row["native_event_consumed"] is False for row in value.teardown["records"])


def test_reward_successor_uses_only_shared_session_budget(monkeypatch):
    import autospire.replay.recovery.reward_checkpoint_execution as reward_execution

    session, owners, client = session_owners(2)
    session.reserve(owners[0], 1, client)
    owners[0].loads.append({'status': 'validated_ready'})
    # The old per-reward limit is already reached; the session still has one load.
    session.chain = SimpleNamespace(steps=[owners[0]], reload_limit=1)
    plan = SimpleNamespace(resume_index=2)
    session.plans = [plan]
    handoff = SimpleNamespace(raw=session.raw, build_sha256='build', resume_indices=(1,))
    calls = []

    def successor(actual_plan, raw, **kwargs):
        calls.append(actual_plan)
        assert kwargs['_handoff'] is handoff and raw == session.raw
        return owners[1]

    monkeypatch.setattr(reward_execution, 'RewardCheckpointExecution', successor)
    assert session.next_owner(client, handoff) is owners[1]
    assert session.chain.steps == owners[:2] and calls == [plan]
    session.reserve(owners[1], 2, client)
    owners[1].loads.append({'status': 'validated_ready'})
    assert session.next_owner(client, handoff) is None
    assert session.reason == 'shared reload budget exhausted' and calls == [plan]
