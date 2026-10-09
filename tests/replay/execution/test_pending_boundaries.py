"""Recovery can discard combat evidence without releasing unfinished inputs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay.execution import boundaries
from autospire.replay.execution.boundaries import (
    RecoveryBoundary,
    recovery_windows_idle,
    require_completed_inputs,
)
from autospire.replay.execution.segment import SegmentExecution


def execution():
    return SegmentExecution(
        [{"t": "header", "s": 0, "ascension": 0, "character": "IRONCLAD"}],
        None,
    )


@pytest.mark.parametrize("gate", [
    boundaries.require_segment_end, boundaries.require_noncombat_commit,
])
def test_pending_effects_cannot_be_accepted_at_eof_or_noncombat_commit(gate):
    from autospire.replay.evidence.creatures import CreatureTimeline
    from tests.replay.evidence.test_creatures import source_power

    run = execution()
    run.creature_ledger = CreatureTimeline("combat", "player", 1, 8)
    run.creature_ledger.record(source_power())
    with pytest.raises(ValueError, match="absent from native history"):
        gate(run)
    assert run.sample_transaction.committed == []
    for boundary in RecoveryBoundary:
        assert not recovery_windows_idle(run, boundary)


def test_external_discard_releases_attempt_evidence_but_requires_input_completion():
    run = execution()
    run.pending_departures.append({"c": 1})
    run.pending_creature_combat = {"player_ref": "old-player"}
    run.resources.unresolved_turn_energy = True
    assert recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)
    assert not recovery_windows_idle(run, RecoveryBoundary.REWARD)
    run.potions.explicit_starts.append({"id": "ENERGY_POTION"})
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)
    run.potions.explicit_starts.clear()
    entry = run.input_order.prepare(0, operation="end_turn")
    run.input_order.mark_submitted(entry, at_index=0)
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)


def test_discard_requires_consumption_of_queued_source_finalization():
    run = execution()
    run.effect_potion.source_to_finalize = ({"t": "power", "s": 4}, 4)
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)


@pytest.mark.parametrize("boundary", list(RecoveryBoundary))
def test_recovery_rejects_consumed_input_until_its_effects_are_proved(boundary):
    run = execution()
    entry = run.input_order.prepare(0, operation="potion")
    run.input_order.mark_submitted(entry, at_index=0)
    run.input_order.consume_source(entry, at_index=0)
    assert not recovery_windows_idle(run, boundary)
    run.input_order.finish_effects(entry, at_index=0)
    assert recovery_windows_idle(run, boundary)


def test_input_drain_finishes_hp_proof_before_rejecting_unfinished_energy_potion():
    run = execution()
    history = [{"cursor": 0, "before": 30, "after": 35}]
    run.state = {
        "replay_evidence": {
            "player_hp_history_version": 1,
            "player_hp_changes": history,
            "energy_player_ref": "player",
            "creature_combat_ref": "combat",
        }
    }
    run.passive_hp.pending = {
        "history": history,
        "cursor": 1,
        "callback": None,
        "player_ref": "player",
        "combat_ref": "combat",
    }
    run.potions.energy = {"sequence": 3}
    with pytest.raises(ValueError, match="energy potion input before recorded completion"):
        require_completed_inputs(run)
    assert run.passive_hp.pending is None
    assert run.potions.energy == {"sequence": 3}


@pytest.mark.parametrize("uncommitted", ["energy", "combat"])
def test_reward_restore_rejects_uncommitted_combat_before_sealing(monkeypatch, uncommitted):
    run = execution()
    run.seq = 4
    run.state = {}
    sealed = []
    run.reward_checkpoint_execution = SimpleNamespace(
        epoch=None,
        source_index=lambda sequence: 0,
        plan=SimpleNamespace(exit_index=0),
        seal_branch=lambda *args, **kwargs: sealed.append(True),
    )
    monkeypatch.setattr(boundaries, "_require_input_checkpoint", lambda *args: None)
    run.resources.unresolved_turn_energy = uncommitted == "energy"
    run.combat_finished = uncommitted == "combat"
    with pytest.raises(ValueError, match="original combat not fully committed"):
        run.restore_reward()
    assert sealed == []


@pytest.mark.parametrize("gate", [boundaries.require_deck_transition, boundaries.require_reward_restore])
@pytest.mark.parametrize("checkpoint", [None, "pending_turn_checkpoint", "pending_resume_checkpoint"])
def test_input_checkpoint_proves_resources_once_after_owner_drain(monkeypatch, gate, checkpoint):
    run = execution()
    fixture = Path(__file__).parents[2] / "fixtures/protocol/card-rewards.json"
    run.state = json.loads(fixture.read_text())["steps"][0]["before"]
    run.state["replay_evidence"] = {}
    if checkpoint:
        setattr(run.inputs, checkpoint, True)
    run.resources.expected_potions.update(
        potion["kind"].split(".", 1)[1] for potion in run.state["autospire"]["potions"]
    )
    calls = []
    for name in ("passive_turn", "effect_potion", "passive_hp", "preplay"):
        monkeypatch.setattr(getattr(run, name), "require_idle",
                            lambda owner, name=name: calls.append(name))
    monkeypatch.setattr(run, "creature_boundary", lambda: calls.append("creature"))
    monkeypatch.setattr(run.potions, "require_input_ready", lambda owner: calls.append("potions"))
    monkeypatch.setattr(run.resources, "gold_boundary", lambda owner: calls.append("gold"))
    monkeypatch.setattr(run, "check_flush_hand", lambda: calls.append("flush"))
    monkeypatch.setattr(run.resources, "checkpoint", lambda *args, **kwargs: calls.append("resources"))
    monkeypatch.setattr(run.adapter, "encode", lambda state: calls.append("encode"))

    gate(run)

    assert calls[:6] == ["passive_turn", "effect_potion", "passive_hp", "creature", "potions", "preplay"]
    assert calls.count("gold") == calls.count("flush") == calls.count("resources") == 1
    assert calls.count("encode") == 1
    assert not run.inputs.pending_turn_checkpoint
    assert not run.inputs.pending_resume_checkpoint


def test_checkpoint_rejects_book_purchase_before_releasing_checked_hp():
    run = execution()
    proof = {"history": []}
    run.passive_hp.pending = proof
    run.resources.pending_book_shop_heal = SimpleNamespace(started=False)
    with pytest.raises(ValueError, match="unfinished Book shop healing purchase"):
        run.inputs.checkpoint(run)
    assert run.passive_hp.pending is proof


def test_native_completion_probe_does_not_release_checked_hp():
    run = execution()
    history = [{"cursor": 0, "before": 30, "after": 35}]
    run.state = {"replay_evidence": {
        "player_hp_history_version": 1, "player_hp_changes": history,
        "energy_player_ref": "player", "creature_combat_ref": "combat",
    }}
    proof = {"history": history, "cursor": 1, "callback": None,
             "player_ref": "player", "combat_ref": "combat"}
    run.passive_hp.pending = proof
    assert boundaries.native_effects_drained(run)
    assert run.passive_hp.pending is proof


def test_input_boundary_accepts_child_prompt_without_completing_parent(monkeypatch):
    run = execution()
    fixture = Path(__file__).parents[2] / "fixtures/protocol/card-selection.json"
    run.state = json.loads(fixture.read_text())["before"]
    run.state["replay_evidence"] = {"generated_cards": []}
    parent = run.input_order.prepare(0, operation="play_card")
    run.input_order.mark_submitted(parent, at_index=0)
    encoded = []
    monkeypatch.setattr(run.adapter, "encode", lambda state: encoded.append(state))

    space = run.inputs.require_input_boundary(run, ("select_cards",))

    assert space.selection is not None
    assert run.input_order.pending() == (parent,)
    assert encoded == [run.state]
