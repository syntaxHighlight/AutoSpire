"""Recovery can discard combat evidence without releasing unfinished inputs."""

from types import SimpleNamespace

import pytest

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


def test_external_discard_releases_attempt_evidence_but_requires_input_completion():
    run = execution()
    run.pending_departures.append({"c": 1})
    run.pending_creature_combat = {"player_ref": "old-player"}
    run.resources.unresolved_turn_energy = True
    assert recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)
    assert not recovery_windows_idle(run, RecoveryBoundary.IN_PROCESS)
    assert not recovery_windows_idle(run, RecoveryBoundary.REWARD)
    run.potions.explicit_starts.append({"id": "ENERGY_POTION"})
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)
    run.potions.explicit_starts.clear()
    run.inputs.submitted_turn_end = 4
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)


def test_discard_requires_consumption_of_queued_source_finalization():
    run = execution()
    run.effect_potion.source_to_finalize = ({"t": "power", "s": 4}, 4)
    assert not recovery_windows_idle(run, RecoveryBoundary.EXTERNAL_DISCARD)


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
    monkeypatch.setattr(run.inputs, "require_input_boundary", lambda *args, **kwargs: None)
    monkeypatch.setattr(run.inputs, "checkpoint", lambda *args, **kwargs: None)
    run.resources.unresolved_turn_energy = uncommitted == "energy"
    run.combat_finished = uncommitted == "combat"
    with pytest.raises(ValueError, match="original combat not fully committed"):
        run.restore_reward()
    assert sealed == []
