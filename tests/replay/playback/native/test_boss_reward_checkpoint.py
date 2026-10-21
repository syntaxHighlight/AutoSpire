"""Boss rewards use the existing native finished-save and reload lifecycle."""

import json
import os
from pathlib import Path

import pytest

from replay.playback.execution import Executor


@pytest.mark.integration
@pytest.mark.parametrize("enabled", [True, False])
def test_boss_reward_checkpoint_restores_rewards_and_advances_act(enabled: bool) -> None:
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires a built checkpoint engine")
    fixture = Path(__file__).parents[3] / "fixtures/replay/boss-reward-prefix.json"
    program = json.loads(fixture.read_text())
    program["start"]["replay_reward_checkpoints"] = enabled
    executor = Executor(Path(configured).resolve(), program["start"], retain_observations=False)
    try:
        for instruction in program["instructions"]:
            executor.execute(instruction)
        before = executor.frame
        assert before["decision"] == "reward_screen"
        assert before["context"]["act"] == 1
        assert before["context"]["room_type"] == "Boss"
        descriptor = before["replay_evidence"]["reconstruction_checkpoint"]
        if not enabled:
            assert descriptor["stage"] == "pre_room"
            assert descriptor["saved_projection"]["pre_finished_room"] is None
            return

        assert descriptor["stage"] == "pre_finished_combat"
        native_save = before["replay_evidence"]["checkpoint"]
        assert native_save["original_save_completed"] is True
        assert native_save["original_ending_completed"] is True
        assert native_save["capture_kind"] == "EndCombatInternal.MarkPreFinished.SaveRun"
        saved_room = descriptor["saved_projection"]["pre_finished_room"]
        assert saved_room["room_type"] == "boss" and saved_room["is_pre_finished"] is True
        assert saved_room["parent_event_id"] is None
        executor.execute({"op": "capture", "name": "boss-reward", "mode": "reward"})
        executor.execute({"op": "restore", "name": "boss-reward"})
        after = executor.frame
        assert after["decision"] == "reward_screen"
        assert after["context"] == before["context"]
        assert after["player"] == before["player"]
        for current, original in zip(after["autospire"]["rewards"],
                                     before["autospire"]["rewards"], strict=True):
            assert {k: v for k, v in current.items() if k != "ref"} == {
                k: v for k, v in original.items() if k != "ref"}
        ready = after["replay_evidence"]["reward_checkpoint_ready"]
        assert ready["ready"] is True and ready["original_offer_completed"] is False
        assert after["replay_evidence"]["restored_reconstruction_checkpoint"]["stage"] == (
            "pre_finished_combat")

        executor.execute({"op": "action", "action": "leave_rewards", "args": {}})
        assert executor.frame["decision"] == "map_select"
        assert executor.frame["context"]["act"] == 2
        assert executor.frame["replay_evidence"]["reconstruction_checkpoint"] is None
        assert executor.frame["replay_evidence"]["checkpoint"] is None
    finally:
        executor.close()
