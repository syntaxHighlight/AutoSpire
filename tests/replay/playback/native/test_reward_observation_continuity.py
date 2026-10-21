"""Finished-combat reloads preserve the complete public decision and legal commands."""

import json
import os
from pathlib import Path

import pytest

from replay.playback.execution import Executor
from replay.playback.verification import canonical_state


@pytest.mark.integration
@pytest.mark.parametrize("room", ["Monster", "Boss"])
@pytest.mark.parametrize("disposition", ["leave", "skip", "take", "mixed"])
def test_reward_restore_preserves_model_observation_and_legal_actions(
    room: str, disposition: str,
) -> None:
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires a built native reward checkpoint engine")
    fixture = Path(__file__).parents[3] / "fixtures/replay/boss-reward-prefix.json"
    program = json.loads(fixture.read_text())
    executor = Executor(Path(configured).resolve(), program["start"], retain_observations=False)
    try:
        for instruction in program["instructions"]:
            executor.execute(instruction)
            if (executor.frame["decision"] == "reward_screen"
                    and executor.frame["context"]["room_type"] == room):
                break
        before = canonical_state(executor.frame)
        assert before["decision"] == "reward_screen"
        assert before["context"]["room_type"] == room
        executor.execute({"op": "capture", "name": "rewards", "mode": "reward"})

        # Record the uninterrupted native suffix, including nested choices and
        # the empty screen. Reuse those exact commands after restoring the save.
        steps: list[tuple[str, dict[str, int], dict[str, object]]] = []

        def action(name: str, args: dict[str, int]) -> None:
            executor.execute({"op": "action", "action": name, "args": args})
            steps.append((name, args, canonical_state(executor.frame)))

        if disposition != "leave":
            if disposition == "mixed":
                action("skip_reward", {"reward_index": 0})
            for _ in range(32):
                assert executor.frame["decision"] == "reward_screen"
                rewards = executor.frame["autospire"]["rewards"]
                if not rewards:
                    break
                name = "skip_reward" if disposition == "skip" else "take_reward"
                if not rewards[0]["enabled"]:
                    name = "skip_reward"
                action(name, {"reward_index": 0})
                if executor.frame["decision"] == "card_reward":
                    action("select_card_reward", {"card_index": 0})
            else:
                pytest.fail("native rewards did not reach the empty reward screen")
        action("leave_rewards", {})
        assert executor.frame["decision"] == "map_select"

        executor.execute({"op": "restore", "name": "rewards"})
        after = canonical_state(executor.frame)
        assert after["autospire"]["legal_actions"] == before["autospire"]["legal_actions"]
        assert after == before
        for name, args, expected in steps:
            executor.execute({"op": "action", "action": name, "args": args})
            assert canonical_state(executor.frame) == expected
    finally:
        executor.close()
