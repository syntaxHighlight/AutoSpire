"""Minimal public replay prefixes exercise real pending-prompt transitions."""

import os
from pathlib import Path

import pytest

import autospire.replay.profiles as execution_profiles


@pytest.mark.integration
def test_draw_and_generation_evidence_survives_victory():
    from autospire.game.actions import ActionSpace
    from autospire.game.engine import EngineClient

    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Silent",
                "seed": "history-victory",
                "replay_evidence": True,
            }
        )
        client.request(
            {"cmd": "set_player", "deck": ["BLADE_DANCE"] * 5, "potions": ["FIRE_POTION"] * 3}
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
        )
        drawn = state["replay_evidence"]["drawn_cards"]
        generated = state["replay_evidence"]["generated_cards"]
        assert len(drawn) == 5
        assert len(generated) > 0
        for _ in range(3):
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
            )
            if state["decision"] == "reward_screen":
                break
        assert state["decision"] == "reward_screen"
        assert state["replay_evidence"]["drawn_cards"] == drawn
        assert state["replay_evidence"]["generated_cards"] == generated
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        assert len(state["replay_evidence"]["drawn_cards"]) == 5
        assert state["replay_evidence"]["generated_cards"] == []


def test_inferred_profile_requires_source_binding():
    assert execution_profiles.replay_profile({"sha256": "a"}) == {"unlock_profile": "all", "origin": "default"}
    row = {
        "sha256": "a",
        "replay_profile": {
            "unlock_profile": "ironclad3_locked",
            "origin": "inferred",
            "source_sha256": "b",
        },
    }
    with pytest.raises(ValueError, match="source hash"):
        execution_profiles.replay_profile(row)
    row["replay_profile"]["source_sha256"] = "a"
    assert execution_profiles.replay_profile(row)["unlock_profile"] == "ironclad3_locked"
    row["replay_profile"]["unlock_profile"] = "typo"
    with pytest.raises(ValueError, match="Unsupported"):
        execution_profiles.replay_profile(row)
