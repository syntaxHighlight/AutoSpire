"""Native gold reward evidence stays private and tracks consumed instances."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter


@pytest.mark.integration
def test_native_gold_reward_evidence_is_private_and_tracks_consumption():
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Silent", "seed": "gold-reward-proof",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "potions": ["FIRE_POTION"] * 3})
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "SHRINKER_BEETLE_WEAK"})
        for _ in range(3):
            space = ActionSpace.from_response(state)
            state = client.submit(next(p for p in space.commands if p[0] == "use_potion"),
                                  revision=space.revision)
            if state["decision"] == "reward_screen":
                break
        assert state["decision"] == "reward_screen"
        evidence = state["replay_evidence"]
        assert evidence["gold_reward_offers_version"] == 1
        reward = next(r for r in state["autospire"]["rewards"] if r["kind"] == "gold")
        proof = next(r for r in evidence["gold_reward_offers"] if r["ref"] == reward["ref"])
        assert proof == {"ref": reward["ref"], "amount": reward["amount"],
                         "exact_gold_reward": True, "local_player": True,
                         "player_ref": evidence["energy_player_ref"], "was_stolen_back": False,
                         "selected": False, "linked_set_ref": None, "native_reward_scope": False}
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(state) == adapter.encode({k: v for k, v in state.items() if k != "replay_evidence"})
        after = client.submit(("take_reward", reward["ref"]),
                              revision=ActionSpace.from_response(state).revision)
        assert all(r["ref"] != reward["ref"] for r in after["replay_evidence"]["gold_reward_offers"])
