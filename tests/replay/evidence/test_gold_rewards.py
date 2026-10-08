"""Gold reward equivalence requires native effect identity, not just equal amounts."""

import copy
import os
from pathlib import Path

import pytest

import autospire.replay.evidence.source_rewards as source_rewards
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter


def fixture():
    rewards = [{"ref": str(i), "index": i, "kind": "gold", "enabled": True,
                "amount": 15, "model_id": "none", "reward_type": "gold", "card": None}
               for i in range(2)]
    offers = [{"ref": r["ref"], "amount": 15, "exact_gold_reward": True,
               "player_ref": "player", "local_player": True, "was_stolen_back": False,
               "selected": False, "linked_set_ref": None, "native_reward_scope": False}
              for r in rewards]
    return {"decision": "reward_screen", "replay_evidence": {
        "gold_reward_offers_version": 1, "gold_reward_offers": offers}}, rewards


def test_exact_ordinary_rewards_are_equivalent():
    state, rewards = fixture()
    assert source_rewards.equivalent_gold_rewards(state, rewards)
    source_rewards.check_gold_reward_removal(rewards, [{**rewards[1], "index": 0}], rewards[0])


@pytest.mark.parametrize("field,value", [
    ("was_stolen_back", True), ("was_stolen_back", None), ("exact_gold_reward", False),
    ("player_ref", "other"), ("local_player", False), ("selected", True),
    ("linked_set_ref", "linked"), ("native_reward_scope", True), ("amount", 16),
    ("amount", 15.0), ("ref", "wrong"),
])
def test_hidden_effect_difference_is_not_equivalent(field, value):
    state, rewards = fixture()
    state["replay_evidence"]["gold_reward_offers"][1][field] = value
    assert not source_rewards.equivalent_gold_rewards(state, rewards)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "disabled", "same_ref", "same_index", "separated", "extra_field"])
def test_incomplete_or_ambiguous_offers_are_not_equivalent(fault):
    state, rewards = fixture()
    offers = state["replay_evidence"]["gold_reward_offers"]
    if fault == "missing":
        offers.pop()
    elif fault == "duplicate":
        offers.append(copy.deepcopy(offers[0]))
    elif fault == "disabled":
        rewards[1]["enabled"] = False
    elif fault == "same_ref":
        rewards[1]["ref"] = rewards[0]["ref"]
    elif fault == "same_index":
        rewards[1]["index"] = rewards[0]["index"]
    elif fault == "separated":
        rewards[1]["index"] = 2
    else:
        rewards[1]["unverified_behavior"] = True
    assert not source_rewards.equivalent_gold_rewards(state, rewards)


@pytest.mark.parametrize("fault", ["unchanged", "removed_both", "amount_changed", "wrong_instance"])
def test_selection_must_remove_only_chosen_instance(fault):
    _, rewards = fixture()
    after = [{**rewards[1], "index": 0}]
    if fault == "unchanged":
        after = rewards
    elif fault == "removed_both":
        after = []
    elif fault == "amount_changed":
        after[0]["amount"] += 1
    else:
        after[0]["ref"] = rewards[0]["ref"]
    with pytest.raises(ValueError, match="changed remaining offers"):
        source_rewards.check_gold_reward_removal(rewards, after, rewards[0])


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
