"""Only a proved event PotionReward may preserve lineage while making space."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def potion_run(monkeypatch, *, fault=None, version=6):
    initial = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    event_id = "DROWNING_BEACON"
    option = event_id + ".pages.INITIAL.options.BOTTLE"
    initial["autospire"]["choices"][0].update(kind=option, context="EVENT." + event_id + ":INITIAL", enabled=True)
    initial["autospire"]["potions"] = [
        {"ref": "drop", "index": 0, "kind": "POTION.SKILL_POTION", "target_type": "AnyPlayer", "usage": "CombatOnly"},
        {"ref": "keep", "index": 1, "kind": "POTION.SWIFT_POTION", "target_type": "AnyPlayer", "usage": "CombatOnly"},
    ]
    initial["player"]["potions"] = [{"index": p["index"], "name": p["kind"], "description": "", "vars": None,
                                      "target_type": "AnyPlayer"} for p in initial["autospire"]["potions"]]

    def legal(tokens, args=None):
        return {"tokens": tokens, "command": {"cmd": "action", "action": tokens[0], "args": args or {}}}

    screen = copy.deepcopy(initial)
    screen["decision"] = "reward_screen"
    reward = {"ref": "gift", "index": 0, "kind": "potion", "model_id": "POTION.GLOWWATER_POTION",
              "reward_type": "potion", "amount": None, "enabled": False, "card": None}
    screen["autospire"].update(choices=[], rewards=[reward], legal_actions=[
        legal(["discard_potion", "drop"], {"potion_index": 0}), legal(["leave_rewards"])])
    screen["replay_evidence"] = {"generated_cards": [], "selections": [], "drawn_cards": [], "played_cards": []}
    dropped = copy.deepcopy(screen)
    dropped["autospire"]["potions"] = [{**initial["autospire"]["potions"][1], "index": 0}]
    dropped["player"]["potions"] = [{**initial["player"]["potions"][1], "index": 0}]
    dropped["autospire"]["rewards"][0]["enabled"] = True
    dropped["autospire"]["legal_actions"] = [legal(["take_reward", "gift"], {"reward_index": 0}), legal(["leave_rewards"])]
    picked = copy.deepcopy(dropped)
    picked["decision"] = "map_select"
    picked["autospire"].update(rewards=[], legal_actions=[])
    picked["autospire"]["potions"].append({"ref": "new", "index": 1, "kind": reward["model_id"],
                                              "target_type": "AnyPlayer", "usage": "CombatOnly"})
    picked["player"]["potions"].append({"index": 1, "name": reward["model_id"], "description": "", "vars": None,
                                         "target_type": "AnyPlayer"})
    loc = {"act": 1, "floor": 3}
    events = [
        {"t": "header", "replay_version": version, "character": "IRONCLAD", "ascension": 0, "seed": "fixture",
         "potions": [{"id": "SKILL_POTION"}, {"id": "SWIFT_POTION"}]},
        {"t": "room", **loc, "kind": "event", "id": event_id},
        {"t": "gold", **loc, "gold": initial["player"]["gold"]},
        {"t": "decision", **loc, "decision_type": "event", "event_id": event_id, "decision_id": 1,
         "options": [{"option_id": option, "selectable": True}]},
        {"t": "outcome", **loc, "decision_type": "event", "decision_id": 1, "outcome": "chosen", "option_id": option},
        {"t": "potion_dropped", **loc, "id": "SKILL_POTION"},
        {"t": "potion_got", **loc, "id": "GLOWWATER_POTION"},
        {"t": "resolve", **loc, "decision_id": 1, "reward_kind": "PotionReward", "id": "GLOWWATER_POTION"},
        {"t": "decision", **loc, "decision_type": "event", "event_id": event_id, "decision_id": 2,
         "options": [], "n_presented": 0, "n_selectable": 0},
        {"t": "outcome", **loc, "decision_type": "event", "decision_id": 2, "outcome": "chosen", "option_id": "PROCEED"},
    ]
    if fault == "wrong_incoming":
        events[6]["id"] = "FAKE"
    elif fault == "wrong_completion":
        events[7]["id"] = "FAKE"
    elif fault == "wrong_decision":
        events[7]["decision_id"] = 99
    elif fault == "completion_floor":
        events[7]["floor"] += 1
    elif fault == "drop_floor":
        events[5]["floor"] += 1
    elif fault == "missing_got":
        events.pop(6)
    elif fault == "not_adjacent":
        events.insert(6, {"t": "gold", **loc, "gold": initial["player"]["gold"]})
    elif fault == "duplicate_reward":
        screen["autospire"]["rewards"].append({**reward, "ref": "another", "index": 1})
    elif fault == "reward_not_blocked":
        screen["autospire"]["rewards"][0]["enabled"] = True
    elif fault == "unrelated_reward":
        screen["autospire"]["rewards"][0]["model_id"] = "POTION.FAKE"
    elif fault == "duplicate_potion":
        initial["autospire"]["potions"][1]["kind"] = "POTION.SKILL_POTION"
        screen["autospire"]["potions"][1]["kind"] = "POTION.SKILL_POTION"
        events[0]["potions"][1]["id"] = "SKILL_POTION"
    elif fault == "wrong_native_discard":
        dropped["autospire"]["potions"] = [{**initial["autospire"]["potions"][0], "index": 0}]
    elif fault == "native_reward_disappears":
        dropped["autospire"]["rewards"] = []
    elif fault == "native_reward_changes":
        dropped["autospire"]["rewards"][0]["model_id"] = "POTION.FAKE"
    elif fault == "native_reward_still_blocked":
        dropped["autospire"]["rewards"][0]["enabled"] = False
    elif fault == "native_slot_not_available":
        dropped["autospire"]["legal_actions"] = [legal(["leave_rewards"])]
    elif fault == "discard_not_legal":
        screen["autospire"]["legal_actions"] = [legal(["leave_rewards"])]
    elif fault == "native_wrong_slot":
        dropped["autospire"]["potions"][0]["index"] = 1
    elif fault == "native_wrong_pickup":
        picked["autospire"]["potions"][-1]["kind"] = "POTION.FAKE"
    elif fault == "native_pickup_replaces_retained":
        picked["autospire"]["potions"][0]["ref"] = "replacement"
    elif fault == "native_hp":
        dropped["player"]["hp"] -= 1
    elif fault == "native_gold":
        dropped["player"]["gold"] += 1
    elif fault == "native_deck":
        dropped["autospire"]["cards"] = []
    elif fault == "native_relic":
        dropped["autospire"]["relics"] = []
    elif fault == "native_history":
        dropped["replay_evidence"]["generated_cards"] = [{"ref": "unlogged", "kind": "CARD.BASH"}]
    elif fault in {"room", "room_exit", "act", "replay_resume"}:
        events.insert(5, {"t": fault, **loc, "kind": "event", "id": event_id})
    elif fault == "deferred_skip":
        screen["autospire"]["rewards"].append({"ref": "skipped", "index": 1, "kind": "card", "model_id": "none",
                                                 "reward_type": "card", "amount": None, "enabled": True})
        screen["replay_evidence"]["reward_offers"] = [{"ref": "skipped", "cards": [{"kind": "CARD.BASH", "upgrade": 0}]}]
        events[5:5] = [
            {"t": "decision", **loc, "decision_type": "card_reward", "source": "reward", "decision_id": 3,
             "decline_available": True, "options": [{"option_index": 0, "option_kind": "card", "option_id": "BASH",
             "instance_id": 100, "up": 0, "selectable": True, "presented": True}]},
            {"t": "outcome", **loc, "decision_type": "card_reward", "decision_id": 3, "outcome": "skip"}]
    for seq, event in enumerate(events):
        event["s"] = seq
    original = copy.deepcopy(events)
    submitted = []

    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return initial
        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            if prefix[0] == "choose_option":
                return screen
            if prefix[0] == "discard_potion":
                return dropped
            if prefix[0] == "take_reward":
                return picked
            raise AssertionError(prefix)
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, submitted


def test_event_potion_discard_preserves_proved_reward_lineage(monkeypatch):
    result, samples, submitted = potion_run(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert result["checks"]["v6_event_reward_navigation_normalized"] == 1
    assert result["checks"]["v6_event_potion_space"] == 1
    assert [a[0] for a in submitted] == ["choose_option", "discard_potion", "take_reward"]
    assert result["normalized_navigation"][0]["potion_space_sequences"] == [5]
    assert not samples


@pytest.mark.parametrize("fault", [
    "wrong_incoming", "wrong_completion", "wrong_decision", "completion_floor", "drop_floor", "missing_got", "not_adjacent",
    "duplicate_reward", "reward_not_blocked", "unrelated_reward", "duplicate_potion", "wrong_native_discard",
    "native_reward_disappears", "native_reward_changes", "native_reward_still_blocked", "native_slot_not_available",
    "discard_not_legal", "native_wrong_slot", "native_wrong_pickup", "native_pickup_replaces_retained",
    "native_hp", "native_gold", "native_deck", "native_relic", "native_history",
    "room", "room_exit", "act", "replay_resume", "deferred_skip",
])
def test_event_potion_navigation_rejects_unproved_space_operation(monkeypatch, fault):
    result, samples, _ = potion_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert not result["normalized_navigation"]
    assert not samples


def test_v7_potion_discard_does_not_gain_legacy_event_navigation(monkeypatch):
    result, samples, _ = potion_run(monkeypatch, version=7)
    assert result["error"] == "event option mismatch", result
    assert not result["normalized_navigation"]
    assert not samples
