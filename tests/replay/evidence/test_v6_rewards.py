"""Missing v6 reward ids require same-room source acquisition and native effects."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def reward_run(monkeypatch, *, version=6, fault=None, nested=False, trailing=False, explicit=False):
    before = json.loads((ROOT / "tests/fixtures/protocol/reward-screen.json").read_text())["steps"][0]["before"]
    parent = next(r for r in before["autospire"]["rewards"] if r["kind"] == "relic")
    model_id = parent["model_id"].split(".", 1)[1]
    deck = [c for c in before["autospire"]["cards"] if c["zone"] == "deck"]
    source_deck = [{"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                   for i, c in enumerate(deck)]
    before["replay_evidence"] = {name: [] for name in ("selections", "generated_cards", "drawn_cards", "played_cards", "spawned_enemies")}
    after = copy.deepcopy(before)
    after["autospire"]["rewards"] = [r for r in after["autospire"]["rewards"] if r["ref"] != parent["ref"]]
    added = {**after["autospire"]["relics"][0], "ref": "parent-relic", "kind": parent["model_id"], "stats": {}}
    after["autospire"]["relics"].append(added)
    location = {"act": 1, "floor": 4}
    acquisition = {"t": "relic", **location, "id": model_id, "decision_id": 1}
    completion = {"t": "resolve", **location, "reward_kind": "RelicReward", "decision_id": 1}
    events = [{"t": "header", "replay_version": version, "character": "IRONCLAD", "ascension": 0,
               "seed": "reward", "starting_deck": source_deck,
               "potions": [{"id": p["kind"].split(".", 1)[1]} for p in before["autospire"]["potions"]]},
              {"t": "room", **location, "kind": "combat", "id": "TEST"}, acquisition]
    if nested:
        child = {"t": "relic", **location, "id": "WAR_PAINT", "decision_id": 1}
        upgraded = source_deck[-1]
        events += [child, {"t": "upgrade", **location, "c": upgraded["c"], "id": upgraded["id"]}]
        after["autospire"]["relics"].append({**added, "ref": "child-relic", "kind": "RELIC.WAR_PAINT"})
        next(c for c in after["autospire"]["cards"] if c["ref"] == deck[-1]["ref"])["upgrade"] += 1
    events.append(completion)
    if trailing:
        extra = {**copy.deepcopy(deck[0]), "ref": "new-permanent-card", "kind": "CARD.CLUMSY", "upgrade": 0}
        after["autospire"]["cards"].append(extra)
        events += [{"t": "acquire", **location, "source": "event", "c": 101, "id": "CLUMSY"},
                   {"t": "deck", **location, "cards": [*source_deck, {"c": 101, "id": "CLUMSY", "up": 0}]}]
    if explicit:
        completion["id"] = model_id
    if fault == "wrong_relic":
        acquisition["id"] = "OTHER"
    elif fault == "missing_acquisition":
        events.remove(acquisition)
    elif fault == "duplicate_source":
        events.insert(-1, copy.deepcopy(acquisition))
    elif fault == "duplicate_native":
        before["autospire"]["rewards"].append({**parent, "ref": "duplicate-reward"})
    elif fault == "wrong_decision":
        completion["decision_id"] = 99
    elif fault == "wrong_floor":
        completion["floor"] += 1
    elif fault in {"room", "room_exit", "act", "header", "replay_resume", "replay_pause", "end"}:
        marker = {"t": fault, **location}
        if fault == "room":
            marker.update(kind="combat", id="OTHER")
        elif fault == "replay_resume":
            marker["header"] = events[0]
        events.insert(-1, marker)
    elif fault == "unrelated_outcome":
        events.insert(-1, {"t": "outcome", **location, "decision_type": "event", "outcome": "chosen"})
    elif fault == "not_owned":
        after["autospire"]["relics"].remove(added)
    elif fault == "still_pending":
        after["autospire"]["rewards"].append(copy.deepcopy(parent))
    elif fault == "wrong_nested_relic":
        child["id"] = "OTHER"
    elif fault == "wrong_upgrade":
        next(c for c in after["autospire"]["cards"] if c["ref"] == deck[-1]["ref"])["upgrade"] -= 1
    elif fault == "extra_upgrade":
        events.insert(-1, copy.deepcopy(events[-2]))
    elif fault == "deck_snapshot":
        events.insert(-1, {"t": "deck", **location, "cards": []})
    elif fault == "unrecorded_card":
        after["autospire"]["cards"].append({**deck[0], "ref": "unknown-new-card"})
    elif fault == "wrong_acquire":
        events[-2]["id"] = "INJURY"
    elif fault == "reused_tail_cid":
        events[-2]["c"] = source_deck[0]["c"]
        events.pop(-1)  # No later complete snapshot can supply the missing proof.
    elif fault == "masked_remove":
        events[-1:-1] = [{"t": "remove", **location, "c": source_deck[0]["c"], "id": source_deck[0]["id"]},
                        {"t": "acquire", **location, "c": 101, "id": source_deck[0]["id"]}]
    elif fault in {"reused_acquire", "duplicate_acquire"}:
        acquired = {"t": "acquire", **location, "c": source_deck[0]["c"] if fault == "reused_acquire" else 101,
                    "id": source_deck[0]["id"]}
        for index in range(1 if fault == "reused_acquire" else 2):
            events.insert(-1, copy.deepcopy(acquired))
            after["autospire"]["cards"].append({**deck[0], "ref": "new-card-" + str(index)})
    elif fault in after["replay_evidence"]:
        after["replay_evidence"][fault] = [{}]
    events.append({"t": "decision", **location, "decision_id": 2})
    for seq, event in enumerate(events):
        event["s"] = seq
    original = copy.deepcopy(events)
    commands = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, commands


@pytest.mark.parametrize("nested,trailing", [(False, False), (True, False), (False, True)])
def test_v6_legacy_reward_executes_before_source_effects_and_checks_completion(monkeypatch, nested, trailing):
    result, samples, commands = reward_run(monkeypatch, nested=nested, trailing=trailing)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["checks"]["v6_relic_reward_effect_checkpoint"] == 1
    assert len(result["normalized_relic_rewards"]) == 1
    assert samples == []
    if trailing:
        assert result["normalized_relic_rewards"][0]["checked_at_sequence"] > result["normalized_relic_rewards"][0]["completion_sequence"]


@pytest.mark.parametrize("fault", ["wrong_relic", "missing_acquisition", "duplicate_native", "wrong_decision", "wrong_floor",
                                   "room", "room_exit", "act", "header", "replay_resume", "replay_pause", "end", "unrelated_outcome"])
def test_legacy_reward_does_not_infer_from_unique_native_reward_alone(monkeypatch, fault):
    result, samples, commands = reward_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert commands == []
    assert samples == []


@pytest.mark.parametrize("fault", ["duplicate_source", "not_owned", "still_pending", "wrong_nested_relic", "wrong_upgrade", "extra_upgrade",
                                   "deck_snapshot", "unrecorded_card", "selections", "generated_cards", "drawn_cards", "played_cards", "spawned_enemies"])
def test_legacy_reward_preserves_nested_effect_and_native_history_checks(monkeypatch, fault):
    result, samples, _ = reward_run(monkeypatch, fault=fault, nested=True)
    assert result["error"] != "missing terminal", result
    assert result["normalized_relic_rewards"] == []
    assert samples == []


def test_trailing_acquisition_cannot_hide_wrong_explicit_card(monkeypatch):
    result, samples, _ = reward_run(monkeypatch, trailing=True, fault="wrong_acquire")
    assert result["error"] == "legacy relic acquired deck mismatch", result
    assert samples == []


def test_v7_missing_id_is_not_normalized(monkeypatch):
    result, _, commands = reward_run(monkeypatch, version=7)
    assert result["error"] == "'id'"
    assert commands == []


def test_v7_explicit_id_keeps_existing_reward_path(monkeypatch):
    result, _, commands = reward_run(monkeypatch, version=7, explicit=True)
    assert result["error"] == "missing terminal", result
    assert len(commands) == 1
    assert result["normalized_relic_rewards"] == []


@pytest.mark.parametrize("fault,error", [("masked_remove", "legacy relic removed deck instance still present"),
                                         ("reused_acquire", "permanent acquisition reused known source identity"),
                                         ("duplicate_acquire", "legacy relic acquired source identity reused")])
def test_reward_acquisition_cannot_mask_unremoved_or_reused_instance(monkeypatch, fault, error):
    result, samples, _ = reward_run(monkeypatch, fault=fault)
    assert result["error"] == error, result
    assert result["normalized_relic_rewards"] == []
    assert samples == []


def test_reward_trailing_new_card_cannot_reuse_existing_cid_without_snapshot(monkeypatch):
    result, samples, _ = reward_run(monkeypatch, trailing=True, fault="reused_tail_cid")
    assert result["error"] == "permanent acquisition reused known source identity", result
    assert result["normalized_relic_rewards"] == []
    assert samples == []
