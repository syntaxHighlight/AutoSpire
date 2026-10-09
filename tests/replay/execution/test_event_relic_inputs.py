"""Event reward inputs stay open through nested choices and source completion."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay.execution import segment

ROOT = Path(__file__).parents[3]


def replay_event(monkeypatch, *, selection=False, automatic_selection=False, fault=None):
    fixtures = ROOT / "tests/fixtures/protocol"
    rewarded = json.loads((fixtures / "reward-screen.json").read_text())["steps"][0]["before"]
    offered = next(reward for reward in rewarded["autospire"]["rewards"] if reward["kind"] == "relic")
    model = offered["model_id"].split(".", 1)[1]
    rewarded["autospire"]["rewards"] = [offered]
    rewarded["autospire"]["legal_actions"] = [action for action in rewarded["autospire"]["legal_actions"]
        if action["tokens"] in [["take_reward", offered["ref"]], ["leave_rewards"]]]
    rewarded["replay_evidence"] = {key: [] for key in
        ("generated_cards", "drawn_cards", "played_cards", "selections", "spawned_enemies")}
    before = deepcopy(rewarded)
    choice = deepcopy(json.loads((fixtures / "noncombat.json").read_text())["steps"][0]["before"]
                      ["autospire"]["choices"][0])
    choice.update(kind="TEST.SELECT", context="EVENT.TEST:0")
    before.update(decision="event_choice")
    before["autospire"].update(rewards=[], choices=[choice], legal_actions=[
        dict(tokens=["choose_option", choice["ref"]],
             command=dict(cmd="action", action="choose_option", args={"option_index": choice["index"]}))])
    automatic = dict(rewarded["autospire"]["relics"][0], ref="automatic-parent", kind="RELIC.AUTOMATIC", stats={})
    if fault != "missing_automatic":
        rewarded["autospire"]["relics"].append(automatic)
    after = deepcopy(rewarded)
    after["autospire"]["rewards"] = []
    after["autospire"]["legal_actions"] = [dict(tokens=["leave_rewards"],
        command=dict(cmd="action", action="leave_rewards", args={}))]
    if fault != "not_owned":
        after["autospire"]["relics"].append(dict(automatic, ref="claimed-child", kind=offered["model_id"], stats={}))
    if fault == "unrecorded_relic":
        after["autospire"]["relics"].append(dict(automatic, ref="unexpected", kind="RELIC.UNRECORDED", stats={}))
    if fault == "still_pending":
        after["autospire"]["rewards"] = [offered]
    selecting = deepcopy(after)
    card = next(card for card in after["autospire"]["cards"] if card["zone"] == "deck")
    if automatic_selection:
        completed = [[dict(ref=card["ref"], kind=card["kind"], upgrade=card["upgrade"])]]
        rewarded["replay_evidence"]["selections"] = deepcopy(completed)
        after["replay_evidence"]["selections"] = deepcopy(completed)
    if selection:
        after["replay_evidence"]["selections"] = [[dict(ref=card["ref"], kind=card["kind"], upgrade=card["upgrade"])]]
    selecting["decision"] = "card_select"
    prompt = deepcopy(json.loads((fixtures / "noncombat.json").read_text())["steps"][6]["after"]
                      ["autospire"]["prompt"])
    prompt.update(min_select=1, max_select=1, cancelable=False,
                  candidates=[dict(ref=card["ref"], index=0)])
    selecting["autospire"].update(legal_actions=[], prompt=prompt)
    mapped = deepcopy(after)
    mapped.update(decision="map_select")
    mapped["autospire"].update(legal_actions=[], choices=[], prompt=None)
    deck = [dict(c=i+1, id=card["kind"].split(".", 1)[1], up=card["upgrade"])
            for i, card in enumerate(before["autospire"]["cards"]) if card["zone"] == "deck"]
    location = dict(act=1, floor=1)
    rows = [dict(t="header", replay_version=6, character="IRONCLAD", ascension=0,
                 seed="event-relic", starting_deck=deck,
                 potions=[dict(id=potion["kind"].split(".", 1)[1]) for potion in before["autospire"]["potions"]]),
            dict(t="room", id="TEST", kind="event", **location),
            dict(t="decision", decision_id=1, decision_type="event", event_id="TEST",
                 n_presented=1, n_selectable=1,
                 options=[dict(option_id=choice["kind"], selectable=True)], **location),
            dict(t="outcome", decision_id=1, decision_type="event", outcome="chosen",
                 option_id=choice["kind"], **location),
            dict(t="relic", id="AUTOMATIC", decision_id=1, **location),
            dict(t="relic", id=model, decision_id=1, **location)]
    if automatic_selection:
        rows.insert(5, dict(t="pick", n_picked=1, selector="human", cards=[deck[0]], **location))
    if selection:
        rows.append(dict(t="pick", n_picked=1, selector="human", cards=[deck[0]], **location))
    rows.extend([dict(t="resolve", decision_id=1, reward_kind="RelicReward", **location),
                 dict(t="deck", cards=deck, **location),
                 dict(t="decision", decision_id=2, decision_type="event", event_id="TEST",
                      n_presented=0, n_selectable=0, options=[], **location),
                 dict(t="outcome", decision_id=2, decision_type="event", outcome="chosen",
                      option_id="PROCEED", **location)])
    if fault == "wrong_parent":
        rows[-4]["decision_id"] = 99
    for index, row in enumerate(rows):
        row["s"] = index
    original = deepcopy(rows)
    calls, closed = [], []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def request(self, command):
            return deepcopy(before)

        def submit(self, prefix, *, revision):
            calls.append(prefix)
            if prefix[0] == "choose_option":
                return deepcopy(rewarded)
            if prefix[0] == "take_reward":
                return deepcopy(selecting if selection else after)
            if prefix[0] == "select_cards":
                return deepcopy(after)
            return deepcopy(mapped)

    monkeypatch.setattr(segment, "EngineClient", Client)
    result, samples = segment._convert_segment(rows, ROOT, include_noncombat=True)
    assert rows == original and closed == [True]
    return result, samples, calls


@pytest.mark.parametrize("selection", [False, True])
def test_event_reward_consumes_pending_native_child_once(monkeypatch, selection):
    result, samples, calls = replay_event(monkeypatch, selection=selection)
    assert result["error"] == "missing terminal", result
    assert [call[0] for call in calls] == ["choose_option", "take_reward"] + (
        ["select_cards"] if selection else []) + ["leave_rewards"]
    assert result["checks"]["reward_completion"] == 1
    audit = result["input_order"]
    root = next(entry for entry in audit if entry["operation"] == "choose_option")
    reward = next(entry for entry in audit if entry["operation"] == "take_reward")
    assert reward["parent"] == (root["source_index"], root["operation"])
    assert all(entry["effects_complete"] for entry in audit)
    if selection:
        child = next(entry for entry in audit if entry["operation"] == "select_cards")
        assert child["parent"] == (reward["source_index"], "take_reward")
    assert samples == []


@pytest.mark.parametrize("fault", ["missing_automatic", "not_owned", "unrecorded_relic", "still_pending", "wrong_parent"])
def test_event_reward_rejects_unproved_parent_or_native_effects(monkeypatch, fault):
    result, samples, calls = replay_event(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert samples == []
    assert sum(call[0] == "take_reward" for call in calls) <= 1


def test_automatic_prefix_selection_consumes_history_before_reward_submission(monkeypatch):
    result, samples, calls = replay_event(monkeypatch, automatic_selection=True)
    assert result["error"] == "missing terminal", result
    assert [call[0] for call in calls] == ["choose_option", "take_reward", "leave_rewards"]
    action = next(action for action in result["actions"] if action["action"] == "take_reward")
    assert action["submission_index"] == 6
    assert result["checks"]["native_selection"] == 1
    assert samples == []
