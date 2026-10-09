"""Empty legacy event offers are navigation only after a proved native choice."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def event_run(monkeypatch, *, fault=None, version=6, repeat=False, multipage=False, tail=()):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    option = "SUNKEN_STATUE.pages.INITIAL.options.DIVE_INTO_WATER"
    choice = before["autospire"]["choices"][0]
    choice.update(kind=option, context="EVENT.SUNKEN_STATUE:INITIAL", enabled=True)
    after = copy.deepcopy(before)
    after["decision"] = "map_select"
    after["autospire"]["choices"] = []
    after["player"]["gold"] += 20
    after["replay_evidence"] = {
        name: []
        for name in (
            "selections",
            "generated_cards",
            "drawn_cards",
            "played_cards",
            "spawned_enemies",
        )
    }
    room = {"t": "room", "act": 1, "floor": 3, "kind": "event", "id": "SUNKEN_STATUE"}
    offer = {
        "t": "decision",
        "act": 1,
        "floor": 3,
        "decision_id": 1,
        "decision_type": "event",
        "event_id": "SUNKEN_STATUE",
        "options": [{"option_id": option, "selectable": True}],
    }
    proceed_offer = {**offer, "decision_id": 2, "options": [], "n_presented": 0, "n_selectable": 0}
    proceed = {
        "t": "outcome",
        "act": 1,
        "floor": 3,
        "decision_id": 2,
        "decision_type": "event",
        "outcome": "chosen",
        "option_id": "PROCEED",
    }
    events = [
        {
            "t": "header",
            "replay_version": version,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "fixture",
        },
        room,
        {"t": "gold", "act": 1, "floor": 3, "gold": before["player"]["gold"]},
        offer,
        {**proceed, "decision_id": 1, "option_id": option},
        {"t": "gold", "act": 1, "floor": 3, "gold": after["player"]["gold"]},
        proceed_offer,
        proceed,
        *([copy.deepcopy(proceed)] if repeat else []),
    ]
    if fault == "wrong_context":
        choice["context"] = "EVENT.OTHER:INITIAL"
    elif fault == "disabled":
        choice["enabled"] = False
    elif fault == "missing_offer":
        offer["options"] = []
    elif fault == "wrong_event":
        proceed_offer["event_id"] = "OTHER"
    elif fault == "wrong_id":
        proceed["decision_id"] = 9
    elif fault == "nonempty_offer":
        proceed_offer["options"] = [{"option_id": "PROCEED", "selectable": True}]
    elif fault == "missing_location":
        proceed.pop("floor")
    elif fault == "wrong_location":
        proceed_offer["floor"] += 1
    elif fault in {"room", "room_exit", "act", "combat_start", "replay_resume"}:
        marker = {"t": fault, "act": 1, "floor": 3}
        if fault == "room":
            marker.update(kind="event", id="SUNKEN_STATUE")
        elif fault == "replay_resume":
            marker["header"] = events[0]
        events.insert(-2, marker)
    elif fault == "nonadjacent":
        events.insert(-1, {"t": "gold", "act": 1, "floor": 3, "gold": after["player"]["gold"]})
    elif fault in {"event_choice", "card_select", "combat_play", "reward_screen"}:
        after["decision"] = fault
    elif fault == "genuine_proceed":
        after["decision"] = "event_choice"
        after["autospire"]["choices"] = copy.deepcopy(before["autospire"]["choices"])
        after["autospire"]["choices"][0]["kind"] = "PROCEED"
    elif fault == "gold":
        events[5]["gold"] += 1
    elif fault == "hp":
        events.insert(
            -2, {"t": "hp", "act": 1, "floor": 3, "dst": "player", "hp": after["player"]["hp"] - 1}
        )
    elif fault == "potion":
        after["autospire"]["potions"] = [{"kind": "POTION.FIRE_POTION"}]
    elif fault == "deck":
        events.insert(-2, {"t": "deck", "act": 1, "floor": 3, "cards": []})
    elif fault == "relic":
        events.insert(-2, {"t": "relic", "act": 1, "floor": 3, "id": "FAKE_RELIC"})
    elif fault == "owned_relic":
        events.insert(
            -2,
            {
                "t": "relic",
                "act": 1,
                "floor": 3,
                "id": before["autospire"]["relics"][0]["kind"].split(".", 1)[1],
            },
        )
    elif fault in {"enchant_no_deck", "enchant_hidden_by_deck", "enchant_bad_deck"}:
        card = next(c for c in after["autospire"]["cards"] if c["zone"] == "deck")
        events.insert(
            -2,
            {
                "t": "enchant",
                "act": 1,
                "floor": 3,
                "c": 1,
                "id": card["kind"].split(".", 1)[1],
                "enchantment": "NIMBLE",
                "amount_total": 999,
            },
        )
        if fault != "enchant_no_deck":
            snapshot = [
                {"c": i, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                for i, c in enumerate(after["autospire"]["cards"])
                if c["zone"] == "deck"
            ]
            if fault == "enchant_bad_deck":
                snapshot[0].update(enchantment="NIMBLE", amount=999)
            events.insert(-2, {"t": "deck", "act": 1, "floor": 3, "cards": snapshot})
    elif fault in after["replay_evidence"]:
        after["replay_evidence"][fault] = [{}]
    middle = None
    if multipage:
        middle = copy.deepcopy(after)
        middle["decision"] = "event_choice"
        middle["autospire"]["choices"] = copy.deepcopy(before["autospire"]["choices"])
        middle["autospire"]["choices"][0]["kind"] = "PROCEED"
        proceed_offer["decision_id"] = proceed["decision_id"] = 3
        events.insert(
            -2,
            {
                "t": "decision",
                "act": 1,
                "floor": 3,
                "decision_id": 2,
                "decision_type": "event",
                "event_id": "SUNKEN_STATUE",
                "options": [{"option_id": "PROCEED", "selectable": True}],
            },
        )
        events.insert(
            -2,
            {
                "t": "outcome",
                "act": 1,
                "floor": 3,
                "decision_id": 2,
                "decision_type": "event",
                "outcome": "chosen",
                "option_id": "PROCEED",
            },
        )
    events.extend(copy.deepcopy(tail))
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
            return before

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            return middle if multipage and len(submitted) == 1 else after

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, submitted


@pytest.mark.parametrize("repeat", [False, True])
def test_completed_v6_event_navigation_has_no_fake_action(monkeypatch, repeat):
    result, samples, submitted = event_run(monkeypatch, repeat=repeat)
    assert result["error"] == "missing terminal", result
    assert [n["sequence"] for n in result["normalized_navigation"]] == ([7, 8] if repeat else [7])
    assert all(
        n["choice_sequence"] == n["completed_action_sequence"] == 4
        for n in result["normalized_navigation"]
    )
    assert all(
        n["native_context"] == "EVENT.SUNKEN_STATUE:INITIAL"
        for n in result["normalized_navigation"]
    )
    assert len(submitted) == len(result["actions"]) == result["discarded_noncombat"] == 1
    assert samples == []


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_context",
        "disabled",
        "missing_offer",
        "wrong_event",
        "wrong_id",
        "nonempty_offer",
        "missing_location",
        "wrong_location",
        "room",
        "room_exit",
        "act",
        "combat_start",
        "replay_resume",
        "nonadjacent",
        "event_choice",
        "card_select",
        "combat_play",
        "reward_screen",
    ],
)
def test_v6_navigation_refuses_unbound_or_unfinished_event(monkeypatch, fault):
    result, samples, _ = event_run(monkeypatch, fault=fault)
    assert result["normalized_navigation"] == [], result
    assert samples == []


@pytest.mark.parametrize(
    "fault",
    [
        "gold",
        "hp",
        "potion",
        "deck",
        "relic",
        "owned_relic",
        "selections",
        "generated_cards",
        "drawn_cards",
        "played_cards",
        "spawned_enemies",
    ],
)
def test_v6_navigation_checks_recorded_effects_and_native_history(monkeypatch, fault):
    result, samples, _ = event_run(monkeypatch, fault=fault)
    assert result["normalized_navigation"] == [], result
    assert result["error"] != "event option mismatch", result
    assert samples == []


def test_v7_keeps_event_navigation_behavior(monkeypatch):
    result, _, submitted = event_run(monkeypatch, version=7)
    assert result["error"] == "event option mismatch", result
    assert result["normalized_navigation"] == []
    assert len(submitted) == 1


def test_v6_genuine_native_proceed_remains_an_action(monkeypatch):
    result, _, submitted = event_run(monkeypatch, fault="genuine_proceed")
    assert result["error"] == "missing terminal", result
    assert result["normalized_navigation"] == []
    assert [a[0] for a in submitted] == ["choose_option", "choose_option"]


@pytest.mark.parametrize("multipage", [False, True])
@pytest.mark.parametrize("fault", ["enchant_no_deck", "enchant_hidden_by_deck", "enchant_bad_deck"])
def test_explicit_enchantment_requires_native_instance_and_snapshot_proof(
    monkeypatch, multipage, fault
):
    result, samples, submitted = event_run(monkeypatch, multipage=multipage, fault=fault)
    assert result["normalized_navigation"] == [], result
    assert result["error"] in {
        "completed event enchantment mismatch",
        "completed event deck mismatch",
    }, result
    assert len(submitted) == (2 if multipage else 1)
    assert samples == []


def test_native_event_pages_are_frozen_then_checked_together_at_exit(monkeypatch):
    result, _, submitted = event_run(monkeypatch, multipage=True)
    assert result["error"] == "missing terminal", result
    assert len(submitted) == 2
    assert result["checks"]["completed_event_checkpoint"] == 2
    assert [s["choice_sequence"] for s in result["validated_event_stages"]] == [4, 7]
    stages = result["validated_event_stages"]
    assert stages[0]["observed_at_sequence"] < stages[0]["checked_at_sequence"]
    assert stages[0]["checked_at_sequence"] == stages[1]["checked_at_sequence"]
    assert result["normalized_navigation"][0]["choice_sequence"] == 7


@pytest.mark.parametrize("fault", [None, "location", "not_merchant", "nonadjacent"])
def test_event_closes_before_adjacent_next_room_shop_snapshot(monkeypatch, fault):
    shop = {"t": "shop", "act": 1, "floor": 4}
    room = {"t": "room", "act": 1, "floor": 4, "kind": "merchant", "coord": "2,3"}
    tail = [shop, room]
    if fault == "location":
        shop["floor"] = 5
    elif fault == "not_merchant":
        room["kind"] = "event"
    elif fault == "nonadjacent":
        tail.insert(1, {"t": "diagnostic", "act": 1, "floor": 4})
    result, _, _ = event_run(monkeypatch, tail=tail)
    if fault:
        assert result["error"] == "completed event effect location mismatch"
    else:
        assert result["error"] != "completed event effect location mismatch"
        assert result["validated_event_stages"][-1]["checked_at_sequence"] == 8
        assert result["validated_event_stages"][-1]["effect_sequences"] == [5, 6, 7]


@pytest.mark.parametrize("fault", ["location", "deck"])
def test_next_shop_boundary_still_validates_preceding_event_effects(monkeypatch, fault):
    effect = (
        {"t": "diagnostic", "act": 1, "floor": 4}
        if fault == "location"
        else {"t": "deck", "act": 1, "floor": 3, "cards": []}
    )
    result, _, submitted = event_run(monkeypatch, tail=[
        effect,
        {"t": "shop", "act": 1, "floor": 4},
        {"t": "room", "act": 1, "floor": 4, "kind": "merchant", "coord": "2,3"},
    ])
    assert result["error"] == (
        "completed event effect location mismatch" if fault == "location"
        else "completed event deck mismatch"
    )
    assert len(submitted) == 1


@pytest.mark.parametrize("fault", ["gold", "hp", "deck", "relic", "owned_relic"])
def test_later_native_page_cannot_hide_earlier_effect_mismatch(monkeypatch, fault):
    result, samples, submitted = event_run(monkeypatch, multipage=True, fault=fault)
    assert result["normalized_navigation"] == [], result
    assert len(submitted) == 2
    assert samples == []


@pytest.mark.parametrize("extra_selection", [False, True])
@pytest.mark.parametrize("enchant", [False, True])
def test_nested_event_card_selection_must_finish_and_be_consumed(
    monkeypatch, extra_selection, enchant
):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    before, middle, after = steps[9]["before"], steps[10]["before"], steps[10]["after"]
    choice = before["autospire"]["choices"][0]
    candidates = middle["autospire"]["prompt"]["candidates"]
    by_ref = {c["ref"]: c for c in middle["autospire"]["cards"]}
    selected = [by_ref[c["ref"]] for c in candidates[:2]]
    if enchant:
        after = copy.deepcopy(middle)
        after["decision"] = "map_select"
        after["autospire"]["choices"] = []
        next(c for c in after["autospire"]["cards"] if c["ref"] == selected[0]["ref"])[
            "enchantment"
        ] = {
            "kind": "ENCHANTMENT.NIMBLE",
            "amount": "2",
        }
    after["replay_evidence"] = {
        "selections": [
            [{"ref": c["ref"], "kind": c["kind"], "upgrade": c["upgrade"]} for c in selected]
        ]
    }
    if extra_selection:
        after["replay_evidence"]["selections"].append([])
    location = {"act": 1, "floor": 4}
    events = [
        {
            "t": "header",
            "replay_version": 6,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "fixture",
            "potions": [{"id": p["kind"].split(".", 1)[1]} for p in before["autospire"]["potions"]],
        },
        {"t": "room", **location, "kind": "event", "id": "MORPHIC_GROVE"},
        {
            "t": "decision",
            **location,
            "decision_id": 1,
            "decision_type": "event",
            "event_id": "MORPHIC_GROVE",
            "options": [{"option_id": choice["kind"], "selectable": True}],
        },
        {
            "t": "outcome",
            **location,
            "decision_id": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": choice["kind"],
        },
        {
            "t": "decision",
            **location,
            "decision_id": 2,
            "decision_type": "deck_select_transform",
            "min_select": 2,
            "max_select": 2,
            "decline_available": False,
            "n_presented": len(candidates),
            "n_selectable": len(candidates),
            "options": [
                {
                    "option_index": i,
                    "option_kind": "transform",
                    "option_id": by_ref[c["ref"]]["kind"].split(".", 1)[1],
                    "instance_id": i + 1,
                    "up": by_ref[c["ref"]]["upgrade"],
                    "presented": True,
                    "selectable": True,
                }
                for i, c in enumerate(candidates)
            ],
        },
        {
            "t": "pick",
            **location,
            "decision_id": 2,
            "decision_type": "deck_select_transform",
            "n_picked": 2,
            "selector": "human",
            "cards": [
                {"option_index": i, "c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                for i, c in enumerate(selected)
            ],
        },
        {"t": "gold", **location, "gold": after["player"]["gold"]},
        {
            "t": "deck",
            **location,
            "cards": [
                {
                    "c": next(
                        (n + 1 for n, picked in enumerate(selected) if picked["ref"] == c["ref"]), i + 3
                    ),
                    "id": c["kind"].split(".", 1)[1],
                    "up": c["upgrade"],
                    **(
                        {
                            "enchantment": c["enchantment"]["kind"].split(".", 1)[1],
                            "amount": c["enchantment"]["amount"],
                        }
                        if c.get("enchantment")
                        else {}
                    ),
                }
                for i, c in enumerate(after["autospire"]["cards"])
                if c["zone"] == "deck"
            ],
        },
        {
            "t": "decision",
            **location,
            "decision_id": 3,
            "decision_type": "event",
            "event_id": "MORPHIC_GROVE",
            "options": [],
            "n_presented": 0,
            "n_selectable": 0,
        },
        {
            "t": "outcome",
            **location,
            "decision_id": 3,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": "PROCEED",
        },
    ]
    if enchant:
        events.insert(
            7,
            {
                "t": "enchant",
                **location,
                "c": 1,
                "id": selected[0]["kind"].split(".", 1)[1],
                "enchantment": "NIMBLE",
                "amount_total": 2,
            },
        )
    for seq, event in enumerate(events):
        event["s"] = seq
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            return middle if len(submitted) == 1 else after

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, _ = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert [a[0] for a in submitted] == ["choose_option", "select_cards"], result
    if extra_selection:
        assert result["error"] == "unmatched native event history: selections", result
        assert result["normalized_navigation"] == []
    else:
        assert result["error"] == "missing terminal", result
        assert result["checks"]["native_selection"] == result["checks"]["completed_event_deck"] == 1
        assert result["normalized_navigation"][0]["choice_sequence"] == 3
        assert result["normalized_navigation"][0]["completed_action_sequence"] == 5
        assert result["checks"].get("completed_event_enchantment", 0) == int(enchant)
