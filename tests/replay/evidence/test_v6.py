"""Legacy recording adapters retain source identities and native validation."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def neow_events(version=6):
    return [
        {
            "t": "header",
            "s": 0,
            "replay_version": version,
            "floor": 0,
            "act": 1,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "fixture",
        },
        {"t": "room", "s": 1, "floor": 1, "act": 1, "kind": "event", "id": "NEOW"},
        {
            "t": "decision",
            "s": 2,
            "floor": 1,
            "act": 1,
            "decision_id": 1,
            "decision_type": "event",
            "event_id": "NEOW",
            "options": [
                {
                    "option_id": "NEOW.pages.INITIAL.options.SILVER_CRUCIBLE",
                    "selectable": True,
                    "grants_relic": "SILVER_CRUCIBLE",
                }
            ],
        },
        {
            "t": "outcome",
            "s": 3,
            "floor": 1,
            "act": 1,
            "decision_id": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": "NEOW.pages.INITIAL.options.SILVER_CRUCIBLE",
        },
        {"t": "relic", "s": 4, "floor": 1, "act": 1, "decision_id": 1, "id": "SILVER_CRUCIBLE"},
        {
            "t": "decision",
            "s": 5,
            "floor": 1,
            "act": 1,
            "decision_id": 2,
            "decision_type": "event",
            "event_id": "NEOW",
            "options": [],
            "n_presented": 0,
            "n_selectable": 0,
        },
        *[
            {
                "t": "outcome",
                "s": seq,
                "floor": 1,
                "act": 1,
                "decision_id": 2,
                "decision_type": "event",
                "outcome": "chosen",
                "option_id": "PROCEED",
            }
            for seq in [6, 7]
        ],
    ]


def fake_neow(monkeypatch, *, phase="map_select", relic=True):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    choice = before["autospire"]["choices"][0]
    choice["kind"] = "NEOW.pages.INITIAL.options.SILVER_CRUCIBLE"
    after = copy.deepcopy(before)
    after["decision"] = phase
    after["autospire"]["choices"] = []
    if relic:
        after["autospire"]["relics"].append({"kind": "RELIC.SILVER_CRUCIBLE"})
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, request):
            return before

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            return after

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return submitted


def test_v6_completed_neow_navigation_has_no_fabricated_action(monkeypatch):
    submitted = fake_neow(monkeypatch)
    events = neow_events()
    original = copy.deepcopy(events)
    result, samples = converter.convert(events, ROOT, include_noncombat=True)
    assert result["error"] == "missing terminal"
    assert [n["sequence"] for n in result["normalized_navigation"]] == [6, 7]
    assert all(
        n["decision_id"] == 2 and n["event_id"] == "NEOW" for n in result["normalized_navigation"]
    )
    assert len(submitted) == len(result["actions"]) == result["discarded_noncombat"] == 1
    assert samples == []
    assert events == original


@pytest.mark.parametrize(
    "fault",
    [
        "v7",
        "wrong_event",
        "wrong_id",
        "nonempty_offer",
        "missing_effect",
        "native_effect",
        "native_phase",
        "intervening_room",
    ],
)
def test_legacy_neow_navigation_requires_unambiguous_completed_event(monkeypatch, fault):
    fake_neow(
        monkeypatch,
        phase="event_choice" if fault == "native_phase" else "map_select",
        relic=fault != "native_effect",
    )
    events = neow_events(7 if fault == "v7" else 6)
    if fault == "wrong_event":
        events[5]["event_id"] = "OTHER"
    if fault == "wrong_id":
        events[6]["decision_id"] = 9
    if fault == "nonempty_offer":
        events[5]["options"] = [{"option_id": "PROCEED"}]
    if fault == "missing_effect":
        events.pop(4)
    if fault == "intervening_room":
        events.insert(
            6, {"t": "room", "s": 55, "act": 1, "floor": 2, "kind": "event", "id": "OTHER"}
        )
    result, _ = converter.convert(events, ROOT)
    assert result["error"] == "event option mismatch"
    assert result.get("normalized_navigation", []) == []


def mapped_rooms():
    return [
        {"t": "header", "s": 0, "replay_version": 6, "act": 1, "floor": 0},
        {
            "t": "map",
            "s": 1,
            "act": 1,
            "nodes": [{"coord": "0,1", "kind": "monster"}, {"coord": "1,1", "kind": "unknown"}],
        },
        {"t": "room", "s": 2, "act": 1, "floor": 2, "coord": "0,1", "kind": "combat", "id": "A"},
        {
            "t": "room",
            "s": 3,
            "act": 1,
            "floor": 2,
            "coord": "0,1",
            "kind": "combat",
            "id": "NESTED",
        },
        {"t": "room", "s": 4, "act": 1, "floor": 3, "coord": "1,1", "kind": "combat", "id": "B"},
        {"t": "header", "s": 5, "replay_version": 7, "act": 1, "floor": 3},
        {"t": "room", "s": 6, "act": 1, "floor": 4, "coord": "0,1", "kind": "combat", "id": "C"},
    ]


def test_depth_inference_is_segment_specific_and_never_defaults_unknown():
    events = mapped_rooms()
    original = copy.deepcopy(events)
    normalized = execution_restart_planning.normalize_legacy_rooms(events)
    assert normalized[2]["depth"] == 1
    assert normalized[2]["replay_depth_origin"] == "v6_direct_map_entry"
    assert all("depth" not in normalized[i] for i in [3, 4, 6])
    assert events == original


@pytest.mark.parametrize("fault", ["gap", "missing_map", "partial_start", "v7"])
def test_depth_requires_complete_direct_map_context(fault):
    events = mapped_rooms()[:3]
    if fault == "gap":
        events.insert(2, {"t": "gap", "s": 55})
    if fault == "missing_map":
        events.pop(1)
    if fault == "partial_start":
        events[0]["floor"] = 1
    if fault == "v7":
        events[0]["replay_version"] = 7
    assert "depth" not in execution_restart_planning.normalize_legacy_rooms(events)[-1]


def test_v6_real_event_proceed_is_executed(monkeypatch):
    before = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    choice = before["autospire"]["choices"][0]
    choice["kind"] = "PROCEED"
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, request):
            return before

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            return before

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    events = [
        neow_events()[0],
        {
            "t": "outcome",
            "s": 1,
            "outcome": "chosen",
            "decision_type": "event",
            "option_id": "PROCEED",
        },
    ]
    result, _ = converter.convert(events, ROOT)
    assert result["error"] == "missing terminal"
    assert submitted == [("choose_option", choice["ref"])]
    assert result["normalized_navigation"] == []


def mixed_restart_events():
    deck = [{"c": 1, "id": "STRIKE_IRONCLAD", "up": 0}]
    header = {
        **neow_events()[0],
        "starting_deck": deck,
        "build_id_full": "v0.111.0+fixture",
        "player_count": 1,
        "game_mode": "standard",
        "modifiers": [],
    }
    room = {"t": "room", "s": 3, "act": 1, "floor": 2, "coord": "0,1", "kind": "combat", "id": "A"}
    combat = {
        "t": "combat_start",
        "s": 4,
        "act": 1,
        "floor": 2,
        "combat_id": "1.2:A",
        "rng_state": {"shuffle": 1},
    }
    return [
        header,
        {"t": "map", "s": 1, "act": 1, "nodes": [{"coord": "0,1", "kind": "monster"}]},
        {"t": "deck", "s": 2, "cards": deck},
        room,
        combat,
        {"t": "end", "s": 5, "terminal_reason": "left_run", "is_game_over": False},
        {
            **header,
            "s": 6,
            "floor": 2,
            "replay_version": 7,
            "mods": [],
            "starting_deck": [{**deck[0], "c": 11}],
        },
        {"t": "resume", "s": 7, "act": 1, "floor": 2, "combat_id": "1.2:A"},
        {"t": "remap", "s": 8, "exact": True, "cards": [{"from": 1, "to": 11}]},
        {**room, "s": 9, "depth": 1},
        {**combat, "s": 10},
    ]


@pytest.mark.parametrize(
    "fault", [None, "v7_missing_depth", "unknown_map", "mods", "downgrade", "seed", "rng"]
)
def test_v6_to_v7_restart_preserves_game_identity_and_checkpoint(fault):
    events = mixed_restart_events()
    if fault == "v7_missing_depth":
        events[9].pop("depth")
    if fault == "unknown_map":
        events[1]["nodes"][0]["kind"] = "unknown"
    if fault == "mods":
        events[6]["mods"] = [{"id": "unknown"}]
    if fault == "downgrade":
        events[0]["replay_version"], events[6]["replay_version"] = 7, 6
    if fault == "seed":
        events[6]["seed"] = "changed"
    if fault == "rng":
        events[10]["rng_state"] = {"shuffle": 2}
    if fault:
        with pytest.raises(ValueError, match="restart:"):
            execution_restart_planning.replay_restarts(events)
    else:
        branches, canonical = execution_restart_planning.replay_restarts(events)
        assert len(branches) == 1
        assert canonical[-3]["t"] == "replay_resume"
        assert canonical[-3]["header"]["replay_version"] == 7
        assert [e["s"] for e in canonical] == [0, 1, 2, 7, 9, 10]


def test_neow_rewind_preserves_first_act_from_original_source(monkeypatch):
    events = mixed_restart_events()
    events.insert(4, {"t": "act", "s": 30, "act": 1, "name": "UNDERDOCKS"})
    events.append({"t": "act", "s": 31, "act": 1, "name": "HIVE"})
    _, canonical = execution_restart_planning.replay_restarts(events)
    assert canonical[0]["replay_first_act"] == "UNDERDOCKS"
    assert not any(e.get("name") == "UNDERDOCKS" for e in canonical)
    requested = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            requested.append(command)
            raise ValueError("stop after start")

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    execution_segment._convert_segment(canonical, ROOT)
    assert requested[0]["first_act"] == "UNDERDOCKS"


def payment_fixture(monkeypatch, *, version=6, fault=None, automatic=False):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    card = hand[0]
    before["replay_evidence"] = {
        "generated_cards": [],
        "played_cards": [],
        "card_payment_version": 1,
    }
    after = copy.deepcopy(before)
    after["decision"] = "reward_screen"
    after.pop("round", None)
    native = {
        "kind": card["kind"],
        "ref": card["ref"],
        "auto": False,
        "play_index": 0,
        "play_count": 1,
        "target": None,
        "result_pile": "discard",
        "cost_paid": 1,
        "stars_paid": 0,
    }
    after["replay_evidence"]["played_cards"] = [native]
    if automatic:
        after["replay_evidence"]["played_cards"].append({**native, "auto": True, "play_count": 1})
    if fault in {"old_engine", "no_turn_old_engine"}:
        before["replay_evidence"].pop("card_payment_version")
    if fault == "missing_native":
        native.pop("cost_paid")
    events = [
        {
            "t": "header",
            "s": 0,
            "character": "REGENT",
            "ascension": 10,
            "seed": "payment",
            "replay_version": version,
        },
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": i,
                    "id": c["kind"].split(".", 1)[1],
                    "hp": before["enemies"][i]["hp"],
                    "max_hp": before["enemies"][i]["max_hp"],
                }
                for i, c in enumerate(before["autospire"]["enemies"])
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        *(
            [{"t": "energy", "s": 100, "energy": before["energy"] - int(fault == "known_mismatch")}]
            if fault in {"known_match", "known_mismatch"}
            else []
        ),
        {"t": "turn", "s": 101, "side": "player"},
        {
            "t": "play",
            "s": 102,
            "c": 0,
            "id": card["kind"].split(".", 1)[1],
            "up": card["upgrade"],
            "cost_paid": 2 if fault == "wrong_energy_paid" else 1,
            "stars_paid": 1 if fault == "wrong_stars_paid" else 0,
        },
        *(
            [
                {
                    "t": "play",
                    "s": 103,
                    "c": 0,
                    "id": card["kind"].split(".", 1)[1],
                    "up": card["upgrade"],
                    "auto": True,
                    "cost_paid": 0 if fault == "wrong_auto_paid" else 1,
                    "stars_paid": 0,
                }
            ]
            if automatic
            else []
        ),
        {"t": "combat_end", "s": 104, "result": "victory"},
        {"t": "decision", "s": 105, "decision_id": 1},
    ]
    if fault == "missing_recorded":
        next(e for e in events if e["s"] == 102).pop("cost_paid")
    if fault == "no_turn_old_engine":
        events = [e for e in events if e["t"] != "turn"]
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
            return after

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return converter.convert(events, ROOT), submitted


@pytest.mark.parametrize("fault", [None, "known_match"])
def test_v6_unknown_absolute_energy_requires_independent_actual_payment(monkeypatch, fault):
    (result, samples), submitted = payment_fixture(monkeypatch, fault=fault)
    assert result["error"] == "missing terminal"
    assert result["completed_combats"] == len(samples) == len(submitted) == 1
    assert result["checks"]["native_cost_paid"] == result["checks"]["native_stars_paid"] == 1
    assert result["checks"].get("v6_turn_energy_unknown", 0) == int(fault is None)
    assert result["checks"].get("turn_energy", 0) == int(fault == "known_match")
    assert "replay_evidence" not in samples[0]["observation"]


@pytest.mark.parametrize(
    "fault, error, actions",
    [
        ("old_engine", "missing native card payment evidence", 0),
        ("no_turn_old_engine", "missing native card payment evidence", 0),
        ("missing_native", "missing native or recorded card payment evidence", 1),
        ("missing_recorded", "missing native or recorded card payment evidence", 1),
        ("wrong_energy_paid", "native card payment mismatch: cost_paid", 1),
        ("wrong_stars_paid", "native card payment mismatch: stars_paid", 1),
        ("known_mismatch", "unresolved turn energy mismatch", 0),
    ],
)
def test_v6_missing_telemetry_does_not_hide_payment_or_known_energy_mismatch(
    monkeypatch, fault, error, actions
):
    (result, samples), submitted = payment_fixture(monkeypatch, fault=fault)
    assert result["error"] == error
    assert samples == []
    assert len(submitted) == actions


def test_v7_missing_energy_telemetry_remains_a_contradiction(monkeypatch):
    (result, samples), submitted = payment_fixture(monkeypatch, version=7)
    assert result["error"] == "unresolved turn energy mismatch"
    assert samples == submitted == []


@pytest.mark.parametrize("fault", [None, "wrong_auto_paid"])
def test_v6_automatic_play_uses_actual_native_payment_not_assumed_zero(monkeypatch, fault):
    (result, samples), _ = payment_fixture(monkeypatch, fault=fault, automatic=True)
    assert result["error"] == (
        "missing terminal" if fault is None else "native card payment mismatch: cost_paid"
    )
    assert len(samples) == int(fault is None)
    if fault is None:
        assert result["checks"]["native_cost_paid"] == result["checks"]["native_stars_paid"] == 2


def test_missing_hp_baseline_is_reported_without_guessing_native_hp(monkeypatch):
    fake_neow(monkeypatch)
    events = [*neow_events(), {"t": "hit", "s": 8, "dst": "player", "dmg": 1}]
    result, samples = converter.convert(events, ROOT, include_noncombat=True)
    assert result["error"] == "missing player HP baseline"
    assert result["last_sequence"] == 8
    assert samples == []
