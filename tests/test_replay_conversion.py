"""Minimal public replay prefixes exercise real pending-prompt transitions."""

import copy
import importlib.util
import json
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "convert_replays", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
CASES = json.loads((Path(__file__).parent / "fixtures/replay/replay-prompts.json").read_text())


@pytest.mark.parametrize("boundary", ["play", "turn", "pick", "potion_start", "end_turn"])
def test_energy_payment_never_crosses_another_input_or_turn(boundary):
    events = [
        {"t": "energy", "d": -1, "energy": 3},
        {"t": boundary},
        {"t": "stars", "d": -3},
        {"t": "play", "cost_paid": 1},
    ]
    assert _module.play_energy_payment(events, 3) is None


@pytest.mark.parametrize("fault", [None, "energy_changed", "wrong_payment", "no_payment"])
def test_free_action_can_defer_energy_only_until_a_valid_payment(monkeypatch, fault):
    state = json.loads((Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    state["energy"] = 4
    hand = [c for c in state["autospire"]["cards"] if c["zone"] == "hand"]
    free_id, free = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD.DEFEND_REGENT")
    paid_id, paid = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD.STRIKE_REGENT")
    free["cost"] = 0
    after = copy.deepcopy(state)
    after["energy"] = 5 if fault == "energy_changed" else 4
    moved = next(c for c in after["autospire"]["cards"] if c["ref"] == free["ref"])
    moved.update(zone="discard", index=None)
    after["autospire"]["legal_actions"] = [
        action
        for action in after["autospire"]["legal_actions"]
        if free["ref"] not in action["tokens"]
    ]
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            submitted.append(action)
            return after

    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": 0,
                    "id": state["autospire"]["enemies"][0]["kind"].split(".", 1)[1],
                    "hp": state["enemies"][0]["hp"],
                    "max_hp": state["enemies"][0]["max_hp"],
                }
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "energy", "s": 100, "energy": 3},
        {"t": "turn", "s": 101, "side": "player"},
        {
            "t": "play",
            "s": 102,
            "c": free_id,
            "id": "DEFEND_REGENT",
            "up": free["upgrade"],
            "cost_paid": 0,
        },
    ]
    if fault == "no_payment":
        events.append({"t": "combat_end", "s": 103, "result": "victory"})
    else:
        events += [
            {"t": "energy", "s": 103, "energy": 2 if fault == "wrong_payment" else 3, "d": -1},
            {"t": "stars", "s": 104, "d": -3, "stars": 0},
            {"t": "power", "s": 105, "id": "STRENGTH_POWER", "n": 1, "tgt": "REGENT"},
            {
                "t": "play",
                "s": 106,
                "c": paid_id,
                "id": "STRIKE_REGENT",
                "up": paid["upgrade"],
                "cost_paid": 1,
                "target_cid": 0,
            },
        ]
    monkeypatch.setattr(_module, "EngineClient", Client)
    result, samples = _module.convert(events, Path("."))
    assert (
        result["error"]
        == {
            None: "missing terminal",
            "energy_changed": "unverified action changed energy",
            "wrong_payment": "pre-action energy mismatch",
            "no_payment": "unresolved terminal energy",
        }[fault]
    ), result
    assert len(submitted) == (2 if fault is None else 1)
    assert samples == []
    if fault is None:
        assert result["checks"]["deferred_energy_neutral_action"] == 1
        assert result["checks"]["pre_action_energy"] == 1


@pytest.mark.parametrize(
    "fault", [None, "wrong_result", "missing_trigger", "intervening_input", "preceding_damage"]
)
@pytest.mark.parametrize(
    "effect", ["lightning", "glass", "dark_lightning", "ethereal", "ethereal_juggernaut", "plating"]
)
def test_terminal_passive_reconstructs_only_a_verified_end_turn(monkeypatch, fault, effect):
    state = json.loads((Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    state["enemies"][0]["hp"] = 4 if fault == "preceding_damage" else 1
    state["autospire"]["orbs"] = (
        []
        if fault == "missing_trigger" or effect not in {"lightning", "glass", "dark_lightning"}
        else [
            {
                "ref": "lightning",
                "kind": "ORB.GLASS_ORB" if effect == "glass" else "ORB.LIGHTNING_ORB",
                "position": 0,
                "passive": 3,
                "evoke": 8,
            }
        ]
    )
    hand = [c for c in state["autospire"]["cards"] if c["zone"] == "hand"]
    if effect in {"lightning", "glass", "dark_lightning"} and fault != "missing_trigger":
        state["autospire"]["orbs"].insert(
            0, {"ref": "plasma", "kind": "ORB.PLASMA_ORB", "position": 0, "passive": 1, "evoke": 2}
        )
        state["autospire"]["orbs"][1]["position"] = 1
        if effect == "dark_lightning":
            state["autospire"]["orbs"].insert(
                1, {"ref": "dark", "kind": "ORB.DARK_ORB", "position": 1, "passive": 6, "evoke": 18}
            )
            state["autospire"]["orbs"][2]["position"] = 2
        if effect == "lightning":
            state["autospire"]["orbs"].append(
                {"ref": "frost", "kind": "ORB.FROST_ORB", "position": 2, "passive": 2, "evoke": 5}
            )
    if effect in {"ethereal", "ethereal_juggernaut"}:
        hand[0]["keywords"] = ["Ethereal"]
        if fault != "missing_trigger" and effect == "ethereal":
            relic = copy.deepcopy(state["autospire"]["relics"][0])
            relic.update(ref="charons-ashes", kind="RELIC.CHARONS_ASHES", stats={})
            state["autospire"]["relics"].append(relic)
    if effect in {"plating", "ethereal_juggernaut"} and fault != "missing_trigger":
        state["autospire"]["effects"] = [
            {
                "ref": kind,
                "kind": "POWER." + kind,
                "owner": "player",
                "amount": amount,
                "stack_type": "Counter",
                "power_type": "Buff",
                "stats": {},
            }
            for kind, amount in [
                ("PLATING_POWER" if effect == "plating" else "FEEL_NO_PAIN_POWER", 6),
                ("JUGGERNAUT_POWER", 8),
            ]
        ]
    intermediate = copy.deepcopy(state)
    intermediate["enemies"][0]["hp"] = 1
    if fault == "preceding_damage":
        next(c for c in intermediate["autospire"]["cards"] if c["ref"] == hand[2]["ref"])[
            "zone"
        ] = "discard"
        intermediate["hand"] = [c for c in intermediate["hand"] if c["id"] != "STRIKE_REGENT"]
        intermediate["autospire"]["legal_actions"] = [
            a
            for a in intermediate["autospire"]["legal_actions"]
            if hand[2]["ref"] not in a["tokens"]
        ]
    after = copy.deepcopy(intermediate)
    if fault != "wrong_result":
        after["decision"] = "reward_screen"
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            submitted.append(action)
            if fault == "preceding_damage" and len(submitted) == 1:
                return intermediate
            return after

    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": 0,
                    "id": state["autospire"]["enemies"][0]["kind"].split(".", 1)[1],
                    "hp": state["enemies"][0]["hp"],
                    "max_hp": state["enemies"][0]["max_hp"],
                }
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "energy", "s": 100, "energy": state["energy"]},
        {"t": "turn", "s": 101, "side": "player"},
    ]
    if fault == "preceding_damage":
        events += [
            {
                "t": "play",
                "s": 101,
                "c": 2,
                "id": "STRIKE_REGENT",
                "up": hand[2]["upgrade"],
                "target_cid": 0,
            },
            {"t": "hit", "s": 101, "src": "player", "dst_cid": 0, "dmg": 3},
        ]
    if effect in {"ethereal", "ethereal_juggernaut"}:
        events += [
            {"t": "block", "s": 102, "src": "player", "n": 3},
            {
                "t": "exhaust",
                "s": 103,
                "c": 0,
                "id": hand[0]["kind"].split(".", 1)[1],
                "ethereal": True,
            },
        ]
    elif effect == "plating":
        events.append(
            {"t": "block", "s": 102, "src": "player", "n": 6, "left": state["player"]["block"] + 6}
        )
    else:
        if effect == "dark_lightning":
            events.append({"t": "orb_passive", "s": 102, "id": "DARK_ORB", "val": 6})
        events.append(
            {
                "t": "orb_passive",
                "s": 103 if effect == "dark_lightning" else 102,
                "id": "GLASS_ORB" if effect == "glass" else "LIGHTNING_ORB",
                "val": 3,
            }
        )
    events += [
        {"t": "hit", "s": 104, "src": "player", "dst_cid": 0, "dmg": 1},
        {
            "t": "death",
            "s": 105,
            "tgt_cid": 0,
            "killed_by": {
                "ethereal": "CHARONS_ASHES",
                "ethereal_juggernaut": "JUGGERNAUT_POWER",
                "plating": "JUGGERNAUT_POWER",
                "glass": "GLASS_ORB",
                "lightning": "LIGHTNING_ORB",
                "dark_lightning": "LIGHTNING_ORB",
            }[effect],
        },
        {"t": "combat_end", "s": 110, "result": "victory"},
        {"t": "decision", "s": 111, "decision_id": 1},
    ]
    if effect == "lightning":
        events.insert(-2, {"t": "orb_passive", "s": 106, "id": "FROST_ORB", "val": 2})
    if fault == "intervening_input":
        events.insert(-2, {"t": "outcome", "s": 109, "outcome": "cancelled"})
    monkeypatch.setattr(_module, "EngineClient", Client)
    result, samples = _module.convert(events, Path("."))
    if fault in ("missing_trigger", "intervening_input"):
        assert submitted == []
        assert result["error"] == "combat result mismatch", result
    elif fault == "wrong_result":
        assert submitted == [("end_turn",)]
        assert result["error"] == "terminal turn-end result mismatch", result
        assert samples == []
    else:
        assert submitted == (
            [("play_card", hand[2]["ref"], state["autospire"]["enemies"][0]["ref"])]
            if fault == "preceding_damage"
            else []
        ) + [("end_turn",)], result
        assert result["checks"]["inferred_terminal_turn_end"] == 1
        assert result["completed_combats"] == 1
        assert len(samples) == (2 if fault == "preceding_damage" else 1)


@pytest.mark.parametrize("option", ["UNCOVER_FUTURE", "PAYMENT_PLAN"])
def test_crystal_sphere_stops_before_unrecorded_minigame_inputs(monkeypatch, option):
    option_id = "CRYSTAL_SPHERE.pages.INITIAL.options." + option
    state = {
        "decision": "event_choice",
        "autospire": {"choices": [{"kind": option_id, "ref": "choice"}]},
    }

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, *args, **kwargs):
            pytest.fail("must not invent unrecorded cell clicks or invoke the graphical minigame")

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(
        [
            {"t": "header", "s": 0, "seed": "fixture", "character": "IRONCLAD", "ascension": 0},
            {
                "t": "outcome",
                "s": 1,
                "outcome": "chosen",
                "decision_type": "event",
                "option_id": option_id,
            },
        ],
        Path("."),
    )
    assert result["error"] == "missing crystal sphere cell/tool input trace"
    assert result["actions"] == []


@pytest.mark.parametrize("fault", [None, "hp", "kind", "duplicate", "missing"])
def test_spawn_history_preserves_enemies_absent_from_decision_snapshot(monkeypatch, fault):
    state = json.loads((Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    state["replay_evidence"] = {
        "spawned_enemies": []
        if fault == "missing"
        else [
            {"ref": "dead-bomb", "kind": "MONSTER.GAS_BOMB", "slot": "bomb1", "hp": 7, "max_hp": 7}
        ]
    }

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": i,
                    "id": e["kind"].split(".", 1)[1],
                    "hp": stats["hp"],
                    "max_hp": stats["max_hp"],
                }
                for i, (e, stats) in enumerate(zip(state["autospire"]["enemies"], state["enemies"]))
            ],
        },
        {
            "t": "spawn",
            "s": 2,
            "cid": 99,
            "id": "WRONG" if fault == "kind" else "GAS_BOMB",
            "side": "enemy",
            "slot": "bomb1",
            "hp": 8 if fault == "hp" else 7,
            "max_hp": 7,
        },
    ]
    if fault == "duplicate":
        events.append({**events[-1], "s": 3})
    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    if fault in ("hp", "kind"):
        assert result["error"] == "native enemy spawn mismatch"
    elif fault in ("duplicate", "missing"):
        assert result["error"] == "recorded spawn absent from native history"
    else:
        assert result["error"] == "missing terminal", result
        assert result["checks"]["native_enemy_spawn"] == 1


@pytest.mark.parametrize(
    "source,destination", [("discard", "hand"), ("draw", "hand"), ("hand", "draw")]
)
def test_selected_combat_card_transfer_updates_only_the_selected_instance(source, destination):
    card = {"ref": "selected", "zone": source}
    after = [{"ref": "selected", "zone": destination}, {"ref": "other", "zone": "hand"}]
    refs = {2: "other"}
    hand = [2]
    if source == "hand":
        refs[1] = "selected"
        hand.append(1)
    _module.track_selected_combat_cards([(1, card)], after, refs, hand)
    assert refs == {1: "selected", 2: "other"}
    assert set(hand) == ({1, 2} if destination == "hand" else {2})
    # Repeating the same observation must not duplicate a hand entry.
    _module.track_selected_combat_cards([(1, card)], after, refs, hand)
    assert len(hand) == len(set(hand))


def test_selected_card_transfer_rejects_aliases_and_leaves_unselected_changes_unacknowledged():
    after = [{"ref": "selected", "zone": "hand"}, {"ref": "unselected", "zone": "hand"}]
    refs = {7: "selected"}
    with pytest.raises(ValueError, match="selected card identity"):
        _module.track_selected_combat_cards(
            [(1, {"ref": "selected", "zone": "discard"})], after, refs, []
        )
    refs, hand = {}, []
    _module.track_selected_combat_cards(
        [(1, {"ref": "selected", "zone": "discard"})], after, refs, hand
    )
    assert refs == {1: "selected"}
    assert hand == [1]


@pytest.mark.parametrize("wrong_index", [False, True])
@pytest.mark.parametrize("turn_end", [False, True, "missing", "intervening_input"])
def test_repeated_resolution_consumes_native_history_without_submitting_again(
    monkeypatch, wrong_index, turn_end
):
    state = json.loads((Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    hand = [c for c in state["autospire"]["cards"] if c["zone"] == "hand"]
    cid, card = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD.DEFEND_REGENT")
    state["replay_evidence"] = {"generated_cards": [], "played_cards": []}
    after = copy.deepcopy(state)
    after["replay_evidence"]["played_cards"] = [
        {
            "ref": card["ref"],
            "kind": card["kind"],
            "auto": bool(turn_end),
            "play_index": i,
            "play_count": 2,
            "target": None,
        }
        for i in range(2)
    ]
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            submitted.append(action)
            return after

    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": i,
                    "id": e["kind"].split(".", 1)[1],
                    "hp": stats["hp"],
                    "max_hp": stats["max_hp"],
                }
                for i, (e, stats) in enumerate(zip(state["autospire"]["enemies"], state["enemies"]))
            ],
        },
    ]
    events += [
        {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
        for i, c in enumerate(hand)
    ]
    events += [
        {
            "t": "play",
            "s": 100 + i,
            "c": cid,
            "id": "DEFEND_REGENT",
            "up": card["upgrade"],
            "play_index": i + (1 if wrong_index and i else 0),
            "play_count": 2,
            "auto": bool(turn_end),
        }
        for i in range(2)
    ]
    if turn_end == "intervening_input":
        events.append({"t": "play", "s": 102, "auto": False})
    if turn_end and turn_end != "missing":
        events.append({"t": "end_turn", "s": 103, "side": "player"})
    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    if turn_end in ("missing", "intervening_input"):
        assert submitted == []
        assert result["error"] == "recorded play absent from native history"
        return
    assert len(submitted) == 1
    assert submitted[0][0] == ("end_turn" if turn_end else "play_card")
    assert result["error"] == ("native play mismatch" if wrong_index else "missing terminal")
    if not wrong_index:
        assert result["checks"]["native_card_play"] == 2


@pytest.mark.parametrize("wrong_kind", [False, True])
def test_automatic_nonhand_selection_requires_matching_native_choice(monkeypatch, wrong_kind):
    state = json.loads((Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    selected = next(c for c in state["autospire"]["cards"] if c["zone"] == "draw")
    state["replay_evidence"] = {
        "selections": [[{k: selected[k] for k in ("ref", "kind", "upgrade", "zone")}]]
    }

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            raise AssertionError("automatic selection must not submit another action")

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(
        [
            {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
            {
                "t": "pick",
                "s": 1,
                "selector": "human",
                "n_picked": 1,
                "cards": [
                    {
                        "c": 77,
                        "id": "WRONG" if wrong_kind else selected["kind"].split(".", 1)[1],
                        "up": selected["upgrade"],
                    }
                ],
            },
        ],
        Path("."),
    )
    assert result["actions"] == []
    assert result["error"] == (
        "native selection metadata mismatch" if wrong_kind else "missing terminal"
    )
    if not wrong_kind:
        assert result["checks"]["automatic_native_selection"] == 1


def test_opening_order_binds_duplicate_card_instances_and_rejects_wrong_metadata():
    event = {"order_c": [71, 72], "order_deck_c": [2, 1]}
    deck = {1: {"id": "STRIKE_NECROBINDER", "up": 0}, 2: {"id": "STRIKE_NECROBINDER", "up": 1}}
    native = [
        {"ref": "upgraded", "kind": "CARD.STRIKE_NECROBINDER", "upgrade": 1},
        {"ref": "plain", "kind": "CARD.STRIKE_NECROBINDER", "upgrade": 0},
    ]
    assert _module.opening_card_refs(event, deck, native) == {71: "upgraded", 72: "plain"}
    with pytest.raises(ValueError, match="opening card metadata"):
        _module.opening_card_refs(event, deck, list(reversed(native)))
    with pytest.raises(ValueError, match="opening card identity"):
        _module.opening_card_refs(dict(event, order_c=[71, 71]), deck, native)
    deck[2]["up"] = 0
    assert _module.opening_card_refs(
        event, deck, native, {71: {"id": "STRIKE_NECROBINDER", "count": 1}}
    ) == {71: "upgraded", 72: "plain"}


def test_deck_selection_distinguishes_duplicate_cards_by_verified_offer():
    offer = {
        "decision_id": 2,
        "decision_type": "deck_select_transform",
        "n_presented": 2,
        "n_selectable": 2,
        "min_select": 1,
        "max_select": 1,
        "options": [
            {
                "option_index": i,
                "option_id": "STRIKE_IRONCLAD",
                "instance_id": i + 1,
                "up": 0,
                "presented": True,
                "selectable": True,
            }
            for i in range(2)
        ],
    }
    pick = {
        "decision_id": 2,
        "decision_type": "deck_select_transform",
        "n_picked": 1,
        "cards": [{"option_index": 1, "c": 2, "id": "STRIKE_IRONCLAD", "up": 0}],
    }
    cards = [
        {"ref": ref, "kind": "CARD.STRIKE_IRONCLAD", "upgrade": 0, "zone": "deck"}
        for ref in ("a", "b")
    ]
    assert _module.deck_pick_indices(pick, offer, {"a": 0, "b": 1}, cards) == [1]
    pick["cards"][0]["c"] = 1
    with pytest.raises(ValueError, match="identity mismatch"):
        _module.deck_pick_indices(pick, offer, {"a": 0, "b": 1}, cards)
    pick["cards"][0]["c"] = 2
    cards[0]["upgrade"] = 1
    with pytest.raises(ValueError, match="offer mismatch"):
        _module.deck_pick_indices(pick, offer, {"a": 0, "b": 1}, cards)
    with pytest.raises(ValueError, match="missing deck selection offer"):
        _module.deck_pick_indices(pick, None, {"a": 0, "b": 1}, cards)


def test_deck_selection_translates_visible_index_past_disabled_card():
    offer = {
        "decision_id": 1,
        "decision_type": "deck_select_remove",
        "n_presented": 2,
        "n_selectable": 1,
        "min_select": 1,
        "max_select": 1,
        "options": [
            {
                "option_index": 0,
                "option_id": "ASCENDERS_BANE",
                "instance_id": 4,
                "presented": True,
                "selectable": False,
            },
            {
                "option_index": 1,
                "option_id": "STRIKE_IRONCLAD",
                "instance_id": 5,
                "presented": True,
                "selectable": True,
            },
        ],
    }
    cards = [
        {"ref": "curse", "zone": "deck", "kind": "CARD.ASCENDERS_BANE", "upgrade": 0},
        {"ref": "strike", "zone": "deck", "kind": "CARD.STRIKE_IRONCLAD", "upgrade": 0},
    ]
    pick = {
        "decision_id": 1,
        "decision_type": "deck_select_remove",
        "n_picked": 1,
        "cards": [{"option_index": 1, "c": 5, "id": "STRIKE_IRONCLAD"}],
    }
    assert _module.deck_pick_indices(pick, offer, {"strike": 0}, cards) == [0]
    pick["cards"] = [{"option_index": 0, "c": 4, "id": "ASCENDERS_BANE"}]
    with pytest.raises(ValueError, match="disabled"):
        _module.deck_pick_indices(pick, offer, {"strike": 0}, cards)


@pytest.mark.parametrize("step_index, kind", [(1, "upgrade"), (6, "remove")])
def test_selection_surface_opens_native_smith_or_shop_flow_once(monkeypatch, step_index, kind):
    steps = json.loads((Path(__file__).parent / "fixtures/protocol/noncombat.json").read_text())["steps"]
    opening, selection = steps[step_index : step_index + 2]
    state = opening["after"]
    deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
    refs = {c["ref"] for c in state["autospire"]["prompt"]["candidates"]}
    options = [
        {
            "option_index": i,
            "option_id": c["kind"].split(".", 1)[1],
            "instance_id": i + 1,
            "up": c["upgrade"],
            "presented": True,
            "selectable": c["ref"] in refs,
        }
        for i, c in enumerate(deck)
    ]
    selected = next(o for o, c in zip(options, deck) if c["ref"] == selection["action"][1])
    events = [
        {"t": "header", "s": 0, "character": "IRONCLAD", "ascension": 0, "seed": "fixture"},
        {
            "t": "decision",
            "s": 1,
            "decision_id": 1,
            "decision_type": f"deck_select_{kind}",
            "n_presented": len(options),
            "n_selectable": len(refs),
            "min_select": 1,
            "max_select": 1,
            "options": options,
        },
        {
            "t": "pick",
            "s": 2,
            "decision_id": 1,
            "decision_type": f"deck_select_{kind}",
            "selector": "human",
            "n_picked": 1,
            "cards": [
                {
                    "option_index": selected["option_index"],
                    "c": selected["instance_id"],
                    "id": selected["option_id"],
                    "up": selected["up"],
                }
            ],
        },
    ]
    if kind == "upgrade":
        events.append({"t": "rest", "s": 3, "option": "smith"})
    else:
        events.append(
            {
                "t": "buy",
                "s": 3,
                "kind": "removal_service",
                "cost_resource": "gold",
                "cost_current": 75,
                "gold_on_hand": selection["after"]["player"]["gold"],
            }
        )
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return opening["before"]

        def submit(self, action, *, revision):
            step = [opening, selection][len(submitted)]
            assert action == tuple(step["action"])
            submitted.append(action)
            return step["after"]

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    assert result["error"] == "missing terminal", result
    assert len(submitted) == 2


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["expected_action"])
def test_replay_executes_pending_prompts(case):
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    result, _ = _module.convert(case["events"], Path(engine))
    assert case["expected_action"] in [a["action"] for a in result["actions"]], result
    assert result.get("error") == "missing terminal", result


def test_acquire_uses_existing_reward_prompt_without_opening_reward_list(monkeypatch):
    steps = json.loads((Path(__file__).parent / "fixtures/protocol/card-rewards.json").read_text())["steps"]
    step = next(s for s in steps if s["action"][0] == "select_card_reward")
    state = step["before"]
    ref = step["action"][1]
    candidate = next(c for c in state["autospire"]["prompt"]["candidates"] if c["ref"] == ref)
    card = next(c for c in state["autospire"]["cards"] if c["ref"] == ref)

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            assert action == tuple(step["action"])
            assert revision == state["autospire"]["revision"]
            return step["after"]

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(
        [
            {"t": "header", "s": 0, "character": "IRONCLAD", "ascension": 0, "seed": "fixture"},
            {
                "t": "acquire",
                "s": 1,
                "source": "reward",
                "id": card["kind"].split(".", 1)[1],
                "option_index": candidate["index"],
            },
        ],
        Path("."),
    )
    assert result["error"] == "missing terminal"
    assert [a["action"] for a in result["actions"]] == ["select_card_reward"]


@pytest.mark.parametrize(
    "amounts, expected",
    [([11, 60], None), ([11, 11], "reward mismatch"), ([12, 60], "reward mismatch")],
)
def test_gold_reward_matches_amount_without_guessing_between_duplicates(
    monkeypatch, amounts, expected
):
    steps = json.loads((Path(__file__).parent / "fixtures/protocol/card-rewards.json").read_text())["steps"]
    state = copy.deepcopy(
        next(s["before"] for s in steps if s["before"]["decision"] == "reward_screen")
    )
    template = next(r for r in state["autospire"]["rewards"] if r["kind"] == "gold")
    state["autospire"]["rewards"] = [
        dict(template, ref=f"{i + 1:032x}", index=i, amount=amount)
        for i, amount in enumerate(amounts)
    ]
    state["autospire"]["legal_actions"] = [
        {
            "tokens": ["take_reward", reward["ref"]],
            "command": {
                "cmd": "action",
                "action": "take_reward",
                "args": {"reward_index": reward["index"]},
            },
        }
        for reward in state["autospire"]["rewards"]
    ]
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            submitted.append(action)
            return state

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(
        [
            {"t": "header", "s": 0, "character": "IRONCLAD", "ascension": 0, "seed": "fixture"},
            {"t": "resolve", "s": 1, "reward_kind": "GoldReward", "gold": 11},
        ],
        Path("."),
    )
    assert result["error"] == (expected or "missing terminal")
    assert submitted == ([] if expected else [("take_reward", f"{1:032x}")])


def test_room_entry_after_map_outcome_does_not_repeat_travel(monkeypatch):
    fixture = Path(__file__).parent / "fixtures"
    travel = json.loads((fixture / "protocol/map.json").read_text())
    steps = json.loads((fixture / "protocol/noncombat.json").read_text())["steps"]
    shop = next(s["before"] for s in steps if s["before"]["decision"] == "shop")
    from autospire.actions import ActionSpace

    space = ActionSpace.from_response(travel["before"])
    tokens, cmd = next((t, c) for t, c in space.commands.items() if t[0] == "select_map_node")
    coord = f"{cmd['args']['col']},{cmd['args']['row']}"
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return travel["before"]

        def submit(self, action, *, revision):
            submitted.append(action)
            assert action == tokens and len(submitted) == 1
            return shop

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(
        [
            {"t": "header", "s": 0, "character": "IRONCLAD", "ascension": 0, "seed": "fixture"},
            {
                "t": "outcome",
                "s": 1,
                "outcome": "chosen",
                "decision_type": "map_node",
                "option_id": coord,
            },
            {"t": "room", "s": 2, "coord": coord},
        ],
        Path("."),
    )
    assert result["error"] == "missing terminal", result
    assert submitted == [tokens]


@pytest.mark.integration
@pytest.mark.parametrize("stop", [188, 208])
def test_generated_card_preserves_hand_alignment(stop):
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    case = json.loads((Path(__file__).parent / "fixtures/replay/replay-generated-card.json").read_text())
    result, _ = _module.convert([e for e in case["events"] if e["s"] <= stop], Path(engine))
    assert any(a["sequence"] == stop and a["action"] == "play_card" for a in result["actions"]), (
        result
    )
    assert result["error"] == "missing terminal", result


@pytest.mark.parametrize(
    "corruption,expected_error",
    [
        (None, None),
        ("draw_generated", None),
        ("turn_energy", None),
        ("turn_energy_gain", None),
        ("wrong_turn_energy_gain", "unresolved turn energy mismatch"),
        ("wrong_energy", "pre-action energy mismatch"),
        ("missing_energy", "unresolved turn energy mismatch"),
        ("damage", "forged damage mismatch"),
        ("duplicate", "unmapped forged card"),
        ("draw_history", None),
        ("extra_native_draw", "unmatched native card draw"),
    ],
)
def test_generated_card_minimal_transition(monkeypatch, corruption, expected_error):
    frames = json.loads(
        (Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text()
    )["frames"]
    before, after = frames["before"], frames["after"]
    blade = next(c for c in after["autospire"]["cards"] if c["kind"] == "CARD.SOVEREIGN_BLADE")
    if corruption == "damage":
        blade["stats"]["damage"] = "999"
    elif corruption == "duplicate":
        from copy import deepcopy

        duplicate = deepcopy(blade)
        duplicate["ref"] += "-other"
        after["autospire"]["cards"].append(duplicate)
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    if corruption in ("draw_history", "extra_native_draw"):
        drawn = [{"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in hand]
        before["replay_evidence"] = {"drawn_cards": drawn, "generated_cards": []}
        after["replay_evidence"] = {
            "drawn_cards": drawn + ([drawn[0]] if corruption == "extra_native_draw" else []),
            "generated_cards": [{"ref": blade["ref"], "kind": blade["kind"]}],
        }
    events = [{"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10}]
    events.append(
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": i,
                    "id": e["kind"].split(".", 1)[1],
                    "hp": stat["hp"],
                    "max_hp": stat["max_hp"],
                }
                for i, (e, stat) in enumerate(
                    zip(before["autospire"]["enemies"], before["enemies"])
                )
            ],
        }
    )
    events += [
        {"t": "draw", "s": i + 1, "c": i, "id": c["kind"].split(".", 1)[1]}
        for i, c in enumerate(hand)
    ]
    for seq, kind in [(183, "REFINE_BLADE"), (188, "DEFEND_REGENT")]:
        i, card = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD." + kind)
        if seq == 188:
            events += [
                {"t": "generate", "s": 184, "c": 99, "id": "SOVEREIGN_BLADE"},
                {"t": "forge", "s": 185, "blades": [{"c": 99, "dmg": 18}]},
            ]
        events.append({"t": "play", "s": seq, "c": i, "id": kind, "up": card["upgrade"]})
    if corruption == "draw_generated":
        events.insert(-1, {"t": "draw", "s": 186, "c": 99, "id": "SOVEREIGN_BLADE"})
    if corruption in ("turn_energy", "wrong_energy", "missing_energy"):
        events[-1]["cost_paid"] = 1
        events[-1]["s"] = 190
        events[-1:-1] = [
            {"t": "energy", "s": 186, "energy": 0, "d": 3},
            {"t": "turn", "s": 187, "side": "player"},
        ]
        if corruption != "missing_energy":
            events.insert(
                -1,
                {
                    "t": "energy",
                    "s": 188,
                    "energy": after["energy"] - 1 + (corruption == "wrong_energy"),
                    "d": -1,
                },
            )
    if corruption in ("turn_energy_gain", "wrong_turn_energy_gain"):
        events[-1]["s"] = 190
        events[-1:-1] = [
            {"t": "energy", "s": 186, "energy": 0, "d": 3},
            {"t": "turn", "s": 187, "side": "player"},
            {
                "t": "energy",
                "s": 188,
                "energy": after["energy"] + (corruption == "wrong_turn_energy_gain"),
                "d": 1,
            },
        ]
    submitted = []
    from autospire.actions import ActionSpace

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, action, *, revision):
            raw = before if not submitted else after
            ActionSpace.from_response(raw).command(action, revision=revision)
            submitted.append(action)
            return after

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    if expected_error:
        assert result["error"] == expected_error, result
        assert len(submitted) == 1
        return
    assert len(submitted) == 2, result
    assert (
        result["checks"][
            "native_generated_instance" if corruption == "draw_history" else "generated_instance"
        ]
        == 1
    )
    if corruption == "draw_history":
        assert result["checks"]["native_drawn_instance"] == len(hand)
    assert result["checks"]["forged_damage"] >= 1


@pytest.mark.integration
def test_transformed_card_replaces_hand_instance():
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    case = json.loads((Path(__file__).parent / "fixtures/replay/replay-transformed-card.json").read_text())
    result, _ = _module.convert(case["events"], Path(engine))
    assert any(a["sequence"] == 309 and a["action"] == "play_card" for a in result["actions"]), (
        result
    )
    assert result["error"] == "missing terminal", result


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "source_kind",
        "old_survives",
        "ambiguous_new",
        "anchored_duplicate",
        "wrong_generation_ref",
        "wrong_generation_kind",
    ],
)
def test_transformation_identity_transition(monkeypatch, fault):
    from copy import deepcopy

    from autospire.actions import ActionSpace

    frames = json.loads(
        (Path(__file__).parent / "fixtures/replay/transformed-card-states.json").read_text()
    )["frames"]
    before, prompt, after = frames["before_play"], frames["before"], frames["after"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    old_id, old = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD.INJURY")
    play_id, played = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD.BEGONE")
    new = next(c for c in after["autospire"]["cards"] if c["kind"] == "CARD.MINION_STRIKE")
    if fault == "old_survives":
        after["autospire"]["cards"].append(deepcopy(old))
    if fault in (
        "ambiguous_new",
        "anchored_duplicate",
        "wrong_generation_ref",
        "wrong_generation_kind",
    ):
        clone = deepcopy(new)
        clone["ref"] += "-duplicate"
        clone["index"] = len([c for c in after["autospire"]["cards"] if c["zone"] == "hand"])
        after["autospire"]["cards"].append(clone)
        legacy_clone = deepcopy(next(c for c in after["hand"] if c["index"] == new["index"]))
        legacy_clone["index"] = clone["index"]
        after["hand"].append(legacy_clone)
        if fault != "ambiguous_new":
            after["replay_evidence"] = {
                "generated_cards": [
                    {
                        "ref": "missing" if fault == "wrong_generation_ref" else new["ref"],
                        "kind": "CARD.WRONG" if fault == "wrong_generation_kind" else new["kind"],
                    },
                    {"ref": clone["ref"], "kind": clone["kind"]},
                ]
            }
    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {"cid": i, "id": e["kind"].split(".", 1)[1], "hp": v["hp"], "max_hp": v["max_hp"]}
                for i, (e, v) in enumerate(zip(before["autospire"]["enemies"], before["enemies"]))
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "play", "s": 303, "c": play_id, "id": "BEGONE", "up": played["upgrade"]},
        {
            "t": "pick",
            "s": 304,
            "selector": "human",
            "n_picked": 1,
            "cards": [{"c": old_id, "id": "INJURY", "up": 0}],
        },
        {
            "t": "transform",
            "s": 306,
            "from_c": old_id,
            "from_id": "WRONG" if fault == "source_kind" else "INJURY",
            "to_c": 99,
            "to_id": "MINION_STRIKE",
        },
        {"t": "generate", "s": 308, "c": 99, "id": "MINION_STRIKE"},
        {"t": "play", "s": 309, "c": 99, "id": "MINION_STRIKE", "up": 1, "target_cid": 0},
    ]
    calls = []

    if fault in ("anchored_duplicate", "wrong_generation_ref", "wrong_generation_kind"):
        events.insert(-1, {"t": "generate", "s": 308, "c": 100, "id": "MINION_STRIKE"})

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, action, *, revision):
            raw = [before, prompt, after][len(calls)]
            ActionSpace.from_response(raw).command(action, revision=revision)
            calls.append(action)
            return [prompt, after, after][len(calls) - 1]

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    if fault and fault != "anchored_duplicate":
        assert len(calls) == 2
        assert result["last_sequence"] == 306, result
        assert "transform" in result["error"], result
    else:
        assert len(calls) == 3, result
        assert result["checks"]["transformed_instance"] == 1
        assert result["error"] == "missing terminal"


def test_flush_uses_complete_retained_boundary():
    # Turn-end-effect cards can already have left hand before ordinary flushing.
    assert (
        _module.retained_hand({"flushed_c": [], "retained_c": []}, [82, 84], {82: "a", 84: "b"})
        == []
    )
    assert _module.retained_hand(
        {"flushed_c": [82], "retained_c": [84]}, [82, 84], {82: "a", 84: "b"}
    ) == [84]


@pytest.mark.parametrize(
    "event",
    [
        {"flushed_c": [], "retained_c": [84, 84]},
        {"flushed_c": [], "retained_c": [999]},
        {"flushed_c": [84], "retained_c": [84]},
        {"flushed_c": [], "retained_c": [True]},
        {"flushed_c": []},
    ],
)
def test_flush_rejects_invalid_boundary(event):
    with pytest.raises(ValueError, match="flush"):
        _module.retained_hand(event, [82, 84], {82: "a", 84: "b"})


@pytest.mark.integration
@pytest.mark.parametrize("missing_draw", [False, True])
def test_turn_end_effect_cards_do_not_survive_flush(missing_draw):
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    case = json.loads((Path(__file__).parent / "fixtures/replay/replay-flush-boundary.json").read_text())
    events = [e for e in case["events"] if not (missing_draw and e["s"] == 517)]
    result, _ = _module.convert(events, Path(engine))
    if missing_draw:
        assert result["error"] == "post-flush hand mismatch", result
        assert result["last_sequence"] == 520
        return
    assert any(a["sequence"] == 520 and a["action"] == "play_card" for a in result["actions"]), (
        result
    )
    assert result["error"] == "missing terminal", result


@pytest.mark.parametrize("missing_generation", [False, True])
@pytest.mark.parametrize("next_input", ["play", "end_turn"])
def test_post_flush_waits_for_recorded_turn_start_generation(
    monkeypatch, missing_generation, next_input
):
    frames = json.loads(
        (Path(__file__).parent / "fixtures/replay/generated-card-states.json").read_text()
    )["frames"]
    before, after = frames["before"], frames["after"]
    known = {c["ref"] for c in before["autospire"]["cards"]}
    generated = next(c for c in after["autospire"]["cards"] if c["ref"] not in known)
    assert generated["zone"] == "hand"
    before["replay_evidence"] = {"generated_cards": []}
    after["replay_evidence"] = {
        "generated_cards": [{"ref": generated["ref"], "kind": generated["kind"]}]
    }
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    identifiers = {c["ref"]: i for i, c in enumerate(hand)}
    redrawn = [
        c for c in after["autospire"]["cards"] if c["zone"] == "hand" and c["ref"] in identifiers
    ]
    card = next(c for c in redrawn if c["kind"] == "CARD.DEFEND_REGENT")
    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 10},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": 0,
                    "id": before["autospire"]["enemies"][0]["kind"].split(".", 1)[1],
                    "hp": before["enemies"][0]["hp"],
                    "max_hp": before["enemies"][0]["max_hp"],
                }
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "flush", "s": 10, "flushed_c": list(identifiers.values()), "retained_c": []},
        {"t": "end_turn", "s": 11, "side": "player"},
        {"t": "energy", "s": 12, "energy": after["energy"]},
        *[
            {
                "t": "draw",
                "s": 13 + i,
                "c": identifiers[c["ref"]],
                "id": c["kind"].split(".", 1)[1],
            }
            for i, c in enumerate(redrawn)
        ],
        {"t": "turn", "s": 20, "side": "player"},
    ]
    if not missing_generation:
        events.append(
            {"t": "generate", "s": 21, "c": 100, "id": generated["kind"].split(".", 1)[1]}
        )
    if next_input == "play":
        events.append(
            {"t": "play", "s": 22, "c": identifiers[card["ref"]], "id": "DEFEND_REGENT", "up": 0}
        )
    else:
        events += [
            {
                "t": "flush",
                "s": 22,
                "flushed_c": [identifiers[c["ref"]] for c in redrawn] + [100],
                "retained_c": [],
            },
            {"t": "end_turn", "s": 23, "side": "player"},
        ]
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

        def submit(self, action, *, revision):
            submitted.append(action)
            return after

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path("."))
    assert result["error"] == (
        "post-flush hand mismatch" if missing_generation else "missing terminal"
    ), result
    assert len(submitted) == (1 if missing_generation else 2)


@pytest.mark.parametrize(
    "middle, expected",
    [
        ({"t": "intent", "at": "turn_end"}, 4),
        ({"t": "upgrade", "c": 1, "id": "I_AM_INVINCIBLE"}, 4),
        ({"t": "deck", "cards": []}, 4),
        ({"t": "intent", "at": "turn_start"}, None),
        ({"t": "play", "auto": False}, None),
        ({"t": "potion_start"}, None),
        ({"t": "turn", "side": "player"}, None),
        ({"t": "combat_end"}, None),
        ({"t": "play", "auto": True}, 4),
    ],
)
def test_auto_play_boundary_preserves_intervening_inputs(middle, expected):
    events = [
        {"t": "play", "auto": True, "s": 1},
        {"t": "block", "s": 2},
        {**middle, "s": 3},
        {"t": "end_turn", "side": "player", "s": 4},
    ]
    assert _module.auto_play_turn_end(events, 0) == expected
    events[-1]["side"] = "enemy"
    assert _module.auto_play_turn_end(events, 0) is None


@pytest.mark.integration
@pytest.mark.parametrize("count", [2, 1])
def test_cook_starts_before_its_deck_selection(monkeypatch, count):
    from autospire.engine import EngineClient

    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "cook-selection"})
        client.request({"cmd": "autospire_debug_obtain_relic", "relic": "MEAT_CLEAVER"})
        state = client.request({"cmd": "enter_room", "type": "rest_site"})
        deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
        options = [
            {
                "option_index": i,
                "option_id": c["kind"].split(".", 1)[1],
                "instance_id": i,
                "up": c["upgrade"],
                "presented": True,
                "selectable": True,
            }
            for i, c in enumerate(deck)
        ]
        submitted = []

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                submitted.append(action)
                return client.submit(action, revision=revision)

        monkeypatch.setattr(_module, "EngineClient", ReplayClient)
        result, _ = _module.convert(
            [
                {"t": "header", "s": 0, "seed": "fixture", "character": "IRONCLAD", "ascension": 0},
                {"t": "decision", "s": 1, "decision_id": 1, "decision_type": "rest"},
                {
                    "t": "decision",
                    "s": 2,
                    "decision_id": 2,
                    "decision_type": "deck_select_remove",
                    "n_presented": len(deck),
                    "n_selectable": len(deck),
                    "min_select": count,
                    "max_select": count,
                    "options": options,
                },
                {
                    "t": "pick",
                    "s": 3,
                    "decision_id": 2,
                    "decision_type": "deck_select_remove",
                    "selector": "human",
                    "n_picked": count,
                    "cards": [
                        {"option_index": i, "c": i, "id": options[i]["option_id"], "up": 0}
                        for i in range(count)
                    ],
                },
                {"t": "rest", "s": 4, "decision_id": 1, "option": "cook"},
            ],
            Path(engine),
        )
        if count == 1:
            assert result["error"] == "missing rest removal action", result
            assert submitted == []
        else:
            assert result["error"] == "missing terminal", result
            assert [a[0] for a in submitted] == ["choose_option", "select_cards"]
            assert client.current["player"]["max_hp"] == 85
            assert client.current["player"]["deck_size"] == len(deck) - 2


@pytest.mark.integration
@pytest.mark.parametrize("wrong_destination", [False, True])
def test_native_play_returning_to_hand_preserves_instance(monkeypatch, wrong_destination):
    from autospire.actions import ActionSpace
    from autospire.engine import EngineClient

    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Regent",
                "seed": "return-to-hand",
                "replay_evidence": True,
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "deck": ["PARTICLE_WALL"] + ["DEFEND_REGENT"] * 4,
                "potions": ["STAR_POTION"],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
        )
        hand = [c for c in state["autospire"]["cards"] if c["zone"] == "hand"]
        initial = state["replay_evidence"]["opening_enemies"][0]
        events = [
            {"t": "header", "s": 0, "seed": "fixture", "character": "REGENT", "ascension": 0},
            {
                "t": "combat_start",
                "s": 1,
                "enemies": [
                    {
                        "cid": 0,
                        "id": initial["kind"].split(".", 1)[1],
                        "hp": initial["hp"],
                        "max_hp": initial["max_hp"],
                    }
                ],
            },
            *[
                {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
                for i, c in enumerate(hand)
            ],
            {"t": "energy", "s": 8, "energy": state["energy"]},
            {"t": "turn", "s": 9, "side": "player"},
        ]
        for seq, kind in [(10, "PARTICLE_WALL"), (11, "PARTICLE_WALL"), (12, "DEFEND_REGENT")]:
            cid, card = next((i, c) for i, c in enumerate(hand) if c["kind"] == "CARD." + kind)
            events.append(
                {
                    "t": "play",
                    "s": seq,
                    "c": cid,
                    "id": kind,
                    "up": card["upgrade"],
                    "result_pile": "hand" if seq < 12 and not wrong_destination else "discard",
                }
            )
        submitted = []

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                submitted.append(action)
                response = client.submit(action, revision=revision)
                if len(submitted) == 1:
                    assert any(
                        c["ref"] == action[1] and c["zone"] == "hand"
                        for c in response["autospire"]["cards"]
                    )
                return response

        monkeypatch.setattr(_module, "EngineClient", ReplayClient)
        result, _ = _module.convert(events, Path(engine))
        assert result["error"] == (
            "native play destination mismatch" if wrong_destination else "missing terminal"
        ), result
        assert len(submitted) == (1 if wrong_destination else 3)


@pytest.mark.integration
@pytest.mark.parametrize("fault", [None, "missing_damage", "wrong_opening_hp"])
def test_opening_damage_is_checked_at_recorded_boundaries(monkeypatch, fault):
    from autospire.actions import ActionSpace
    from autospire.engine import EngineClient

    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "opening-mercury",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "autospire_debug_obtain_relic", "relic": "MERCURY_HOURGLASS"})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "TWO_TAILED_RATS_NORMAL"}
        )
        initial = state["replay_evidence"]["opening_enemies"]
        for old, now in zip(initial, state["enemies"]):
            assert old["hp"] == now["hp"] + 3
            assert old["max_hp"] == now["max_hp"]
        drawn = state["replay_evidence"]["drawn_cards"]
        space = ActionSpace.from_response(state)
        action = next(p for p in space.commands if p[0] == "play_card")
        card = next(c for c in state["autospire"]["cards"] if c["ref"] == action[1])
        cid = next(i for i, c in enumerate(drawn) if c["ref"] == action[1])
        play = {
            "t": "play",
            "s": 30,
            "c": cid,
            "id": card["kind"].split(".", 1)[1],
            "up": card["upgrade"],
        }
        if len(action) == 3:
            play["target_cid"] = next(i for i, c in enumerate(initial) if c["ref"] == action[2])
        events = [
            {"t": "header", "s": 0, "seed": "fixture", "character": "IRONCLAD", "ascension": 0},
            {
                "t": "combat_start",
                "s": 1,
                "enemies": [
                    {
                        "cid": i,
                        "id": c["kind"].split(".", 1)[1],
                        "hp": c["hp"] + (1 if fault == "wrong_opening_hp" else 0),
                        "max_hp": c["max_hp"],
                    }
                    for i, c in enumerate(initial)
                ],
            },
            *[
                {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
                for i, c in enumerate(drawn)
            ],
            {"t": "energy", "s": 20, "energy": state["energy"]},
            {"t": "turn", "s": 21, "side": "player"},
        ]
        if fault != "missing_damage":
            events += [
                {"t": "hit", "s": 22 + i, "dst_cid": i, "dmg": 3} for i in range(len(initial))
            ]
        events.append(play)
        submitted = []

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                submitted.append(action)
                return client.submit(action, revision=revision)

        monkeypatch.setattr(_module, "EngineClient", ReplayClient)
        result, _ = _module.convert(events, Path(engine))
        if fault == "wrong_opening_hp":
            assert result["error"] == "initial enemy mismatch", result
            assert submitted == []
        elif fault == "missing_damage":
            assert result["error"].startswith("enemy HP mismatch"), result
            assert submitted == []
        else:
            assert result["error"] == "missing terminal", result
            assert len(submitted) == 1
            assert result["checks"]["initial_enemy"] == len(initial)


@pytest.mark.integration
def test_draw_and_generation_evidence_survives_victory():
    from autospire.actions import ActionSpace
    from autospire.engine import EngineClient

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


@pytest.mark.integration
@pytest.mark.parametrize("omit_shuffle", [False, True])
def test_reboot_shuffle_removes_old_hand_before_recorded_redraw(monkeypatch, omit_shuffle):
    from autospire.actions import ActionSpace
    from autospire.engine import EngineClient

    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine:
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(engine), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Defect",
                "seed": "reboot-hand",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "deck": ["REBOOT"] + ["DEFEND_DEFECT"] * 6})
        client.request({"cmd": "autospire_debug_obtain_relic", "relic": "BAG_OF_PREPARATION"})
        before = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
        assert len(hand) == 7
        identities = {c["ref"]: i for i, c in enumerate(hand)}
        reboot = next(c for c in hand if c["kind"] == "CARD.REBOOT")
        after = client.submit(
            ("play_card", reboot["ref"]), revision=ActionSpace.from_response(before).revision
        )
        draws = after["replay_evidence"]["drawn_cards"][len(hand) :]
        assert len(draws) == 4
        shuffled = [identities[c["ref"]] for c in draws] + [
            identities[c["ref"]] for c in after["autospire"]["cards"] if c["zone"] == "draw"
        ]
        next_card = next(c for c in after["autospire"]["cards"] if c["zone"] == "hand")
        final = client.submit(
            ("play_card", next_card["ref"]), revision=ActionSpace.from_response(after).revision
        )
    enemy = before["replay_evidence"]["opening_enemies"][0]
    events = [
        {"t": "header", "s": 0, "seed": "fixture", "character": "DEFECT", "ascension": 0},
        {
            "t": "combat_start",
            "s": 1,
            "enemies": [
                {
                    "cid": 0,
                    "id": enemy["kind"].split(".", 1)[1],
                    "hp": enemy["hp"],
                    "max_hp": enemy["max_hp"],
                }
            ],
        },
        *[
            {"t": "draw", "s": i + 2, "c": i, "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "energy", "s": 10, "energy": before["energy"]},
        {"t": "turn", "s": 11, "side": "player"},
        {
            "t": "play",
            "s": 12,
            "c": identities[reboot["ref"]],
            "id": "REBOOT",
            "up": 0,
            "cost_paid": 0,
            "result_pile": "exhaust",
        },
        *(
            []
            if omit_shuffle
            else [{"t": "shuffle", "s": 13, "n_draw": len(shuffled), "order_c": shuffled}]
        ),
        *[
            {"t": "draw", "s": 14 + i, "c": identities[c["ref"]], "id": c["kind"].split(".", 1)[1]}
            for i, c in enumerate(draws)
        ],
        {"t": "play", "s": 20, "c": identities[next_card["ref"]], "id": "DEFEND_DEFECT", "up": 0},
    ]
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

        def submit(self, action, *, revision):
            submitted.append(action)
            return [after, final][len(submitted) - 1]

    monkeypatch.setattr(_module, "EngineClient", Client)
    result, _ = _module.convert(events, Path(engine))
    assert result["error"] == (
        "pre-action hand mismatch" if omit_shuffle else "missing terminal"
    ), result
    assert len(submitted) == (1 if omit_shuffle else 2)


@pytest.mark.parametrize("fault", [None, "disabled", "different_stats", "other_kind", "same_ref"])
def test_duplicate_weak_rewards_require_matching_native_properties(fault):
    choices = [
        {
            "ref": "first",
            "index": 0,
            "kind": "potion",
            "model_id": "POTION.WEAK_POTION",
            "enabled": True,
            "amount": None,
        },
        {
            "ref": "second",
            "index": 1,
            "kind": "potion",
            "model_id": "POTION.WEAK_POTION",
            "enabled": True,
            "amount": None,
        },
    ]
    if fault == "disabled":
        choices[1]["enabled"] = False
    elif fault == "different_stats":
        choices[1]["amount"] = 5
    elif fault == "other_kind":
        for choice in choices:
            choice["model_id"] = "POTION.FIRE_POTION"
    elif fault == "same_ref":
        choices[1]["ref"] = choices[0]["ref"]
    assert _module.equivalent_potion_choices(choices, "take_reward") is (fault is None)


def restarted_combat_fixture():
    header = {
        "t": "header",
        "s": 0,
        "floor": 0,
        "act": 1,
        "seed": "restart-fixture",
        "character": "IRONCLAD",
        "ascension": 0,
        "build_id_full": "v0.111.0+41cef1ea",
        "starting_deck": [{"c": 1, "id": "STRIKE_IRONCLAD", "up": 0}],
        "starting_relics": ["BURNING_BLOOD"],
        "potions": [],
    }
    room = {
        "t": "room",
        "s": 2,
        "act": 1,
        "floor": 2,
        "depth": 1,
        "kind": "combat",
        "room_type": "monster",
        "coord": "3,1",
        "id": "SLUDGE_SPINNER_WEAK",
    }
    combat = {
        "t": "combat_start",
        "s": 3,
        "act": 1,
        "floor": 2,
        "combat_id": "1.2:SLUDGE_SPINNER_WEAK",
        "rng_state": {"shuffle": 10},
        "enemies": [{"cid": 3, "id": "SLUDGE_SPINNER", "hp": 39, "max_hp": 39}],
    }
    return [
        header,
        {"t": "deck", "s": 1, "act": 1, "floor": 0, "cards": header["starting_deck"]},
        room,
        combat,
        {"t": "end", "s": 4, "is_game_over": False, "terminal_reason": "left_run"},
        {
            **header,
            "s": 5,
            "floor": 2,
            "starting_deck": [{"c": 11, "id": "STRIKE_IRONCLAD", "up": 0}],
        },
        {
            "t": "resume",
            "s": 6,
            "act": 1,
            "floor": 2,
            "combat_id": combat["combat_id"],
            "hp": 50,
            "gold": 99,
            "deck_size": 1,
        },
        {"t": "remap", "s": 7, "exact": True, "cards": [{"from": 1, "to": 11}]},
        {
            "t": "deck",
            "s": 8,
            "act": 1,
            "floor": 2,
            "cards": [{"c": 11, "id": "STRIKE_IRONCLAD", "up": 0}],
        },
        {**room, "s": 9},
        {**combat, "s": 10},
    ]


@pytest.mark.parametrize("fault", [None, "seed", "remap", "rng", "deck", "room"])
def test_restart_requires_matching_recorded_checkpoint(fault):
    events = restarted_combat_fixture()
    if fault == "seed":
        events[5]["seed"] = "different"
    elif fault == "inexact":
        events[7]["exact"] = False
    elif fault == "remap":
        events[7]["cards"] = [{"from": 2, "to": 11}]
    elif fault == "rng":
        events[10]["rng_state"] = {"shuffle": 11}
    elif fault == "deck":
        events[5]["starting_deck"][0]["up"] = 1
    elif fault == "room":
        events[9]["coord"] = "4,1"
    if fault:
        with pytest.raises(ValueError, match="restart"):
            _module.replay_restarts(events)
    else:
        branches, canonical = _module.replay_restarts(events)
        assert len(branches) == 1
        assert branches[0][0][-1]["s"] == 4
        assert [e["s"] for e in canonical] == [0, 1, 6, 8, 9, 10]
        assert canonical[2]["t"] == "replay_resume"


def test_restart_does_not_hide_a_failed_abandoned_attempt(monkeypatch):
    def fail(logs, engine):
        return {
            "success": False,
            "last_sequence": 3,
            "error": "initial enemy mismatch",
            "actions": [],
            "samples": 0,
            "checks": {},
        }, []

    monkeypatch.setattr(_module, "_convert_segment", fail)
    result, _ = _module.convert(restarted_combat_fixture(), Path("."))
    assert result["error"] == "initial enemy mismatch"
    assert result["restart_error"] == "abandoned attempt failed validation"


def test_repeated_restart_uses_previous_loaded_card_identities():
    events = restarted_combat_fixture()
    events += [
        {"t": "end", "s": 11, "is_game_over": False, "terminal_reason": "left_run"},
        {**events[5], "s": 12, "starting_deck": [{"c": 21, "id": "STRIKE_IRONCLAD", "up": 0}]},
        {**events[6], "s": 13},
        {"t": "remap", "s": 14, "exact": True, "cards": [{"from": 11, "to": 21}]},
        {**events[8], "s": 15, "cards": [{"c": 21, "id": "STRIKE_IRONCLAD", "up": 0}]},
        {**events[9], "s": 16},
        {**events[10], "s": 17},
    ]
    branches, canonical = _module.replay_restarts(events)
    assert len(branches) == 2
    assert [e["s"] for e in canonical] == [0, 1, 13, 15, 16, 17]


def test_completed_neow_reload_preserves_the_original_event_choice():
    events = restarted_combat_fixture()
    events[2].update(kind="event", room_type="event", id="NEOW")
    events[3] = {"t": "event_proceed", "s": 3, "act": 1, "floor": 2, "event_id": "NEOW"}
    events[9] = {**events[2], "s": 9}
    events[10] = {**events[3], "s": 10}
    events[6].pop("combat_id")
    branches, canonical = _module.replay_restarts(events)
    assert [e["s"] for e in canonical] == [0, 1, 2, 3, 6, 8, 9, 10]
    assert branches[0][1]["mode"] == "continue_finished_event"
    assert branches[0][1]["discard_from_sequence"] == 4


@pytest.mark.parametrize("command", ["heal", "win"])
def test_console_excludes_entire_source_before_engine_start(monkeypatch, command):
    def forbidden(*args, **kwargs):
        pytest.fail("excluded source must not start the engine")

    monkeypatch.setattr(_module, "EngineClient", forbidden)
    result, samples = _module.convert(
        [
            {"t": "header", "s": 0, "floor": 0},
            {"t": "combat_end", "s": 1, "result": "win"},
            {"t": "console", "s": 2, "cmd": command},
        ],
        Path("unused"),
    )
    assert result["error"] == "excluded_console_commands"
    assert result["excluded"] and result["samples"] == 0 and samples == []


@pytest.mark.parametrize(
    "events",
    [
        [{"t": "header", "s": 0, "floor": 2}],
        [{"t": "header", "s": 0}, {"t": "resume", "s": 1}],
    ],
)
def test_missing_run_start_excludes_entire_source(events):
    result, samples = _module.convert(events, Path("unused"))
    assert result["error"] == "excluded_missing_run_start"
    assert result["samples"] == 0 and samples == []


def in_process_fixture():
    events = restarted_combat_fixture()
    return events[:4] + [
        {**events[7], "s": 4, "in_process": True, "act": 1, "floor": 2},
        {**events[8], "s": 5},
        {**events[9], "s": 6},
        {**events[10], "s": 7, "combat_id": events[10]["combat_id"] + "#1"},
    ]


@pytest.mark.parametrize("fault", [None, "rng", "deck", "enemy", "room", "attempt"])
def test_in_process_checkpoint_validation(fault):
    events = in_process_fixture()
    if fault == "rng":
        events[-1]["rng_state"] = {"shuffle": 11}
    elif fault == "deck":
        events[5]["cards"][0]["up"] = 1
    elif fault == "enemy":
        events[-1]["enemies"] = [{"cid": 5, "id": "OTHER", "hp": 39, "max_hp": 39}]
    elif fault == "inexact":
        events[4]["exact"] = False
    elif fault == "room":
        events[6]["coord"] = "4,1"
    elif fault == "attempt":
        events[-1]["combat_id"] = "another#1"
    if fault:
        with pytest.raises(ValueError, match="restart"):
            _module.replay_restarts(events)
    else:
        branches, canonical = _module.replay_restarts(events)
        assert branches[0][0][-1]["t"] == "replay_pause"
        assert [e["s"] for e in canonical] == [0, 1, 5, 6, 7]


def test_in_process_abandoned_attempt_failure_is_not_hidden(monkeypatch):
    def failed(*args):
        return {
            "success": False,
            "error": "player HP mismatch",
            "last_sequence": 3,
            "actions": [],
            "samples": 0,
        }, []

    monkeypatch.setattr(_module, "_convert_segment", failed)
    result, _ = _module.convert(in_process_fixture(), Path("unused"))
    assert result["restart_error"] == "abandoned attempt failed validation"


def test_repeated_in_process_reloads_remap_loaded_instances():
    events = in_process_fixture()
    events += [
        {**events[4], "s": 8, "cards": [{"from": 11, "to": 21}]},
        {**events[5], "s": 9, "cards": [{"c": 21, "id": "STRIKE_IRONCLAD", "up": 0}]},
        {**events[6], "s": 10},
        {**events[7], "s": 11, "combat_id": "1.2:SLUDGE_SPINNER_WEAK#2"},
    ]
    branches, canonical = _module.replay_restarts(events)
    assert len(branches) == 2
    assert [e["s"] for e in canonical] == [0, 1, 9, 10, 11]
    assert branches[1][0][-1]["s"] == 8


def test_later_unsupported_reload_preserves_validated_branch(monkeypatch):
    events = in_process_fixture()
    events.append({**events[4], "s": 8, "exact": False})
    events.append({"t": "deck", "s": 9, "cards": []})
    calls = []

    def segment(logs, engine):
        calls.append([e["s"] for e in logs])
        return {
            "success": False,
            "last_sequence": logs[-1]["s"],
            "actions": [],
            "error": "validated reload boundary"
            if logs[-1]["t"] == "replay_pause"
            else "unsupported reload/gap",
        }, []

    monkeypatch.setattr(_module, "_convert_segment", segment)
    result, _ = _module.convert(events, Path("unused"))
    assert calls == [[0, 1, 2, 3, 4], [0, 1, 5, 6, 7, 8, 9]]
    assert result["last_sequence"] == 9
    assert len(result["restarts"]) == 1
    assert "restart" in result["restart_error"]


@pytest.mark.parametrize(
    "fault", [None, "order", "upgrade", "enchantment", "conflict", "duplicate"]
)
def test_inexact_mapping_uses_only_saved_order_and_full_metadata(fault):
    previous = [{"c": 1, "id": "STRIKE", "up": 0}, {"c": 2, "id": "DEFEND", "up": 0}]
    deck = [{**c, "c": c["c"] + 10} for c in previous]
    remap = {"exact": False, "cards": [{"from": 99, "to": 98}]}
    if fault == "order":
        deck.reverse()
    elif fault == "upgrade":
        deck[0]["up"] = 1
    elif fault == "enchantment":
        deck[0]["enchantment"] = "VIGOROUS"
    elif fault == "conflict":
        remap["cards"] = [{"from": 1, "to": 12}]
    elif fault == "duplicate":
        deck[1]["c"] = 11
    if fault:
        with pytest.raises(ValueError, match="restart"):
            _module.checkpoint_card_mapping(previous, deck, remap)
    else:
        # The rolled-back acquisition (99) isn't part of the saved deck.
        assert _module.checkpoint_card_mapping(previous, deck, remap) == {1: 11, 2: 12}


@pytest.mark.parametrize("in_process", [False, True])
def test_checkpoint_order_recovers_inexact_recording(in_process):
    events = in_process_fixture() if in_process else restarted_combat_fixture()
    remap = next(e for e in events if e["t"] == "remap")
    remap.update(exact=False, cards=[])
    branches, _ = _module.replay_restarts(events)
    assert branches[0][1]["mapping_origin"] == "checkpoint_order"
    assert branches[0][1]["card_mapping"] == {1: 11}


@pytest.mark.parametrize("fault", [None, "options", "finished", "crystal"])
def test_event_checkpoint_rewind_requires_same_unfinished_event(fault):
    events = in_process_fixture()
    for i in [2, 6]:
        events[i].update(kind="event", room_type="event", id="WOOD_CARVINGS")
    for i in [3, 7]:
        events[i] = {
            "t": "decision",
            "s": events[i]["s"],
            "event_id": "WOOD_CARVINGS",
            "decision_type": "event",
            "options": [{"option_id": "SNAKE", "selectable": True}],
        }
    if fault == "options":
        events[7]["options"] = [{"option_id": "OTHER", "selectable": True}]
    elif fault == "finished":
        events.insert(4, {"t": "event_proceed", "s": 3.5})
    elif fault == "crystal":
        events[2]["id"] = events[6]["id"] = "CRYSTAL_SPHERE"
    if fault:
        with pytest.raises(ValueError, match="restart"):
            _module.replay_restarts(events)
    else:
        branches, _ = _module.replay_restarts(events)
        assert branches[0][1]["mode"] == "in_process_event"


@pytest.mark.parametrize("matches_old_prompt", [True, False])
def test_event_reload_only_tolerates_late_decline_from_old_prompt(matches_old_prompt):
    events = in_process_fixture()
    for i in [2, 6]:
        events[i].update(kind="event", room_type="event", id="WOOD_CARVINGS")
    for i in [3, 7]:
        events[i] = {
            "t": "decision",
            "s": events[i]["s"],
            "event_id": "WOOD_CARVINGS",
            "decision_type": "event",
            "options": [{"option_id": "SNAKE"}],
        }
    old_prompt = {
        "t": "decision",
        "s": 3.5,
        "decision_id": 99,
        "decision_type": "deck_select_enchant",
    }
    late = {
        "t": "outcome",
        "s": 5.5,
        "decision_id": 99 if matches_old_prompt else 100,
        "decision_type": "deck_select_enchant",
        "outcome": "decline",
        "n_selected": 0,
        "selected_option_indices": [],
    }
    events = events[:4] + [old_prompt] + events[4:6] + [late] + events[6:]
    if matches_old_prompt:
        branches, _ = _module.replay_restarts(events)
        assert len(branches) == 1
    else:
        with pytest.raises(ValueError, match="room"):
            _module.replay_restarts(events)


def test_inferred_profile_requires_source_binding():
    assert _module.replay_profile({"sha256": "a"}) == {"unlock_profile": "all", "origin": "default"}
    row = {
        "sha256": "a",
        "replay_profile": {
            "unlock_profile": "ironclad3_locked",
            "origin": "inferred",
            "source_sha256": "b",
        },
    }
    with pytest.raises(ValueError, match="source hash"):
        _module.replay_profile(row)
    row["replay_profile"]["source_sha256"] = "a"
    assert _module.replay_profile(row)["unlock_profile"] == "ironclad3_locked"
    row["replay_profile"]["unlock_profile"] = "typo"
    with pytest.raises(ValueError, match="Unsupported"):
        _module.replay_profile(row)


def test_profile_is_forwarded_to_every_reload_branch(monkeypatch):
    profiles = []

    def segment(logs, engine, *, unlock_profile):
        profiles.append(unlock_profile)
        return {
            "success": False,
            "error": "not terminal",
            "last_sequence": logs[-1]["s"],
            "actions": [],
            "samples": 0,
        }, []

    monkeypatch.setattr(_module, "_convert_segment", segment)
    _module.convert(restarted_combat_fixture(), Path("unused"), unlock_profile="ironclad3_locked")
    assert profiles == ["ironclad3_locked", "ironclad3_locked"]
