"""Real native continuations behind failed reward and bundle replay prefixes."""

import copy
import importlib.util
import json
import os
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "recovery_converter", ROOT / "scripts/replays/convert_replays.py"
)
assert SPEC is not None and SPEC.loader is not None
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)
CASES = json.loads((ROOT / "tests/fixtures/replay/replay-reward-prefixes.json").read_text())


@pytest.fixture
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned local engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


@pytest.mark.integration
@pytest.mark.parametrize("name", ["nested_relic", "bundle"])
def test_reward_prefix_reaches_map_with_native_selection_evidence(engine, name):
    result, samples = converter.convert(CASES[name]["events"], engine)
    assert result["error"] == "missing terminal", result
    assert result["actions"][-1]["next_phase"] == "combat_play"
    assert result["checks"]["native_selection"] >= 1
    assert samples == []  # The fixture ends before any verified combat.


@pytest.mark.integration
def test_wrong_bundle_card_is_rejected(engine):
    events = copy.deepcopy(CASES["bundle"]["events"])
    next(e for e in events if e["t"] == "pick")["cards"][0]["id"] = "STRIKE_IRONCLAD"
    result, samples = converter.convert(events, engine)
    assert result["error"] == "bundle selection mismatch", result
    assert samples == []


def submit(client, state, action, **args):
    space = ActionSpace.from_response(state)
    prefix = space.tokens(
        {"cmd": "action", "action": action, "args": args}, revision=space.revision
    )
    return client.submit(prefix, revision=space.revision)


@pytest.mark.integration
@pytest.mark.parametrize(
    "event,option",
    [("PUNCH_OFF", "NAB"), ("AMALGAMATOR", "COMBINE_STRIKES"), ("AMALGAMATOR", "COMBINE_DEFENDS")],
)
def test_event_screen_shake_preserves_native_effects(engine, event, option):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "recovery-effects"})
        state = client.request({"cmd": "enter_room", "type": "event", "event": event})
        choice = next(c for c in state["autospire"]["choices"] if c["kind"].endswith("." + option))
        before = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
        state = submit(client, state, "choose_option", option_index=choice["index"])
        if event == "AMALGAMATOR":
            space = ActionSpace.from_response(state)
            assert space.selection is not None
            indices = sorted(space.selection.candidates.values())[:2]
            state = submit(client, state, "select_cards", indices=",".join(map(str, indices)))
            deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
            assert len(deck) == len(before) - 1
            expected = (
                "CARD.ULTIMATE_STRIKE" if option == "COMBINE_STRIKES" else "CARD.ULTIMATE_DEFEND"
            )
            assert any(c["kind"] == expected for c in deck)
            assert state["decision"] == "map_select"
        else:
            assert state["decision"] == "reward_screen"
            assert any(c["kind"] == "CARD.INJURY" for c in state["autospire"]["cards"])
            assert any(r["kind"] == "relic" for r in state["autospire"]["rewards"])
        ObservationAdapter(game_build="24724944", ascension=0).encode(state)


@pytest.mark.integration
def test_native_card_removal_reward_encodes_and_removes_selected_instance(engine):
    from autospire.tensors import Vocabulary, collate

    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "removal-reward"})
        client.request(
            {
                "cmd": "set_player",
                "hp": 1000,
                "max_hp": 1000,
                "deck": ["FORBIDDEN_GRIMOIRE", *(["WHIRLWIND"] * 4)],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "TURRET_OPERATOR_WEAK"}
        )
        for _ in range(10):
            if state["decision"] == "reward_screen":
                break
            state = client.request({"cmd": "set_player", "potions": ["ENERGY_POTION"] * 3})
            for _ in range(3):
                space = ActionSpace.from_response(state)
                state = client.submit(
                    next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
                )
            space = ActionSpace.from_response(state)
            grimoire = next(
                (
                    c
                    for c in state["autospire"]["cards"]
                    if c["zone"] == "hand" and c["kind"] == "CARD.FORBIDDEN_GRIMOIRE"
                ),
                None,
            )
            if grimoire is not None:
                state = client.submit(("play_card", grimoire["ref"]), revision=space.revision)
                space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
            )
            if state["decision"] == "combat_play":
                state = client.submit(
                    ("end_turn",), revision=ActionSpace.from_response(state).revision
                )
        assert state["decision"] == "reward_screen"
        reward = next(r for r in state["autospire"]["rewards"] if r["kind"] == "card_removal")
        obs = ObservationAdapter(game_build="24724944", ascension=0).encode(state)
        assert any(
            e.entity_type == "reward" and e.categories["kind"] == "card_removal"
            for e in obs.entities
        )
        vocabulary = Vocabulary.from_observations([obs])
        assert "card_removal" in vocabulary.categories["reward:kind"]
        collate([obs], vocabulary)
        state = submit(client, state, "take_reward", reward_index=reward["index"])
        space = ActionSpace.from_response(state)
        assert space.selection is not None
        selected, index = next(iter(space.selection.candidates.items()))
        before = len([c for c in state["autospire"]["cards"] if c["zone"] == "deck"])
        state = submit(client, state, "select_cards", indices=str(index))
        deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
        assert len(deck) == before - 1
        assert all(c["ref"] != selected for c in deck)
        assert all(r["ref"] != reward["ref"] for r in state["autospire"].get("rewards", []))


@pytest.mark.parametrize("fault", ["wrong_decision", "wrong_relic", "room_boundary", "missing"])
def test_reward_completion_cannot_cross_unrelated_input(fault):
    events = [
        {"t": "decision", "s": 0},
        {"t": "resolve", "s": 1, "reward_kind": "RelicReward", "decision_id": 7, "id": "NEW_LEAF"},
    ]
    assert converter.reward_completion(events, 0, "RelicReward", 7, "NEW_LEAF") == 1
    if fault == "wrong_decision":
        events[1]["decision_id"] = 8
    elif fault == "wrong_relic":
        events[1]["id"] = "SCROLL_BOXES"
    elif fault == "room_boundary":
        events.insert(1, {"t": "room_exit", "s": 0})
    else:
        events.pop()
    assert converter.reward_completion(events, 0, "RelicReward", 7, "NEW_LEAF") is None


@pytest.mark.integration
def test_burst_survivor_preserves_second_discard_selection(engine):
    """Resolving the first choice must not erase the inline continuation's next choice."""
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Silent", "seed": "rl-train-42-1091"})
        client.request({
            "cmd": "set_player", "hp": 1000, "max_hp": 1000,
            "deck": ["BURST", "SURVIVOR", "STRIKE_SILENT", "DEFEND_SILENT", "INJURY"],
        })
        state = client.request({
            "cmd": "enter_room", "type": "combat", "encounter": "FUZZY_WURM_CRAWLER_WEAK",
        })
        for kind in ("BURST", "SURVIVOR"):
            card = next(c for c in state["autospire"]["cards"]
                        if c["zone"] == "hand" and c["kind"] == "CARD." + kind)
            state = submit(client, state, "play_card", card_index=card["index"])
        assert state["decision"] == "card_select"
        for kind in ("INJURY", "DEFEND_SILENT"):
            space = ActionSpace.from_response(state)
            assert space.selection is not None, "Burst must expose both Survivor discards"
            card = next(c for c in state["autospire"]["cards"]
                        if c["kind"] == "CARD." + kind and c["ref"] in space.selection.candidates)
            state = submit(client, state, "select_cards",
                           indices=str(space.selection.candidates[card["ref"]]))
        assert state["decision"] == "combat_play"
        assert not any(c["zone"] == "play" for c in state["autospire"]["cards"])
        strike = next(c for c in state["autospire"]["cards"]
                      if c["zone"] == "hand" and c["kind"] == "CARD.STRIKE_SILENT")
        before = state["enemies"][0]["hp"]
        state = submit(client, state, "play_card", card_index=strike["index"], target_index=0)
        assert state["enemies"][0]["hp"] == before - 6
