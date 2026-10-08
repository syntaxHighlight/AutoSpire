"""Legacy potion input needs source order and independent native effect evidence."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from autospire.replay.evidence.potion_selection import (
    plan_legacy_potion_selection,
    validate_legacy_potion_prompt,
    validate_legacy_potion_selection,
)

ROOT = Path(__file__).parents[3]


def fixture(kind="ATTACK_POTION"):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())["frames"]["before"]
    potion = {"ref": "potion", "kind": "POTION." + kind, "index": 0,
              "target_type": "AnyPlayer", "usage": "CombatOnly"}
    before["autospire"]["potions"] = [potion]
    before["player"]["potions"] = [{"name": kind, "index": 0}]
    before["autospire"]["legal_actions"].append({"tokens": ["use_potion", "potion"],
        "command": {"cmd": "action", "action": "use_potion", "args": {"potion_index": 0}}})
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    before["replay_evidence"] = {"card_payment_version": 1, "card_departure_version": 1,
        "played_cards": [], "generated_cards": [], "selections": [], "card_departures": [],
        "drawn_cards": [{"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in hand]}
    prompt = copy.deepcopy(before)
    prompt["decision"] = "card_select"
    prompt["autospire"]["potions"] = []
    prompt["player"]["potions"] = []
    offered = copy.deepcopy(hand[0])
    offered.update(ref="generated", kind="CARD.BACKSTAB", zone="offer", index=0, upgrade=0)
    prompt["autospire"]["cards"].append(offered)
    prompt["autospire"]["legal_actions"] = []
    prompt["autospire"]["prompt"] = {"kind": "card_select", "source": potion["kind"],
        "min_select": 0, "max_select": 1, "cancelable": False,
        "candidates": [{"ref": "generated", "index": 0}]}
    after = copy.deepcopy(before)
    after["autospire"]["potions"] = []
    after["player"]["potions"] = []
    after["autospire"]["cards"].append({**offered, "zone": "hand", "index": len(hand)})
    after["replay_evidence"]["selections"] = [[{"ref": "generated", "kind": "CARD.BACKSTAB", "upgrade": 0, "zone": "none"}]]
    after["replay_evidence"]["generated_cards"] = [{"ref": "generated", "kind": "CARD.BACKSTAB"}]
    room = {"t": "room", "s": 1, "kind": "combat", "act": 1, "floor": 1, "id": "fixture"}
    logs = [
        {"t": "pick", "s": 20, "act": 1, "floor": 1, "selector": "human", "n_picked": 1,
         "cards": [{"c": 99, "id": "BACKSTAB", "up": 0}]},
        {"t": "generate", "s": 21, "act": 1, "floor": 1, "c": 99, "id": "BACKSTAB"},
        {"t": "potion_used", "s": 22, "act": 1, "floor": 1, "id": kind},
    ]
    return before, prompt, after, room, logs


def plan(before, room, logs, version=6):
    return plan_legacy_potion_selection(logs, 0, recorder_version=version, state=before,
        room=room, expected_potions=Counter(p["kind"].split(".", 1)[1] for p in before["autospire"]["potions"]),
        known_card_ids=set())


@pytest.mark.parametrize("kind", ["ATTACK_POTION", "SKILL_POTION", "COLORLESS_POTION", "POWER_POTION"])
def test_native_prompt_selection_and_generation_prove_input(kind):
    before, prompt, after, room, logs = fixture(kind)
    original = copy.deepcopy((before, prompt, after, room, logs))
    proof = plan(before, room, logs)
    ref = validate_legacy_potion_prompt(proof, before, prompt)
    validate_legacy_potion_selection(proof, before, after, selected_ref=ref)
    assert ref == "generated"
    assert proof.provenance()["completion_sequence"] == 22
    assert (before, prompt, after, room, logs) == original


@pytest.mark.parametrize("fault", ["target", "floor", "sequence", "generate_c", "generate_kind", "duplicate_potion", "illegal_use"])
def test_source_or_inventory_contradictions_are_rejected(fault):
    before, _, _, room, logs = fixture()
    if fault == "target":
        logs[2]["target_cid"] = 1
    elif fault == "floor":
        logs[2]["floor"] += 1
    elif fault == "sequence":
        logs[1]["s"] += 5
    elif fault == "generate_c":
        logs[1]["c"] += 1
    elif fault == "generate_kind":
        logs[1]["id"] = "BASH"
    elif fault == "duplicate_potion":
        before["autospire"]["potions"].append({**before["autospire"]["potions"][0], "ref": "other", "index": 1})
    else:
        before["autospire"]["legal_actions"] = []
    with pytest.raises(ValueError):
        plan(before, room, logs)


@pytest.mark.parametrize("fault", ["v7", "missing_completion", "other_potion", "intervening_room"])
def test_unproved_format_does_not_infer_input(fault):
    before, _, _, room, logs = fixture()
    if fault == "missing_completion":
        logs.pop()
    elif fault == "other_potion":
        logs[2]["id"] = "TOUCH_OF_INSANITY"
    elif fault == "intervening_room":
        logs.insert(1, room)
    assert plan(before, room, logs, 7 if fault == "v7" else 6) is None


@pytest.mark.parametrize("fault", ["wrong_source", "still_present", "hp", "existing_card", "premature_history", "duplicate_card", "wrong_generation", "wrong_selection", "extra_history", "extra_card", "missing_generated"])
def test_native_effect_contradictions_are_rejected(fault):
    before, prompt, after, room, logs = fixture()
    proof = plan(before, room, logs)
    if fault == "wrong_source":
        prompt["autospire"]["prompt"]["source"] = "POTION.OTHER"
    elif fault == "still_present":
        prompt["autospire"]["potions"] = before["autospire"]["potions"]
    elif fault == "hp":
        prompt["player"]["hp"] -= 1
    elif fault == "existing_card":
        prompt["autospire"]["cards"][0]["upgrade"] += 1
    elif fault == "premature_history":
        prompt["replay_evidence"]["generated_cards"].append({"ref": "extra"})
    elif fault == "duplicate_card":
        prompt["autospire"]["cards"].append({**prompt["autospire"]["cards"][-1], "ref": "duplicate"})
        prompt["autospire"]["prompt"]["candidates"].append({"ref": "duplicate", "index": 1})
    elif fault == "wrong_generation":
        after["replay_evidence"]["generated_cards"][0]["ref"] = "other"
    elif fault == "wrong_selection":
        after["replay_evidence"]["selections"][0][0]["upgrade"] = 1
    elif fault == "extra_history":
        after["replay_evidence"]["drawn_cards"].append({"ref": "extra"})
    elif fault == "extra_card":
        after["autospire"]["cards"].append({**after["autospire"]["cards"][-1], "ref": "extra"})
    else:
        after["autospire"]["cards"].pop()
    with pytest.raises(ValueError):
        ref = validate_legacy_potion_prompt(proof, before, prompt)
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)


def replay(monkeypatch, *, version=6, fault=None):
    before, prompt, after, room, tail = fixture()
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    events = [{"t": "header", "s": 0, "replay_version": version, "character": "REGENT", "ascension": 10,
        "seed": "fixture", "potions": [{"id": "ATTACK_POTION"}]}, room,
        {"t": "hp", "s": 2, "hp": before["player"]["hp"], "dst": "player", "act": 1, "floor": 1},
        {"t": "combat_start", "s": 3, "enemies": [{"cid": i, "id": c["kind"].split(".", 1)[1],
         "hp": before["enemies"][i]["hp"], "max_hp": before["enemies"][i]["max_hp"]}
         for i, c in enumerate(before["autospire"]["enemies"])]},
        *[{"t": "draw", "s": i + 4, "c": i, "id": c["kind"].split(".", 1)[1]} for i, c in enumerate(hand)],
        *tail]
    if fault == "missing_completion":
        events.pop()
    elif fault == "wrong_generation":
        after["replay_evidence"]["generated_cards"][0]["ref"] = "other"
    elif fault == "duplicate_completion":
        events.append({**tail[-1], "s": 23})
    commands = []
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
            commands.append(prefix)
            return prompt if prefix[0] == "use_potion" else after
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT)
    return result, samples, commands


def test_converter_uses_potion_then_selects_and_consumes_completion_once(monkeypatch):
    result, _, commands = replay(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert [c[0] for c in commands] == ["use_potion", "select_cards"]
    assert result["checks"]["native_generated_instance"] == 1
    assert result["recovered_potion_selections"][0]["completion_sequence"] == 22
    assert result["recovered_potion_selections"][0]["completed"] is True


@pytest.mark.parametrize("fault,version", [("missing_completion", 6), ("wrong_generation", 6), ("duplicate_completion", 6), (None, 7)])
def test_converter_cannot_accept_unproved_legacy_selection(monkeypatch, fault, version):
    result, samples, commands = replay(monkeypatch, fault=fault, version=version)
    assert result["error"] != "missing terminal", result
    assert samples == []
    if fault not in {"wrong_generation", "duplicate_completion"}:
        assert commands == []


def test_preexisting_source_identity_cannot_be_reused_for_generated_card():
    before, _, _, room, logs = fixture()
    with pytest.raises(ValueError, match="generated identity"):
        plan_legacy_potion_selection(logs, 0, recorder_version=6, state=before, room=room,
            expected_potions=Counter(ATTACK_POTION=1), known_card_ids={99})


def test_inventory_balance_is_independent_of_source_used_id():
    before, _, _, room, logs = fixture()
    with pytest.raises(ValueError, match="inventory mismatch"):
        plan_legacy_potion_selection(logs, 0, recorder_version=6, state=before, room=room,
            expected_potions=Counter(ATTACK_POTION=2), known_card_ids=set())


def test_prompt_omits_display_powers_but_canonical_effects_stay_checked():
    before, prompt, after, room, logs = fixture()
    before["player_powers"] = [{"name": "Dexterity", "amount": 2}]
    after["player_powers"] = copy.deepcopy(before["player_powers"])
    prompt.pop("player_powers", None)
    proof = plan(before, room, logs)
    ref = validate_legacy_potion_prompt(proof, before, prompt)
    validate_legacy_potion_selection(proof, before, after, selected_ref=ref)
    prompt["player_powers"] = []
    with pytest.raises(ValueError, match="player powers"):
        validate_legacy_potion_prompt(proof, before, prompt)
    after.pop("player_powers")
    with pytest.raises(ValueError, match="player powers"):
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)


def test_prompt_missing_stars_is_provisional_until_exact_combat_balance():
    before, prompt, after, room, logs = fixture()
    before["stars"] = after["stars"] = 3
    prompt.pop("stars", None)
    proof = plan(before, room, logs)
    ref = validate_legacy_potion_prompt(proof, before, prompt)
    validate_legacy_potion_selection(proof, before, after, selected_ref=ref)
    after["stars"] = 2
    with pytest.raises(ValueError, match="changed stars"):
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)
    after.pop("stars")
    with pytest.raises(ValueError, match="changed stars"):
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)


@pytest.mark.parametrize("stage", ["prompt", "completion"])
def test_canonical_stars_cannot_disagree_with_pre_use_balance(stage):
    before, prompt, after, room, logs = fixture()
    before["stars"] = after["stars"] = 3
    for s in (before, prompt, after):
        s["autospire"]["stars"] = 3
    prompt.pop("stars", None)
    proof = plan(before, room, logs)
    if stage == "prompt":
        prompt["autospire"]["stars"] = 2
    else:
        after["autospire"]["stars"] = 2
    with pytest.raises(ValueError, match="canonical stars"):
        ref = validate_legacy_potion_prompt(proof, before, prompt)
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)


@pytest.mark.parametrize("stage", ["before", "prompt", "completion"])
def test_canonical_stars_capability_is_required(stage):
    before, prompt, after, room, logs = fixture()
    {"before": before, "prompt": prompt, "completion": after}[stage]["autospire"].pop("stars")
    proof = plan(before, room, logs)
    with pytest.raises(ValueError, match="canonical stars"):
        ref = validate_legacy_potion_prompt(proof, before, prompt)
        validate_legacy_potion_selection(proof, before, after, selected_ref=ref)
