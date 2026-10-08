"""Energy completion consumes one real potion input, never a second paired input."""

import copy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_potion_use import energy_fixture
from tests.replay.evidence.test_v6_potion_selection import fixture as selection_fixture

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, paired=False, version=6, fault=None):
    before, after, room, completion = energy_fixture()
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    for frame in (before, after):
        frame["replay_evidence"].update(card_payment_version=1, card_departure_version=1,
            played_cards=[], generated_cards=[], selections=[], card_departures=[],
            drawn_cards=[{"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in hand])
    source = [{"t": "header", "replay_version": version, "character": "DEFECT", "ascension": 0,
               "seed": "energy", "potions": [{"id": "ENERGY_POTION"}]}, room,
              {"t": "hp", "dst": "player", "hp": before["player"]["hp"]},
              {"t": "combat_start", "enemies": [{"cid": i + 1, "id": local["kind"].split(".")[1],
                  "hp": stats["hp"], "max_hp": stats["max_hp"]}
                  for i, (local, stats) in enumerate(zip(before["autospire"]["enemies"], before["enemies"]))]},
              *[{"t": "draw", "c": i + 1, "id": c["kind"].split(".")[1]} for i, c in enumerate(hand)],
              *([{"t": "potion_start", "id": "ENERGY_POTION"}] if paired else []), completion,
              {"t": "replay_pause"}]
    for i, event in enumerate(source):
        event.update(s=i, act=2, floor=33)
    if fault == "duplicate":
        source.insert(-1, {**source[-2], "s": source[-2]["s"] + 1})
        source[-1]["s"] += 1
    elif fault == "missing_completion":
        source = [e for e in source if e["t"] not in {"potion_used", "replay_pause"}]
    elif fault == "cross_room":
        source[-2]["floor"] += 1
    elif fault == "wrong_completion":
        source[-2]["id"] = "FLEX_POTION"
    elif fault == "intervening_input":
        source.insert(-2, {"t": "end_turn", "side": "player", "n": 2, "s": 100, "act": 2, "floor": 33})
    elif fault == "target":
        source[-2]["target_cid"] = 1
    elif fault == "missing_gain":
        after["replay_evidence"]["energy_changes"] = []
    elif fault == "extra_history":
        before["replay_evidence"]["player_hp_changes"] = []
        after["replay_evidence"]["player_hp_changes"] = [{"before": 1, "after": 0}]
    elif fault == "inventory":
        after["autospire"]["potions"] = copy.deepcopy(before["autospire"]["potions"])
    elif fault == "missing_evidence":
        before["replay_evidence"].pop("energy_history_version")
        after["replay_evidence"].pop("energy_history_version")
    commands = []

    class Client:
        def __init__(self, *a, **kw):
            self.current = before

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def request(self, command):
            return copy.deepcopy(self.current)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            self.current = after
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(source, ROOT)
    return result, samples, commands


def test_unpaired_energy_completion_executes_one_native_gain_and_consumes_inventory(monkeypatch):
    result, _, commands = replay(monkeypatch)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("use_potion", "potion")]
    assert result["recovered_potion_uses"][0]["energy_before"] == 2
    assert result["recovered_potion_uses"][0]["energy_after"] == 4
    assert result["recovered_potion_uses"][0]["completed"] is True


def test_paired_completion_only_closes_the_actual_start_input(monkeypatch):
    result, _, commands = replay(monkeypatch, paired=True)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("use_potion", "potion")]
    assert result["recovered_potion_uses"] == []
    assert result["checks"]["paired_energy_potion_completion"] == 1


@pytest.mark.parametrize("paired,fault", [(False, "duplicate"), (True, "duplicate"),
    (True, "missing_completion"), (True, "cross_room"), (True, "wrong_completion"),
    (True, "intervening_input"), (False, "target"), (False, "cross_room"),
    (False, "missing_gain"), (False, "extra_history"), (False, "inventory"), (False, "missing_evidence")])
def test_incomplete_pair_or_unproved_native_effect_cannot_reach_acceptance(monkeypatch, paired, fault):
    result, samples, commands = replay(monkeypatch, paired=paired, fault=fault)
    assert result["error"] not in {"validated reload boundary", "missing terminal"}, result
    assert samples == []
    assert len(commands) <= 1
    if fault in {"missing_gain", "extra_history", "inventory"}:
        assert len(commands) == 1
    elif not paired and fault in {"target", "cross_room", "missing_evidence"}:
        assert commands == []


def test_v7_completion_does_not_infer_an_extra_input(monkeypatch):
    result, _, commands = replay(monkeypatch, version=7)
    assert commands == []
    assert result["recovered_potion_uses"] == []


def adjacent_selection_and_energy(monkeypatch, kind, *, duplicate=False, sequence_alias=False):
    before, prompt, selected, room, tail = selection_fixture(kind)
    selected["hand"].append({**copy.deepcopy(before["hand"][0]), "id": "CARD.BACKSTAB",
                              "index": len(before["hand"])})
    for frame, index in ((before, 1), (prompt, 0), (selected, 0)):
        frame["autospire"]["potions"].append({"ref": "energy", "kind": "POTION.ENERGY_POTION",
            "index": index, "target_type": "AnyPlayer", "usage": "CombatOnly"})
        frame["player"]["potions"].append({"name": "ENERGY_POTION", "index": index})
        frame["replay_evidence"].update(energy_history_version=1, energy_player_ref="player",
            energy_pcs_ref="pcs", energy_combat_ref="combat", energy_changes=[], pending_energy_sets=[])
    selected["autospire"]["legal_actions"] = [a for a in selected["autospire"]["legal_actions"]
                                                 if a["tokens"] != ["use_potion", "potion"]]
    selected["autospire"]["legal_actions"].append({"tokens": ["use_potion", "energy"],
        "command": {"cmd": "action", "action": "use_potion", "args": {"potion_index": 0}}})
    after_energy = copy.deepcopy(selected)
    after_energy["autospire"]["potions"] = []
    after_energy["player"]["potions"] = []
    after_energy["autospire"]["legal_actions"] = [a for a in after_energy["autospire"]["legal_actions"]
                                                    if a["tokens"] != ["use_potion", "energy"]]
    after_energy["energy"] = selected["energy"] + 2
    after_energy["replay_evidence"]["energy_changes"] = [{"cursor": 0, "operation": "gain_energy",
        "before": selected["energy"], "after": after_energy["energy"], "delta": 2, "requested": "2",
        "player_ref": "player", "pcs_ref": "pcs", "combat_ref": "combat", "player_kind": "CHARACTER.REGENT",
        "act": 1, "floor": 1, "round": selected["round"]}]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    source = [{"t": "header", "s": 0, "replay_version": 6, "character": "REGENT", "ascension": 0,
               "seed": "adjacent", "potions": [{"id": kind}, {"id": "ENERGY_POTION"}]}, room,
              {"t": "hp", "s": 2, "dst": "player", "hp": before["player"]["hp"]},
              {"t": "combat_start", "s": 3, "enemies": [{"cid": i + 1,
                  "id": local["kind"].split(".")[1], "hp": stats["hp"], "max_hp": stats["max_hp"]}
                  for i, (local, stats) in enumerate(zip(before["autospire"]["enemies"], before["enemies"]))]},
              *[{"t": "draw", "s": i + 4, "c": i + 1, "id": c["kind"].split(".")[1]}
                for i, c in enumerate(hand)], *tail,
              *([{"t": "relic_counter", "s": 22}] if sequence_alias else []),
              {"t": "potion_used", "s": 23, "id": kind if duplicate else "ENERGY_POTION"},
              {"t": "replay_pause", "s": 24}]
    for event in source:
        event.update(act=1, floor=1)
    commands = []

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(prompt if prefix == ("use_potion", "potion") else
                                 after_energy if prefix == ("use_potion", "energy") else selected)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize("kind", ["ATTACK_POTION", "SKILL_POTION", "COLORLESS_POTION", "POWER_POTION"])
def test_different_potion_completions_can_be_adjacent(monkeypatch, kind):
    (result, _), commands = adjacent_selection_and_energy(monkeypatch, kind)
    assert result["error"] == "validated reload boundary", result
    assert [c[0] for c in commands] == ["use_potion", "select_cards", "use_potion"]
    assert len(result["recovered_potion_selections"]) == len(result["recovered_potion_uses"]) == 1


@pytest.mark.parametrize("kind", ["ATTACK_POTION", "SKILL_POTION", "COLORLESS_POTION", "POWER_POTION"])
def test_same_selection_potion_completion_cannot_repeat(monkeypatch, kind):
    (result, _), commands = adjacent_selection_and_energy(monkeypatch, kind, duplicate=True)
    assert result["error"] == "duplicate legacy potion completion", result
    assert [c[0] for c in commands] == ["use_potion", "select_cards"]


def test_equal_sequence_on_an_intervening_record_is_not_completion_position(monkeypatch):
    (result, _), commands = adjacent_selection_and_energy(monkeypatch, "ATTACK_POTION", sequence_alias=True)
    assert result["error"] == "validated reload boundary", result
    assert len(commands) == 3
