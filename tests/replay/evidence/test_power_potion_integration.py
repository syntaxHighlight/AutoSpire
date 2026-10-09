"""Legacy buff inputs preserve every source callback and a bounded completion."""

import copy
from pathlib import Path

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_creature_integration import (
    test_creature_helper_fingerprint_invalidates_reuse as verify_helper_cache,
)
from tests.replay.evidence.test_power_potion import power_fixture

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, kind="FLEX_POTION", fault=None, explicit=False, version=6):
    before, after, room, trace = power_fixture(kind)
    opening = [{"ref": local["ref"], "kind": local["kind"], "hp": stats["hp"], "max_hp": stats["max_hp"]}
               for local, stats in zip(before["autospire"]["enemies"], before["enemies"])]
    for frame in (before, after):
        frame["replay_evidence"].update(energy_combat_ref="combat", creature_opening_cursor=0,
                                        opening_enemies=opening, spawned_enemies=[])
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    source = [{"t": "header", "s": 0, "replay_version": version, "character": "IRONCLAD", "ascension": 0,
               "seed": "power", "potions": [{"id": kind}]}, room,
              {"t": "hp", "s": 2, "dst": "player", "hp": before["player"]["hp"]},
              {"t": "combat_start", "s": 3, "enemies": [{"cid": i + 1,
                  "id": entry["kind"].split(".")[1], "hp": entry["hp"], "max_hp": entry["max_hp"]}
                  for i, entry in enumerate(opening)]},
              *[{"t": "draw", "s": i + 4, "c": i + 1, "id": c["kind"].split(".")[1]}
                for i, c in enumerate(hand)],
              *([{"t": "potion_start", "s": 9, "id": kind}] if explicit else []), *trace,
              {"t": "replay_pause", "s": trace[-1]["s"] + 1}]
    for event in source:
        event.update(act=1, floor=1)
    if fault == "wrong_amount":
        trace[0]["n"] = 6
    elif fault == "wrong_location":
        trace[0]["floor"] = 2
    elif fault == "sequence_alias":
        trace[-1]["s"] = trace[0]["s"]
    elif fault == "intervening_input":
        source.insert(source.index(trace[0]) + 1, {"t": "end_turn", "s": 11, "n": 1, "side": "player",
                                                 "act": 1, "floor": 1})
    elif fault == "duplicate_completion":
        source.insert(-1, {**trace[-1], "s": trace[-1]["s"] + 1})
    elif fault == "missing_callback":
        after["replay_evidence"]["creature_events"].pop()
    elif fault == "extra_history":
        after["replay_evidence"]["gold_changes"] = [{"before": 99, "after": 98}]
    elif fault == "inventory":
        after["autospire"]["potions"] = copy.deepcopy(before["autospire"]["potions"])
    elif fault == "wrong_actor":
        after["replay_evidence"]["creature_events"][0]["actor_ref"] = "other"
    elif fault == "unfinished_old_history":
        before["replay_evidence"]["played_cards"] = [{"ref": "unused"}]
    elif fault == "old_native":
        for frame in (before, after):
            frame["replay_evidence"].pop("creature_history_version")
    elif fault == "other_explicit_start":
        source[0]["potions"].append({"id": "OTHER_POTION"})
        before["autospire"]["potions"].append({"ref": "other", "kind": "POTION.OTHER_POTION", "index": 1,
                                                 "target_type": "AnyPlayer", "usage": "CombatOnly"})
        before["autospire"]["legal_actions"].append({"tokens": ["use_potion", "other"],
            "command": {"cmd": "action", "action": "use_potion", "args": {"potion_index": 1}}})
        source.insert(source.index(trace[0]), {"t": "potion_start", "s": 9, "id": "OTHER_POTION", "act": 1, "floor": 1})
    commands = []
    planned = {}
    original_planner = execution_artifacts.power_potion_adapter.plan_legacy_power_potion

    def capture_plan(logs, index, **kwargs):
        proof = original_planner(logs, index, **kwargs)
        if proof is not None:
            planned.update(logs=logs, completion_index=index + len(proof.trace) - 1)
        return proof

    monkeypatch.setattr(execution_artifacts.power_potion_adapter, "plan_legacy_power_potion", capture_plan)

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
            if fault == "mutated_completion":
                planned["logs"][planned["completion_index"]]["s"] = trace[0]["s"]
            elif fault == "post_use_boundary":
                planned["logs"][planned["completion_index"]] = {"t": "replay_resume", "s": trace[-1]["s"], "act": 1, "floor": 1}
            elif fault == "post_use_input":
                planned["logs"][planned["completion_index"]] = {"t": "end_turn", "s": trace[-1]["s"], "act": 1, "floor": 1,
                                                                  "side": "player", "n": 1}
            elif fault == "other_explicit_start":
                return copy.deepcopy(before)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize("kind", ["STRENGTH_POTION", "DEXTERITY_POTION", "FLEX_POTION", "SPEED_POTION"])
def test_native_input_precedes_but_never_skips_ordered_source_powers(monkeypatch, kind):
    (result, _), commands = replay(monkeypatch, kind=kind)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("use_potion", "potion")]
    proof = result["recovered_power_potions"][0]
    assert proof["completed"] is True and proof["potion_kind"] == "POTION." + kind
    assert result["checks"]["native_creature_power"] == len(proof["trace"]) - 1
    assert result["creature_evidence"][0]["cursor"] == result["creature_evidence"][0]["native_count"]


def test_explicit_start_powers_are_consumed_without_inferring_second_input(monkeypatch):
    (result, _), commands = replay(monkeypatch, explicit=True)
    assert result["error"] == "validated reload boundary", result
    assert len(commands) == 1 and result["recovered_power_potions"] == []


@pytest.mark.parametrize("fault", ["wrong_amount", "wrong_location", "sequence_alias", "intervening_input",
    "duplicate_completion", "missing_callback", "extra_history", "inventory", "wrong_actor", "unfinished_old_history",
    "mutated_completion", "post_use_boundary", "post_use_input", "other_explicit_start"])
def test_unproved_callback_or_completion_cannot_reach_acceptance(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result["error"] not in {"validated reload boundary", "missing terminal"}, result
    assert samples == [] and len(commands) <= 1
    # Buffered callbacks may reach an explicit intervening input, but the
    # mismatched effect/completion still prevents accepting any samples.
    if fault in {"sequence_alias", "wrong_location", "unfinished_old_history"}:
        assert commands == []
    elif fault == "other_explicit_start":
        assert commands == [("use_potion", "other")]


@pytest.mark.parametrize("version,fault", [(7, None), (6, "old_native")])
def test_old_evidence_and_v7_keep_existing_paths_without_inferred_power_input(monkeypatch, version, fault):
    (result, _), commands = replay(monkeypatch, version=version, fault=fault)
    assert commands == [] and result["recovered_power_potions"] == []


@pytest.mark.parametrize("fault", [None, "missing", "stale", "helper_changed"])
def test_power_potion_helper_changes_invalidate_cached_results(tmp_path, monkeypatch, fault):
    verify_helper_cache(tmp_path, monkeypatch, fault, "power_potion_adapter")


@pytest.mark.parametrize('kind', ['REGEN_POTION', 'RADIANT_TINCTURE', 'HEART_OF_IRON',
                                  'LIQUID_BRONZE', 'AMBERGRIS', 'DUPLICATOR'])
def test_additional_player_buff_potions_use_same_exact_native_proof(monkeypatch, kind):
    (result, _), commands = replay(monkeypatch, kind=kind)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('use_potion', 'potion')]
    assert result['recovered_power_potions'][0]['completed'] is True
    assert result['checks']['native_creature_power'] == 1


@pytest.mark.parametrize('kind', ['REGEN_POTION', 'RADIANT_TINCTURE', 'HEART_OF_IRON',
                                  'LIQUID_BRONZE', 'AMBERGRIS', 'DUPLICATOR'])
def test_additional_buffs_cannot_hide_hp_or_other_native_writes(monkeypatch, kind):
    (result, samples), _ = replay(monkeypatch, kind=kind, fault='extra_history')
    assert result['error'] == 'legacy power potion changed unrelated native history'
    assert samples == []
