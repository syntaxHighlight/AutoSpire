"""Converter uses recorder-order creature identity and one ref-keyed HP ledger."""

import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

import autospire.replay.evidence.source_turns as source_turns
import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as execution_segment
import autospire.replay.execution.workers as execution_workers

ROOT = Path(__file__).parents[3]


def row(event, cursor, *, actor="enemy", target=None, kind="NIBBIT", **fields):
    def identity(prefix, ref):
        return {prefix + "_ref": ref,
                prefix + "_kind": "CHARACTER.IRONCLAD" if ref == "player" else "MONSTER." + kind,
                prefix + "_is_player": ref == "player", prefix + "_is_enemy": ref not in {None, "player"},
                prefix + "_slot": ref if ref not in {None, "player"} else None}
    return {"cursor": cursor, "event": event, "combat_ref": "combat", "player_ref": "player",
            "act": 1, "floor": 1, **identity("actor", actor), **identity("target", target), **fields}


def run(monkeypatch, *, fault=None, version=6, native=True, explicit=False, boundary="pause", passive=False,
        retired=False, history_version=1, healing=None, deferred=False, native_ahead=False):
    map_state = json.loads((ROOT / "tests/fixtures/protocol/map.json").read_text())["before"]
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())["frames"]["before"]
    known_card = copy.deepcopy(next(c for c in before["autospire"]["cards"] if c["zone"] == "hand"))
    known_hand = copy.deepcopy(before["hand"][:1])
    before.update(hand=[], energy=3)
    before["context"].update(act=1, floor=1)
    before["autospire"].update(cards=[], enemies=[{"ref": "enemy", "kind": "MONSTER.NIBBIT", "index": 0}],
        legal_actions=[a for a in before["autospire"]["legal_actions"] if a["tokens"] == ["end_turn"]])
    before["enemies"] = before["enemies"][:1]
    initial = {"ref": "enemy", "kind": "MONSTER.NIBBIT", "hp": before["enemies"][0]["hp"],
               "max_hp": before["enemies"][0]["max_hp"]}
    power = row("power", 0, target="enemy", power_kind="POWER.SKITTISH_POWER", n=1)
    base = {"card_payment_version": 1, "card_departure_version": 1, "hand_flush_version": 1,
            "card_departures": [], "hand_flushes": [], "drawn_cards": [], "played_cards": [],
            "generated_cards": [], "selections": [], "spawned_enemies": [], "opening_enemies": [initial],
            "creature_history_version": 1, "creature_combat_ref": "combat", "creature_opening_cursor": 1,
            "creature_events": [power], "energy_player_ref": "player", "energy_combat_ref": "combat"}
    before["replay_evidence"] = base
    map_state["replay_evidence"] = {"creature_history_version": 1, "creature_combat_ref": None,
                                    "creature_events": [], "energy_player_ref": "player"}
    after = copy.deepcopy(before)
    after["round"] = 2
    spawn_specs = [("sneaky", "SNEAKY_GREMLIN", 15), ("fat", "FAT_GREMLIN", 18)]
    for i, (ref, kind, hp) in enumerate(spawn_specs, 1):
        after["autospire"]["enemies"].append({"ref": ref, "kind": "MONSTER." + kind, "slot": ref, "index": i})
        after["enemies"].append({**copy.deepcopy(before["enemies"][0]), "index": i, "hp": hp, "max_hp": hp})
    move = row("move", 1, state_id="SUMMON_MOVE", intents=["buff"])
    heist = row("power", 2, target="fat", kind="FAT_GREMLIN", power_kind="POWER.HEIST_POWER", n=40)
    heist["actor_kind"] = "MONSTER.NIBBIT"
    spawns = [row("spawn", i + 3, actor=None, target=ref, kind=kind, hp=hp, max_hp=hp,
                  stage="after_creature_added_call") for i, (ref, kind, hp) in enumerate(spawn_specs)]
    evidence = after["replay_evidence"]
    evidence["creature_events"] += [move, heist, *spawns]
    evidence["spawned_enemies"] = [{"ref": ref, "kind": "MONSTER." + kind, "slot": ref, "hp": hp, "max_hp": hp}
                                  for ref, kind, hp in spawn_specs]
    flush = {"round": 1, "departure_cursor": 0, "play_cursor": 0, "draw_cursor": 0,
             "flushed": [], "retained": []}
    evidence["hand_flushes"] = [flush]
    final = copy.deepcopy(after)
    final["round"] = 3
    hits = [row("hit", i + 5, actor="player", target=ref, kind=kind, receiver_ref=ref,
                unblocked_damage=3, blocked_damage=0, was_target_killed=False, card_kind=None)
            for i, (ref, kind, _) in enumerate(spawn_specs)]
    final["replay_evidence"]["creature_events"] += hits
    final["replay_evidence"]["hand_flushes"].append({**flush, "round": 2})
    for enemy in final["enemies"][1:]:
        enemy["hp"] -= 3
    source = [{"t": "header", "replay_version": version, "character": "IRONCLAD", "ascension": 0, "seed": "creatures"},
              {"t": "room", "kind": "combat", "coord": "1,1", "id": "TEST", "depth": 1},
              {"t": "power", "src": "NIBBIT", "src_cid": 1, "tgt": "NIBBIT", "tgt_cid": 1,
               "id": "SKITTISH_POWER", "n": 1},
              {"t": "combat_start", "enemies": [{"cid": 1, "id": "NIBBIT", "hp": initial["hp"], "max_hp": initial["max_hp"]}]},
              {"t": "turn", "side": "player", "n": 1, "energy": 3},
              {"t": "end_turn", "side": "player", "n": 1},
              {"t": "move", "src": "NIBBIT", "src_cid": 1, "id": "SUMMON_MOVE", "intents": ["buff"]},
              {"t": "power", "src": "NIBBIT", "src_cid": 1, "tgt": "FAT_GREMLIN", "tgt_cid": 13,
               "id": "HEIST_POWER", "n": 40},
              *([{"t": "spawn", "side": "enemy", "cid": cid, "id": kind, "slot": ref, "hp": hp, "max_hp": hp}
                 for cid, (ref, kind, hp) in zip([14, 13], spawn_specs)] if explicit else []),
              {"t": "turn", "side": "player", "n": 2, "energy": 3},
              {"t": "end_turn", "side": "player", "n": 2},
              *[{"t": "hit", "src": "player", "dst": kind, "dst_cid": cid, "dmg": 3,
                 "blocked": 0, "killed": False} for cid, (_, kind, _) in zip([14, 13], spawn_specs)],
              {"t": "turn", "side": "player", "n": 3, "energy": 3},
              {"t": "replay_pause"}]
    if deferred:
        move_index = next(i for i, e in enumerate(source) if e["t"] == "move")
        source.insert(move_index - 1, source.pop(move_index))
    if native_ahead:
        move_index = next(i for i, e in enumerate(source) if e["t"] == "move")
        late = source[move_index:move_index + 2]
        del source[move_index:move_index + 2]
        second_input = next(i for i, e in enumerate(source) if e["t"] == "end_turn" and e["n"] == 2)
        source[second_input + 1:second_input + 1] = late
    if fault == "missing_initial_power":
        source.pop(2)
    elif fault == "opening_identity":
        source[3]["enemies"][0]["cid"] = 2
    elif fault == "marker":
        before["replay_evidence"]["creature_opening_cursor"] = 0
    elif fault == "wrong_actor":
        next(e for e in source if e["t"] == "move")["src_cid"] = 99
    elif fault == "wrong_power":
        next(e for e in source if e.get("id") == "HEIST_POWER")["n"] = 39
    elif fault == "duplicate_hit":
        source.insert(-2, copy.deepcopy(source[-3]))
    elif fault == "hp":
        final["enemies"][1]["hp"] += 1
    elif fault == "source_hp":
        source.insert(-1, {"t": "hp", "dst": "FAT_GREMLIN", "dst_cid": 13, "hp": 16})
    elif fault == "unknown_hp":
        source.insert(-1, {"t": "hp", "dst": "UNKNOWN", "dst_cid": 999, "hp": 99})
    elif fault == "max_hp":
        source.insert(-1, {"t": "max_hp", "dst": "FAT_GREMLIN", "dst_cid": 13, "hp": 15})
    elif fault == "spawn_projection":
        after["replay_evidence"]["spawned_enemies"][0]["hp"] += 1
    elif fault == "history_rewrite":
        after["replay_evidence"]["creature_events"][0]["n"] += 1
    elif fault == "combat_domain":
        after["replay_evidence"]["creature_combat_ref"] = "another-combat"
    elif fault == "missing_hit":
        source = [e for e in source if not (e["t"] == "hit" and e["dst_cid"] == 13)]
    elif fault == "unknown_target":
        for frame in [before, after, final]:
            frame["autospire"]["cards"] = [copy.deepcopy(known_card)]
            frame["hand"] = copy.deepcopy(known_hand)
            frame["replay_evidence"]["drawn_cards"] = [{"ref": known_card["ref"], "kind": known_card["kind"],
                                                        "turn_start": True}]
        source[5:5] = [{"t": "draw", "c": 10, "id": known_card["kind"].split(".")[1]},
                        {"t": "play", "c": 10, "id": known_card["kind"].split(".")[1],
                         "up": known_card["upgrade"], "cost_paid": 0, "target_cid": 99}]
    elif fault == "resume_reused_combat":
        source += [{"t": "replay_resume", "room_kind": "combat", "resume_mode": "restart_room",
                    "hp": final["player"]["hp"], "gold": final["player"]["gold"],
                    "header": {"replay_version": 6, "potions": [], "starting_relics": []}},
                   {"t": "room", "kind": "combat", "coord": "1,1", "id": "TEST", "depth": 1}]
        source = [e for e in source if e["t"] != "replay_pause"]
    elif fault == "evidence_removed":
        after["replay_evidence"].pop("creature_history_version")
    elif fault == "event_location":
        after["replay_evidence"]["creature_events"][-1]["floor"] = 2
    if boundary != "pause":
        source.pop()
        if boundary == "commit":
            source += [{"t": "combat_end", "result": "victory"}, {"t": "decision", "decision_id": 1}]
        elif boundary in {"end", "left_run"}:
            source += [{"t": "end", "hp": final["player"]["hp"], "max_hp": final["player"]["max_hp"],
                        "final_deck": [], "final_relics": []}]
        elif boundary == "noncombat_selection":
            source += [{"t": "replay_pause"}]
        else:
            raise AssertionError(boundary)
        final.update(decision="card_select" if boundary == "noncombat_selection" else
                     "game_over" if boundary == "end" else "reward_screen")
        final.pop("round", None)
        final["autospire"]["enemies"] = None
        final["enemies"] = None
    if passive:
        after["autospire"]["orbs"] = [{"ref": "orb", "kind": "ORB.LIGHTNING_ORB", "position": 0,
                                          "passive": 3, "evoke": 8}]
        turn_end = next(e for e in source if e["t"] == "end_turn" and e["n"] == 2)
        source.remove(turn_end)
        position = max(i for i, e in enumerate(source) if e["t"] == "hit") + 1
        source.insert(position, turn_end)
        if fault == "passive_round":
            turn_end["n"] = 1
        elif fault == "passive_input":
            source.insert(position, {"t": "potion_start", "id": "ENERGY_POTION"})
        elif fault == "passive_amount":
            after["autospire"]["orbs"][0]["passive"] = 4
        elif fault == "passive_card":
            next(e for e in source if e["t"] == "hit")["card"] = "STRIKE"
        elif fault == "passive_native_hit":
            final["replay_evidence"]["creature_events"][-2]["unblocked_damage"] = 4
    if retired:
        final["autospire"]["enemies"] = []
        final["enemies"] = []
        final["autospire"]["rewards"] = []
        final["autospire"]["legal_actions"] = [{"tokens": ["leave_rewards"],
            "command": {"cmd": "action", "action": "leave_rewards", "args": {}}}]
        source += [{"t": "replay_resume", "header": {"replay_version": 6, "starting_deck": [], "starting_relics": []},
                    "room_kind": "restsite", "resume_mode": "restart_room",
                    "hp": final["player"]["hp"], "gold": final["player"]["gold"]},
                   {"t": "room", "kind": "restsite", "coord": "2,2", "depth": 1}]
    if fault == "unanchored_terminal":
        hit = final["replay_evidence"]["creature_events"][-1]
        hit.update(target_ref="uncreated", receiver_ref="uncreated")
        next(e for e in reversed(source) if e["t"] == "hit")["dst_cid"] = 99
    for state in [map_state, before, after, final]:
        if "creature_history_version" in state["replay_evidence"]:
            state["replay_evidence"]["creature_history_version"] = history_version
    if healing is not None:
        final["enemies"][2]["hp"] += 2
        final["replay_evidence"]["creature_events"].append(row(
            healing, 7, actor=None, target="fat", kind="FAT_GREMLIN",
            before=15, after=17, delta=2, max_hp=18, before_is_alive=True, after_is_alive=True,
            operation="heal_internal" if healing == "heal" else "assignment",
            requested="2" if healing == "heal" else None, stage="after_current_hp_write"))
    if not native:
        for state in [map_state, before, after, final]:
            state["replay_evidence"].pop("creature_history_version")
    if version == 7:
        source.insert(4, {"t": "energy", "energy": 3})
    for i, event in enumerate(source):
        event.update(s=i, act=1, floor=1)
    commands = []

    class Client:
        def __init__(self, *args, **kwargs):
            self.current = map_state

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(self.current)

        def submit(self, prefix, *, revision):
            if retired:
                from autospire.game.actions import ActionSpace

                # This fixture deliberately exposes an unavailable next map
                # coordinate. Match the real client's token validation before
                # accepting navigation or mutating the retired combat frame.
                ActionSpace.from_response(self.current).command(prefix, revision=revision)
            commands.append(prefix)
            self.current = before if prefix[0] == "select_map_node" else after if len(commands) == 2 else final
            if prefix[0] == "leave_rewards":
                self.current = copy.deepcopy(map_state)
                self.current["replay_evidence"] = copy.deepcopy(final["replay_evidence"])
                self.current["replay_evidence"]["energy_combat_ref"] = None
                if fault == "retired_append":
                    self.current["replay_evidence"]["creature_events"].append(copy.deepcopy(hits[-1]))
                elif fault == "retired_player":
                    self.current["replay_evidence"]["energy_player_ref"] = "other-player"
                elif fault == "retired_marker":
                    self.current["replay_evidence"]["creature_opening_cursor"] = 0
            return copy.deepcopy(self.current)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize("explicit", [False, True])
def test_ordered_hooks_bind_preopening_and_preadd_powers_then_untargeted_unknown_spawn(monkeypatch, explicit):
    (result, samples), commands = run(monkeypatch, explicit=explicit)
    assert result["error"] == "validated reload boundary", result
    assert result["creature_history_enabled"]
    assert [c[0] for c in commands] == ["select_map_node", "end_turn", "end_turn"]
    proof = result["creature_evidence"][0]
    assert proof["bindings"] == {1: "enemy", 13: "fat", 14: "sneaky"}
    assert proof["hp"]["fat"] == 15 and proof["hp"]["sneaky"] == 12
    assert proof["cursor"] == proof["native_count"] == 7
    assert samples == []


@pytest.mark.parametrize("fault", [None, "wrong_actor", "wrong_power", "duplicate_hit"])
def test_recorder_ahead_effect_is_reconciled_before_combat_commit(monkeypatch, fault):
    (result, samples), commands = run(monkeypatch, deferred=True, boundary="commit", fault=fault)
    if fault:
        assert result["completed_combats"] == 0
        assert samples == []
    else:
        assert result["completed_combats"] == 1, result
        assert len(samples) == 2
        assert [c[0] for c in commands] == ["select_map_node", "end_turn", "end_turn"]
        proof = result["creature_evidence"][0]
        assert proof["deferred_sequences"]
        assert proof["pending_source_sequences"] == []
        assert proof["cursor"] == proof["native_count"] == 7


@pytest.mark.parametrize("fault", [None, "wrong_power", "missing_hit"])
def test_native_ahead_effects_do_not_block_next_input_but_must_match_before_commit(monkeypatch, fault):
    (result, samples), commands = run(monkeypatch, native_ahead=True, boundary="commit", fault=fault)
    if fault:
        assert result["completed_combats"] == 0 and samples == []
    else:
        assert result["completed_combats"] == 1, result
        assert len(samples) == 2
        assert [c[0] for c in commands] == ["select_map_node", "end_turn", "end_turn"]


@pytest.mark.parametrize("fault", ["missing_initial_power", "opening_identity", "marker", "wrong_power",
    "duplicate_hit", "hp", "source_hp", "unknown_hp", "max_hp", "spawn_projection", "history_rewrite",
    "combat_domain", "missing_hit", "evidence_removed", "event_location", "wrong_actor", "resume_reused_combat"])
def test_contradictory_or_incomplete_creature_proof_cannot_reach_reload_acceptance(monkeypatch, fault):
    (result, samples), _ = run(monkeypatch, fault=fault)
    assert result["error"] not in {"validated reload boundary", "missing terminal"}, result
    assert result["completed_combats"] == 0 and samples == []


@pytest.mark.parametrize("boundary", ["pause", "commit", "end"])
def test_missing_native_effect_fails_even_without_visible_enemy_surface(monkeypatch, boundary):
    (result, samples), _ = run(monkeypatch, fault="missing_hit", boundary=boundary)
    assert result["error"] == "unmatched native creature event", result
    assert result["completed_combats"] == 0 and samples == []


@pytest.mark.parametrize("boundary", ["commit", "end"])
def test_terminal_unknown_creation_cannot_disappear_from_hp_validation(monkeypatch, boundary):
    (result, samples), _ = run(monkeypatch, fault="unanchored_terminal", boundary=boundary)
    assert result["error"] == "enemy damage lacks native creation baseline", result
    assert result["completed_combats"] == 0 and samples == []


def test_ended_combat_evidence_does_not_dereference_noncombat_selection_enemy_null(monkeypatch):
    (result, _), _ = run(monkeypatch, boundary="noncombat_selection")
    assert result["error"] == "validated reload boundary", result
    assert result["creature_evidence"][0]["cursor"] == 7


def test_unknown_target_input_cannot_borrow_a_future_effect_identity(monkeypatch):
    (result, _), commands = run(monkeypatch, fault="unknown_target")
    assert result["error"] == "99", result
    assert [c[0] for c in commands] == ["select_map_node"]


def test_recorded_end_turn_after_lightning_hits_is_executed_once_before_matching(monkeypatch):
    (result, _), commands = run(monkeypatch, passive=True)
    assert result["error"] == "validated reload boundary", result
    assert [c[0] for c in commands] == ["select_map_node", "end_turn", "end_turn"]
    assert result["creature_evidence"][0]["cursor"] == 7
    assert result["actions"][-1]["sequence"] == 11
    assert result["actions"][-1]["early_submission_sequence"] == 9


def test_early_end_turn_sample_keeps_recorded_input_sequence_and_original_observation(monkeypatch):
    (result, samples), _ = run(monkeypatch, passive=True, boundary="commit")
    assert len(samples) == 2, result
    assert samples[-1]["sequence"] == 11
    assert samples[-1]["early_submission_sequence"] == 9
    assert samples[-1]["action"] == ["end_turn"]
    assert samples[-1]["observation"]["round"] == 2
    assert samples[-1]["observation"]["enemies"][1]["hp"] == 15


@pytest.mark.parametrize("fault", ["passive_round", "passive_input", "passive_card",
                                  "passive_native_hit"])
def test_lightning_lookahead_cannot_bypass_input_cause_or_actual_hit_proof(monkeypatch, fault):
    (result, samples), _ = run(monkeypatch, passive=True, fault=fault)
    assert result["error"] != "validated reload boundary", result
    assert samples == []


@pytest.mark.parametrize("fault,expected", [(None, "not terminal"), ("missing_hit", "unmatched native creature event"),
    ("unanchored_terminal", "enemy damage lacks native creation baseline")])
def test_left_run_is_only_accepted_after_complete_creature_proof(monkeypatch, fault, expected):
    (result, _), _ = run(monkeypatch, fault=fault, boundary="left_run")
    assert result["error"] == expected, result


@pytest.mark.parametrize("fault", [None, "retired_append", "retired_player", "retired_marker"])
def test_retired_lastcombat_on_legal_noncombat_input_must_be_exactly_sealed(monkeypatch, fault):
    (result, _), commands = run(monkeypatch, boundary="commit", retired=True, fault=fault)
    assert commands[-1][0] == "leave_rewards", result
    if fault is None:
        # The next map coordinate is intentionally unavailable. The legal
        # reward exit must finish and retain its sealed receipt before that
        # independent navigation failure, without restoring old CID bindings.
        assert result["error"] == "illegal action prefix", result
        assert result["completed_combats"] == 1
        assert len(result["creature_evidence"]) == 1
    else:
        assert result["error"] == "retired native creature history changed or reused", result


@pytest.mark.parametrize("change", ["location", "enemy_turn", "input", "wrong_round"])
def test_passive_end_turn_search_is_bounded_by_location_round_and_input(change):
    events = [{"t": "hit", "src": "player", "dmg": 3, "act": 1, "floor": 2, "s": 10},
              {"t": "exhaust", "act": 1, "floor": 2, "s": 11},
              {"t": "end_turn", "side": "player", "n": 1, "act": 1, "floor": 2, "s": 12}]
    assert source_turns.lightning_turn_end_boundary(events, 0, 1) == 12
    if change == "location":
        events[1]["floor"] = 3
    elif change == "enemy_turn":
        events[-1]["side"] = "enemy"
    elif change == "input":
        events[1]["t"] = "play"
    else:
        events[-1]["n"] = 2
    assert source_turns.lightning_turn_end_boundary(events, 0, 1) is None


@pytest.mark.parametrize("version,native", [(6, False), (7, True)])
def test_old_native_and_v7_do_not_enable_legacy_implicit_spawn_policy(monkeypatch, version, native):
    (result, _), _ = run(monkeypatch, version=version, native=native)
    assert not result["creature_history_enabled"]
    assert result["creature_evidence"] == []
    assert result["error"] != "validated reload boundary"


@pytest.mark.parametrize("version,native", [(6, False), (7, True)])
def test_old_explicit_spawn_validation_remains_compatible(monkeypatch, version, native):
    (result, _), _ = run(monkeypatch, version=version, native=native, explicit=True)
    assert not result["creature_history_enabled"]
    assert result["error"] == "validated reload boundary", result


@pytest.mark.parametrize("fault", [None, "missing", "stale", "helper_changed"])
@pytest.mark.parametrize("adapter_name", ["creature_adapter", "potion_use_adapter"])
def test_creature_helper_fingerprint_invalidates_reuse(tmp_path, monkeypatch, fault, adapter_name):
    raw = json.dumps({"t": "header", "replay_version": 7, "build_id_full": "v0.111.0+41cef1ea",
                      "player_count": 1, "character": "IRONCLAD", "game_mode": "standard", "modifiers": [],
                      "floor": 0, "ascension": 0, "seed": "fixture", "mods": []}).encode()
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "test", "path": str(path), "win": False,
                                                                 "sha256": hashlib.sha256(raw).hexdigest()}]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "test"})
    monkeypatch.setattr(converter, "convert", lambda *a, **kw: ({"samples": 0, "success": False}, []))
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", "unused", "--run-hash", "test"])
    execution_command.main()
    output = tmp_path / "converted/test.result.json"
    result = json.loads(output.read_text())
    adapter = getattr(execution_artifacts, adapter_name)
    field = adapter_name + "_sha256"
    expected = (execution_artifacts.potion_adapter_fingerprint(adapter)
                if adapter_name in {"potion_selection_adapter", "potion_use_adapter",
                                    "power_potion_adapter", "effect_potion_adapter"}
                else hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest())
    assert result[field] == expected
    if fault == "missing":
        result.pop(field)
    elif fault == "stale":
        result[field] = "old"
    elif fault == "shared_helper_changed":
        helper = tmp_path / "changed-input.py"
        helper.write_text("# changed shared potion input proof\n")
        monkeypatch.setattr(execution_artifacts.potion_input_adapter, "__file__", str(helper))
    elif fault == "helper_changed":
        helper = tmp_path / "changed-helper.py"
        helper.write_text("# changed creature proof\n")
        monkeypatch.setattr(adapter, "__file__", str(helper))
    output.write_text(json.dumps(result))
    called = []

    class Worker:
        returncode = 1

        def __init__(self, *a, **kw):
            called.append(a)

        def communicate(self, **kwargs):
            return "", "test worker"

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", "unused", "--reuse"])
    execution_command.main()
    assert len(called) == (0 if fault is None else 1)


def test_v2_omitted_enemy_heal_is_accounted_before_boundary_validation(monkeypatch):
    (result, _), commands = run(monkeypatch, history_version=2, healing='heal')
    assert result['error'] == 'validated reload boundary', result
    assert result['creature_history_enabled']
    assert result['creature_evidence'][0]['hp']['fat'] == 17
    assert result['creature_evidence'][0]['cursor'] == 8
    assert [c[0] for c in commands] == ['select_map_node', 'end_turn', 'end_turn']


def test_v2_unexplained_hp_assignment_does_not_reach_boundary_acceptance(monkeypatch):
    (result, samples), _ = run(monkeypatch, history_version=2, healing='hp_assignment')
    assert result['error'] == 'unmatched native creature event'
    assert samples == []
