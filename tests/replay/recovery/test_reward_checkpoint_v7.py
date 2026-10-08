"""One actual v7 restore and explicitly synthetic v6-derived schema variants."""

import gzip
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.replay.recovery.reward_checkpoint import (
    validate_restored_reward_checkpoint,
    validate_saved_reward_checkpoint,
)
from autospire.replay.recovery.reward_restart_plan import plan_reward_restart

F = Path(__file__).parents[2] / "fixtures/replay/reward-checkpoint-validation"
PROVENANCE = json.loads((F / "provenance.json").read_text())
FRAMES = json.loads((F / "54316-native.json").read_bytes())
RAW = gzip.decompress((F / PROVENANCE["raw_fixture"]).read_bytes())
BUILD = PROVENANCE["native_build_sha256"]
ACTION = PROVENANCE["capture_action_ordinal"]
V7 = F.parent / "reward-checkpoint-v7"
V7_PROVENANCE = json.loads((V7 / "provenance.json").read_text())
V7_BYTES = (V7 / "b82-native.json").read_bytes()
assert hashlib.sha256(V7_BYTES).hexdigest() == V7_PROVENANCE["fixture_sha256"]
V7_FRAMES = json.loads(V7_BYTES)
V7_RAW = gzip.decompress((V7 / V7_PROVENANCE["raw_fixture"]).read_bytes())
assert hashlib.sha256(V7_RAW).hexdigest() == V7_PROVENANCE["raw_source_sha256"]
V7_PLAN = plan_reward_restart(V7_RAW, source_sha256=V7_PROVENANCE["raw_source_sha256"],
                              resume_sequence=V7_PROVENANCE["resume_sequence"])


def actual_saved(state=None):
    return validate_saved_reward_checkpoint(
        V7_PLAN, V7_RAW, state or deepcopy(V7_FRAMES["source-309"]),
        expected_build_sha256=V7_PROVENANCE["native_build_sha256"],
        expected_capture_action_ordinal=V7_PROVENANCE["capture_action_ordinal"])


def actual_ready(state=None):
    return validate_restored_reward_checkpoint(
        actual_saved(), deepcopy(V7_FRAMES["source-310-before-restore"]),
        state or deepcopy(V7_FRAMES["after-restore"]))


def test_actual_v7_saved_and_ready_bind_known_inventory_and_fresh_native_domains():
    value, result = actual_saved(), actual_ready()
    assert V7_PROVENANCE["kind"] == "actual_single_native_capture"
    assert value.snapshot.source_potions_verified
    assert value.saved_player["potions"] == [{"id": "POTION.RADIANT_TINCTURE", "slot_index": 0}]
    assert value.saved_player["max_potion_slot_count"] == 2
    assert value.saved_player["current_hp"] == 46
    assert value.saved_player["gold"] == 39
    assert result.epoch == value.capture.epoch + 1
    assert result.player_ref != value.capture.player_ref
    assert result.ready_projection["players"][0]["deck"] == value.saved_player["deck"]
    assert result.ready_projection["players"][0]["potions"] == value.saved_player["potions"]
    assert V7_PLAN.saved_header["mods"]  # Declared non-gameplay, not proven absent.
    assert all(m["affects_gameplay"] is False for m in V7_PLAN.saved_header["mods"])


@pytest.mark.parametrize("fault", ["added_floor", "potion_slot", "potion_kind", "gold"])
def test_actual_v7_save_rejects_native_resource_mismatch(fault):
    state = deepcopy(V7_FRAMES["source-309"])
    player = state["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]
    if fault == "added_floor":
        player["deck"][0]["floor_added_to_deck"] += 1
    elif fault == "potion_slot":
        player["potions"][0]["slot_index"] = 1
    elif fault == "potion_kind":
        player["potions"][0]["id"] = "POTION.FIRE_POTION"
    else:
        player["gold"] += 1
    with pytest.raises(ValueError):
        actual_saved(state)


@pytest.mark.parametrize("fault", ["potions", "unlock_state", "pending"])
def test_actual_v7_ready_keeps_saved_resources_profile_and_pending_gate(fault):
    state = deepcopy(V7_FRAMES["after-restore"])
    evidence = state["replay_evidence"]
    player = evidence["restored_checkpoint"]["reward_ready_projection"]["players"][0]
    if fault == "potions":
        player["potions"] = []
    elif fault == "unlock_state":
        player["unlock_state"]["number_of_runs"] = 0
    else:
        evidence["pending_energy_sets"] = [{}]
    with pytest.raises(ValueError):
        actual_ready(state)


def synthetic():
    """Preserve all actual native state; add explicitly synthetic source telemetry."""
    original = plan_reward_restart(RAW, source_sha256=hashlib.sha256(RAW).hexdigest(),
                                   resume_sequence=PROVENANCE["resume_sequence"],
                                   allow_unknown_environment=True)
    native = FRAMES["source-667"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]
    floors = {card["c"]: actual["floor_added_to_deck"]
              for card, actual in zip(original.saved_deck["cards"], native["deck"])}
    floors.update({old: floors[new] for old, new in original.card_mapping})
    rows = [json.loads(line) for line in RAW.splitlines()]
    potions = [{"slot": i} for i in range(native["max_potion_slot_count"])]
    for potion in native["potions"]:
        potions[potion["slot_index"]]["id"] = potion["id"].split(".")[1]
    relics = []
    for row in rows:
        for key in ("cards", "starting_deck", "final_deck"):
            for card in row.get(key, []):
                if "c" in card:
                    card["added_floor"] = floors.get(card["c"], 1)
        if row["t"] == "header":
            row.update(replay_version=7, mods=[], potions=deepcopy(potions),
                       harmony_owners=[], full_console=False)
            relics = [{"id": kind} for kind in row["starting_relics"]]
            row["relics"] = deepcopy(relics)
        if row["t"] == "resume":
            row.update(potions=deepcopy(potions), relics=deepcopy(relics))
    return rows


def saved(rows=None, state=None):
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows or synthetic())
    plan = plan_reward_restart(raw, source_sha256=hashlib.sha256(raw).hexdigest(),
                               resume_sequence=PROVENANCE["resume_sequence"])
    return validate_saved_reward_checkpoint(plan, raw, state or deepcopy(FRAMES["source-667"]),
                                            expected_build_sha256=BUILD,
                                            expected_capture_action_ordinal=ACTION)


def test_synthetic_v7_requires_known_full_slot_inventory_and_native_resources():
    value = saved()
    assert value.plan.saved_header["replay_version"] == 7
    assert value.snapshot.source_potions_verified
    assert value.saved_player == FRAMES["source-667"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]
    result = validate_restored_reward_checkpoint(value, deepcopy(FRAMES["source-672"]),
                                                deepcopy(FRAMES["after-restore"]))
    assert result.epoch == 2
    assert result.ready_projection["players"][0]["potions"] == value.saved_player["potions"]


@pytest.mark.parametrize("fault", ["missing_potions", "empty_slots", "unknown_potion_field",
                                   "missing_relics", "relic_counter", "wrong_relics",
                                   "wrong_added_floor", "harmony_type", "console_type"])
def test_v7_telemetry_is_explicit_and_never_ignored(fault):
    rows = synthetic()
    header, resume = rows[PROVENANCE["resume_sequence"] - 1:PROVENANCE["resume_sequence"] + 1]
    if fault == "missing_potions":
        del header["potions"]
    elif fault == "empty_slots":
        header["potions"] = resume["potions"] = []
    elif fault == "unknown_potion_field":
        header["potions"][0]["counter"] = resume["potions"][0]["counter"] = 1
    elif fault == "missing_relics":
        del resume["relics"]
    elif fault == "relic_counter":
        resume["relics"][0]["counter"] = 1
    elif fault == "wrong_relics":
        resume["relics"].reverse()
    elif fault == "wrong_added_floor":
        for row in rows:
            for key in ("cards", "starting_deck", "final_deck"):
                for card in row.get(key, []):
                    if "added_floor" in card:
                        card["added_floor"] += 1
    elif fault == "harmony_type":
        header["harmony_owners"] = [True]
    else:
        header["full_console"] = 0
    with pytest.raises(ValueError):
        saved(rows)


def test_non_gameplay_mod_declaration_does_not_bypass_source_console_or_resources():
    rows = synthetic()
    for row in rows:
        if row["t"] == "header":
            row["mods"] = [{"id": "example", "version": "1", "source": "modsdirectory",
                            "affects_gameplay": False}]
    assert saved(rows).snapshot.source_potions_verified
    state = deepcopy(FRAMES["source-667"])
    state["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["gold"] += 1
    with pytest.raises(ValueError, match="resources mismatch"):
        saved(rows, state)
    for row in rows:
        if row["t"] == "header":
            row["mods"][0]["affects_gameplay"] = True
    with pytest.raises(ValueError, match="gameplay_mod"):
        saved(rows)


def test_known_potion_kind_and_slot_must_match_native_save():
    state = deepcopy(FRAMES["source-667"])
    state["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["potions"][0]["id"] = "POTION.FIRE_POTION"
    with pytest.raises(ValueError, match="potion inventory mismatch"):
        saved(state=state)


def test_partial_v7_preserves_unresolved_lineage_without_selecting_a_candidate(monkeypatch):
    import autospire.replay.recovery.reward_checkpoint as module

    rows = synthetic()
    original = saved(rows)
    groups = defaultdict(list)
    for card in original.plan.row(original.plan.entry_deck_index)["cards"]:
        groups[json.dumps({k: v for k, v in card.items() if k != "c"}, sort_keys=True)].append(card["c"])
    ambiguous = next(ids[:3] for ids in groups.values() if len(ids) >= 3)
    remap = rows[PROVENANCE["resume_sequence"] + 1]
    remap["cards"] = [pair for pair in remap["cards"] if pair["from"] not in ambiguous]
    remap["exact"] = False
    remap["ambiguous"] = 3
    value = saved(rows)
    audit = value.source_lineage_audit
    assert audit["mode"] == "saved_epoch_rebind"
    assert audit["physical_lineage_unresolved"]
    assert audit["selected_candidate"] is None
    assert audit["candidate_count"] == len(audit["candidates"]) == 6
    assert value.snapshot.source_card_ids == original.snapshot.source_card_ids
    assert value.saved_player == original.saved_player
    enumerate_original = module.enumerate_remap_candidates

    def reversed_candidates(*args, **kwargs):
        result = enumerate_original(*args, **kwargs)
        return replace(result, mappings=tuple(reversed(result.mappings)))

    monkeypatch.setattr(module, "enumerate_remap_candidates", reversed_candidates)
    reversed_value = saved(rows)
    assert reversed_value.snapshot.source_card_ids == value.snapshot.source_card_ids
    assert reversed_value.source_lineage_audit["candidates"] == tuple(reversed(audit["candidates"]))
    assert reversed_value.source_lineage_audit["selected_candidate"] is None
    expected_ready = validate_restored_reward_checkpoint(
        original, deepcopy(FRAMES["source-672"]), deepcopy(FRAMES["after-restore"]))
    for validation in (value, reversed_value):
        ready = validate_restored_reward_checkpoint(validation, deepcopy(FRAMES["source-672"]),
                                                    deepcopy(FRAMES["after-restore"]))
        assert ready.ready_projection == expected_ready.ready_projection


def test_partial_v7_over_budget_does_not_reach_native_save_validation():
    rows = synthetic()
    remap = rows[PROVENANCE["resume_sequence"] + 1]
    remap.update(cards=[], exact=False)
    with pytest.raises(ValueError, match="exceeds budget"):
        saved(rows)
