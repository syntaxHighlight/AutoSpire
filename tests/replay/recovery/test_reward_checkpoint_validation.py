"""Pure saved/ready validation from one real bounded native restore, not recovery."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from autospire.replay.recovery.reward_checkpoint import (
    validate_restored_reward_checkpoint,
    validate_reward_checkpoint_capture,
    validate_saved_reward_checkpoint,
)
from autospire.replay.recovery.reward_restart_plan import plan_reward_restart

F = Path(__file__).parents[2] / "fixtures/replay/reward-checkpoint-validation"
PROVENANCE = json.loads((F / "provenance.json").read_text())
FIXTURE_BYTES = (F / "54316-native.json").read_bytes()
assert hashlib.sha256(FIXTURE_BYTES).hexdigest() == PROVENANCE["fixture_sha256"]
FRAMES = json.loads(FIXTURE_BYTES)
RAW = gzip.decompress((F / PROVENANCE["raw_fixture"]).read_bytes())
assert hashlib.sha256(RAW).hexdigest() == PROVENANCE["raw_source_sha256"]
PLAN = plan_reward_restart(RAW, source_sha256=PROVENANCE["raw_source_sha256"],
                           resume_sequence=PROVENANCE["resume_sequence"],
                           allow_unknown_environment=True)
BUILD = PROVENANCE["native_build_sha256"]
ACTION = PROVENANCE["capture_action_ordinal"]


def saved(state=None, plan=PLAN, raw=RAW):
    return validate_saved_reward_checkpoint(plan, raw, state or deepcopy(FRAMES["source-667"]),
                                            expected_build_sha256=BUILD,
                                            expected_capture_action_ordinal=ACTION)


def ready(after=None, before=None, value=None):
    return validate_restored_reward_checkpoint(value or saved(),
                                               before or deepcopy(FRAMES["source-672"]),
                                               after or deepcopy(FRAMES["after-restore"]))


def set_path(value, path, new):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = new


def test_actual_save_and_native_ready_are_separate_phases_and_domains():
    value, result = saved(), ready()
    assert value.capture.floor == PLAN.resume["floor"]
    assert PLAN.original_room_index < PLAN.saved_header_index
    assert value.snapshot.source_card_ids == tuple(c["c"] for c in PLAN.saved_deck["cards"])
    assert dict(value.snapshot.rng_counters)["player_rewards"] == 54
    assert result.ready_projection["players"][0]["rng"]["rngs"]["rewards"]["counter"] == 66
    assert result.epoch == value.capture.epoch + 1
    assert result.player_ref != result.player_creature_ref != value.capture.player_creature_ref
    assert not value.snapshot.source_potions_verified  # v6 omitted inventory is unknown, not empty.
    assert value.saved_player["potions"] == [{"id": "POTION.WEAK_POTION", "slot_index": 0}]
    assert result.ready_state["replay_evidence"]["creature_combat_ref"] is None
    assert result.ready_state["replay_evidence"]["energy_combat_ref"] is not None
    assert result.ready_state["replay_evidence"]["reward_checkpoint_ready"]["ready"] is True
    assert not hasattr(result, "entry_proof") and not hasattr(result, "consumer_cursors")


@pytest.mark.parametrize("change", ["missing_word", "bool_word", "overflow", "missing_counter", "float_counter", "extra_stream"])
def test_shared_saved_rng_validation_retains_exact_native_contract(change):
    state = deepcopy(FRAMES["source-667"])
    streams = state["replay_evidence"]["checkpoint"]["saved_projection"]["rng"]["rngs"]
    row = streams["shuffle"]
    if change == "missing_word":
        del row["s0"]
    elif change == "missing_counter":
        del row["counter"]
    elif change == "extra_stream":
        streams["unknown"] = deepcopy(row)
    else:
        key, value = {"bool_word": ("s0", True), "overflow": ("s3", 2**64), "float_counter": ("counter", 0.0)}[change]
        row[key] = value
    with pytest.raises(ValueError, match="RNG"):
        saved(state)


def test_legitimate_abandoned_branch_and_native_offer_controls_are_preserved():
    before = deepcopy(FRAMES["source-672"])
    assert before["player"]["gold"] == 77 != saved().saved_player["gold"]
    assert any(x["kind"] == "RELIC.FESTIVE_POPPER" for x in before["autospire"]["relics"])
    result = ready(before=before)
    assert result.ready_state["player"]["gold"] == 51
    assert result.ready_projection["num_reloads"] == 1
    assert not result.ready_state["replay_evidence"]["reward_checkpoint_ready"]["original_offer_completed"]
    assert [x["command"]["action"] for x in result.ready_state["autospire"]["legal_actions"]
            if x["tokens"][-1] == result.card_reward_ref] == ["take_reward"]


def test_immutable_json_retains_all_hidden_state_and_returns_independent_copies():
    original = deepcopy(FRAMES["source-667"])
    value = saved(original)
    after = deepcopy(FRAMES["after-restore"])
    result = ready(after=after, value=value)
    original["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["gold"] = 999
    after["replay_evidence"]["restored_checkpoint"]["reward_ready_projection"]["rng"].clear()
    value.capture.metadata["saved_projection"]["players"].clear()
    result.receipt["reward_ready_projection"]["players"].clear()
    value.saved_player["unlock_state"].clear()
    result.ready_state["autospire"]["rewards"].clear()
    assert value.saved_player["gold"] == 51
    assert value.saved_player["unlock_state"]["number_of_runs"] == 999999999
    assert result.ready_projection["rng"]["rngs"]
    assert len(result.ready_state["autospire"]["rewards"]) == 3
    with pytest.raises(FrozenInstanceError):
        result.epoch = 99


@pytest.mark.parametrize("path,new", [
    (["checkpoint_version"], True),
    (["checkpoint_version"], 1),
    (["checkpoint_epoch"], 2),
    (["checkpoint_save_generation"], 20),
    (["checkpoint", "capture_action_ordinal"], True),
    (["checkpoint", "stage"], "pre_room"),
    (["checkpoint", "capture_kind"], "SaveRun"),
    (["checkpoint", "build_sha256"], "a" * 64),
    (["checkpoint", "save_sha256"], "invalid"),
    (["checkpoint", "schema_version"], True),
    (["checkpoint", "original_save_completed"], 1),
    (["checkpoint", "original_ending_completed"], False),
    (["checkpoint", "player_ref"], FRAMES["source-667"]["replay_evidence"]["checkpoint"]["player_creature_ref"]),
    (["checkpoint", "entry_floor"], 15),
    (["checkpoint", "coord", "row"], True),
    (["checkpoint", "saved_projection", "pre_finished_room", "is_pre_finished"], 1),
    (["checkpoint", "saved_projection", "pre_finished_room", "parent_event_id"], "EVENT.NEOW"),
    (["checkpoint", "saved_projection", "pre_finished_room", "reward_proportion"], True),
    (["checkpoint", "saved_projection", "players", 0, "odds"], None),
    (["checkpoint", "saved_projection", "players", 0, "potions", 0, "slot_index"], True),
    (["checkpoint", "saved_projection", "players", 0, "rng", "rngs", "rewards", "s0"], 2**64),
])
def test_capture_rejects_wrong_type_caller_stage_domain_or_generation(path, new):
    ev = deepcopy(FRAMES["source-667"]["replay_evidence"])
    set_path(ev, path, new)
    with pytest.raises(ValueError):
        validate_reward_checkpoint_capture(ev, expected_build_sha256=BUILD,
                                           expected_capture_action_ordinal=ACTION)


@pytest.mark.parametrize("path,new", [
    (["decision"], "card_select"),
    (["context", "floor"], True),
    (["context", "room_type"], "Monster"),
    (["replay_evidence", "energy_player_ref"], "foreign"),
    (["replay_evidence", "potion_use_owner_ref"], "foreign"),
    (["replay_evidence", "creature_combat_ref"], "foreign"),
    (["replay_evidence", "reward_checkpoint_ready"], {}),
    (["replay_evidence", "pending_turn_end_cards"], [{"status": "faulted"}]),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "current_hp"], 35),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "gold"], 52),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "deck", 0, "current_upgrade_level"], True),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "deck", 15, "enchantment", "amount"], 2.5),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "relics", 0, "id"], "RELIC.FESTIVE_POPPER"),
    (["replay_evidence", "checkpoint", "saved_projection", "players", 0, "rng", "rngs", "rewards", "counter"], 55),
    (["replay_evidence", "checkpoint", "saved_projection", "rng", "seed"], "foreign"),
    (["replay_evidence", "checkpoint", "saved_projection", "num_reloads"], 1),
    (["replay_evidence", "reward_offers", 0, "cards", 0, "kind"], "CARD.ANGER"),
    (["replay_evidence", "reward_offers", 0, "cards", 0, "upgrade"], False),
    (["autospire", "rewards", 2, "enabled"], 1),
    (["autospire", "legal_actions", 5, "command", "args", "reward_index"], True),
])
def test_saved_rejects_source_native_resource_and_original_offer_contradictions(path, new):
    state = deepcopy(FRAMES["source-667"])
    set_path(state, path, new)
    with pytest.raises(ValueError):
        saved(state)


@pytest.mark.parametrize("path,new", [
    (["decision"], "combat_play"),
    (["replay_evidence", "checkpoint_epoch"], 1),
    (["replay_evidence", "checkpoint_version"], True),
    (["replay_evidence", "checkpoint_save_generation"], 18),
    (["replay_evidence", "checkpoint"], {}),
    (["replay_evidence", "restored_checkpoint", "id"], "foreign"),
    (["replay_evidence", "restored_checkpoint", "save_sha256"], "a" * 64),
    (["replay_evidence", "restored_checkpoint", "old_epoch"], True),
    (["replay_evidence", "restored_checkpoint", "native_reload_count"], 2),
    (["replay_evidence", "restored_checkpoint", "saved_projection", "players", 0, "gold"], 77),
    (["replay_evidence", "restored_checkpoint", "reward_ready_projection", "players", 0, "gold"], 77),
    (["replay_evidence", "restored_checkpoint", "reward_ready_projection", "players", 0, "unlock_state", "number_of_runs"], 0),
    (["replay_evidence", "reward_checkpoint_ready", "ready"], 1),
    (["replay_evidence", "reward_checkpoint_ready", "original_offer_completed"], True),
    (["replay_evidence", "reward_checkpoint_ready", "offer_input_wait_completed"], True),
    (["replay_evidence", "reward_checkpoint_ready", "player_ref"], FRAMES["source-667"]["replay_evidence"]["checkpoint"]["player_ref"]),
    (["replay_evidence", "reward_checkpoint_ready", "run_ref"], "foreign"),
    (["replay_evidence", "reward_checkpoint_ready", "reward_refs", 0], "foreign"),
    (["replay_evidence", "pending_energy_sets"], [1]),
    (["replay_evidence", "pending_turn_end_cards"], [1]),
    (["replay_evidence", "pending_blocked_auto"], [1]),
    (["replay_evidence", "pending_creature_death_transitions"], [1]),
    (["replay_evidence", "pending_selection_cause"], {}),
    (["player", "gold"], 77),
    (["autospire", "cards", 0, "kind"], "CARD.ANGER"),
    (["autospire", "cards", 15, "enchantment", "amount"], True),
    (["autospire", "potions", 0, "index"], False),
    (["replay_evidence", "reward_offers", 0, "cards", 0, "kind"], "CARD.ANGER"),
])
def test_ready_rejects_wrong_receipt_new_scope_resource_or_pending(path, new):
    after = deepcopy(FRAMES["after-restore"])
    set_path(after, path, new)
    with pytest.raises(ValueError):
        ready(after)


def test_changed_source_digest_and_forged_plan_metadata_do_not_bind_by_sequence_alone():
    with pytest.raises(ValueError, match="digest"):
        saved(raw=RAW + b"\n")
    with pytest.raises(ValueError, match="plan metadata"):
        saved(plan=replace(PLAN, old_offer_index=PLAN.old_offer_index + 1))


def test_restore_checks_old_generation_and_live_offer_without_waiving_branch_obligations():
    before = deepcopy(FRAMES["source-672"])
    before["replay_evidence"]["checkpoint_save_generation"] += 1
    with pytest.raises(ValueError, match="generation"):
        ready(before=before)
    before = deepcopy(FRAMES["source-672"])
    before["replay_evidence"]["reward_checkpoint_ready"] = {"ready": True}
    with pytest.raises(ValueError, match="live native Offer"):
        ready(before=before)


@pytest.mark.parametrize("fault", ["duplicate_card", "old_card", "old_gold", "old_relic"])
def test_new_epoch_permanent_cards_and_entire_reward_set_must_be_fresh(fault):
    after = deepcopy(FRAMES["after-restore"])
    obs, ev = after["autospire"], after["replay_evidence"]
    if fault == "duplicate_card":
        obs["cards"][1]["ref"] = obs["cards"][0]["ref"]
    elif fault == "old_card":
        obs["cards"][0]["ref"] = FRAMES["source-667"]["autospire"]["cards"][0]["ref"]
    else:
        index = 0 if fault == "old_gold" else 1
        oldref = FRAMES["source-667"]["autospire"]["rewards"][index]["ref"]
        obs["rewards"][index]["ref"] = oldref
        ev["reward_checkpoint_ready"]["reward_refs"][index] = oldref
    with pytest.raises(ValueError, match="reused|scope"):
        ready(after)


def test_finite_fractional_enchantment_is_not_rejected_as_an_integer_schema():
    # Source-derived variant, not a claim that this variant was replayed natively.
    rows = [json.loads(line) for line in RAW.splitlines()]
    for row in rows:
        for key in ("cards", "starting_deck", "final_deck"):
            for card in row.get(key, []):
                if card.get("enchantment") == "SWIFT":
                    card["amount"] = 2.5
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    plan = plan_reward_restart(raw, source_sha256=hashlib.sha256(raw).hexdigest(),
                               resume_sequence=PLAN.resume_index, allow_unknown_environment=True)
    state = deepcopy(FRAMES["source-667"])
    state["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["deck"][15]["enchantment"]["amount"] = 2.5
    assert saved(state, plan=plan, raw=raw).saved_player["deck"][15]["enchantment"]["amount"] == 2.5


@pytest.mark.parametrize("amount", [True, float("nan"), float("inf"), -1])
def test_unknown_or_nonfinite_native_enchantment_never_passes(amount):
    state = deepcopy(FRAMES["source-667"])
    state["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["deck"][15]["enchantment"]["amount"] = amount
    with pytest.raises(ValueError):
        saved(state)


def test_v7_source_still_needs_matching_native_evidence():
    manifest = json.loads((F.parent / "reward-checkpoint-source-manifest.json").read_text())[1]
    raw = gzip.decompress((F.parent / manifest["fixture"]).read_bytes())
    plan = plan_reward_restart(raw, source_sha256=manifest["source_sha256"],
                               resume_sequence=manifest["resume_sequence"], allow_unknown_environment=True)
    with pytest.raises(ValueError, match="source saved location mismatch"):
        saved(plan=plan, raw=raw)


@pytest.mark.parametrize("frame", ["source-667", "after-restore"])
def test_missing_pending_proof_does_not_mean_idle(frame):
    state = deepcopy(FRAMES[frame])
    del state["replay_evidence"]["pending_selection_cause"]
    with pytest.raises(ValueError, match="pending selection"):
        saved(state) if frame == "source-667" else ready(state)


def test_future_reward_identity_cannot_alias_owned_set_even_with_same_ref_lists():
    state = deepcopy(FRAMES["after-restore"])
    ev = state["replay_evidence"]
    reward = state["autospire"]["rewards"][0]
    reward["ref"] = ev["reward_checkpoint_ready"]["reward_set_ref"]
    ev["reward_checkpoint_ready"]["reward_refs"][0] = reward["ref"]
    with pytest.raises(ValueError, match="scope"):
        ready(state)


@pytest.mark.parametrize("key", [
    "energy_player_ref", "energy_pcs_ref", "energy_combat_ref", "creature_combat_ref",
    "potion_use_owner_ref", "potion_use_player_ref", "potion_use_run_ref",
])
def test_abandoned_branch_cannot_replace_original_actor_domains(key):
    before = deepcopy(FRAMES["source-672"])
    before["replay_evidence"][key] = "foreign-object"
    with pytest.raises(ValueError, match="actor|domain|PCS"):
        ready(before=before)


@pytest.mark.parametrize("new_kind,old_kind", [
    ("card", "creature"), ("card", "reward"), ("card", "potion"),
    ("reward", "card"), ("reward", "creature"), ("reward", "potion"),
    ("set", "card"), ("set", "reward"),
])
def test_new_objects_cannot_reuse_old_identity_of_a_different_kind(new_kind, old_kind):
    old = FRAMES["source-667"]
    previous = {
        "creature": old["replay_evidence"]["energy_player_ref"],
        "reward": old["autospire"]["rewards"][0]["ref"],
        "card": old["autospire"]["cards"][0]["ref"],
        "potion": old["autospire"]["potions"][0]["ref"],
    }[old_kind]
    state = deepcopy(FRAMES["after-restore"])
    owned = state["replay_evidence"]["reward_checkpoint_ready"]
    if new_kind == "card":
        state["autospire"]["cards"][0]["ref"] = previous
    elif new_kind == "reward":
        state["autospire"]["rewards"][0]["ref"] = previous
        owned["reward_refs"][0] = previous
    else:
        owned["reward_set_ref"] = previous
    with pytest.raises(ValueError, match="reused|scope"):
        ready(state)


def test_shared_source_snapshot_freezes_inputs_and_opaque_native_projection():
    original = deepcopy(FRAMES["source-667"])
    validation = saved(original)
    proof = validation.snapshot
    before = proof.saved_projection_json
    original["replay_evidence"]["checkpoint"]["saved_projection"]["players"].clear()
    proof.saved_projection["players"][0]["rng"].clear()
    assert proof.saved_projection_json == before
    assert proof.saved_projection["players"][0]["rng"]["rngs"]
    assert json.loads(proof.header_json) == PLAN.saved_header
    assert json.loads(proof.resume_json) == PLAN.resume
    assert json.loads(proof.source_deck_json) == PLAN.saved_deck["cards"]
    assert not proof.source_potions_verified
    with pytest.raises(FrozenInstanceError):
        proof.expected_reload_count = 999
