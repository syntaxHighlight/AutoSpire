"""Saved assertions do not authorize branch skipping or consume opening events."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from autospire.replay.evidence.opening_rng import PLAYER_RNG_STREAMS, RUN_RNG_STREAMS
from autospire.replay.recovery.checkpoint import (
    validate_checkpoint_capture,
    validate_restored_checkpoint,
    validate_saved_checkpoint,
)

FIXTURE = Path(__file__).parents[2] / "fixtures/replay/checkpoint-validation/native-capture.json"


@pytest.fixture
def data():
    native = json.loads(FIXTURE.read_text())
    capture = native["capture"]
    saved = capture["saved_projection"]
    player = saved["players"][0]
    counters = {n: saved["rng"]["rngs"][n]["counter"] for n in RUN_RNG_STREAMS}
    counters.update({"player_" + n: player["rng"]["rngs"][n]["counter"] for n in PLAYER_RNG_STREAMS})
    # Contract source envelope corresponding to the fixed real native projection;
    # this is not presented as a captured recorder run or as a verified EntryProof.
    header = {
        "t": "header", "s": 42, "floor": 2, "act": 1, "replay_version": 6,
        "run_schema_version": 9, "seed": "restart-save-roundtrip-1",
        "build_id": "v0.111.0", "build_id_full": "v0.111.0+41cef1ea", "mod_version": "v1.0.17",
        "character": "IRONCLAD", "ascension": 0, "starting_max_hp": 80,
        "game_mode": "standard", "modifiers": [], "player_count": 1, "reloads": 1,
        "starting_deck": [{"c": i + 17, "id": kind, "up": 0} for i, kind in enumerate(
            ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"])],
        "starting_relics": ["BURNING_BLOOD", "WINGED_BOOTS"], "rng_state": counters,
    }
    resume = {"t": "resume", "s": 43, "floor": 2, "act": 1, "reloads": 1,
              "combat_id": "1.2:SLIMES_WEAK", "hp": 80, "gold": 99, "deck_size": 10,
              "rng_state": deepcopy(counters)}
    room = {"t": "room", "s": 46, "floor": 2, "act": 1, "kind": "combat", "coord": "0,1", "id": "SLIMES_WEAK"}

    def response(energy, *, restored):
        return {
            "type": "decision", "decision": "combat_play", "round": 1,
            "context": deepcopy(native["context"]),
            "autospire": {"revision": "test-new-revision" if restored else "test-old-revision"},
            "replay_evidence": {
                "checkpoint_version": 1, "checkpoint_epoch": 2 if restored else 1,
                "checkpoint_save_generation": capture["save_generation"],
                "checkpoint": None if restored else deepcopy(capture),
                "restored_checkpoint": deepcopy(native["receipt"]) if restored else None,
                "energy_player_ref": energy["player_ref"], "energy_pcs_ref": energy["pcs_ref"],
                "energy_combat_ref": energy["combat_ref"], "creature_combat_ref": energy["combat_ref"],
                "pending_energy_sets": [],
            },
        }

    return {"header": header, "resume": resume, "room": room,
            "before": response(native["before_energy"], restored=False),
            "after": response(native["after_energy"], restored=True),
            "build": capture["build_sha256"], "action": capture["capture_action_ordinal"]}


def validate(data):
    return validate_saved_checkpoint(data["header"], data["resume"], data["room"],
        data["before"]["replay_evidence"], expected_build_sha256=data["build"],
        expected_capture_action_ordinal=data["action"], expected_reload_count=1)


def test_fixed_native_saved_projection_and_receipt(data):
    proof = validate(data)
    result = validate_restored_checkpoint(proof, data["before"], data["after"])
    assert result.epoch == 2 and result.native_reload_count == 1
    assert result.saved.capture.capture_floor == 1
    assert result.saved.capture.entry_floor == 2
    assert result.saved.capture.schema_version == 20
    assert json.loads(result.saved.header_json)["run_schema_version"] == 9
    assert result.saved.requires_native_opening_rng is True
    assert len(proof.rng_counters) == 15
    assert proof.source_card_ids == tuple(range(17, 27))


def test_all_retained_records_and_json_are_immutable(data):
    proof = validate(data)
    result = validate_restored_checkpoint(proof, data["before"], data["after"])
    snapshot = proof.capture.saved_projection
    snapshot["players"][0]["gold"] = 999
    data["header"]["starting_deck"][0]["id"] = "WRONG"
    data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["gold"] = 999
    assert proof.capture.saved_projection["players"][0]["gold"] == 99
    assert json.loads(proof.header_json)["starting_deck"][0]["id"] == "STRIKE_IRONCLAD"
    assert json.loads(result.receipt_json)["saved_projection"]["players"][0]["gold"] == 99
    for record, field, value in [(proof, "expected_reload_count", 9), (proof.capture, "epoch", 9),
                                 (result, "epoch", 9)]:
        with pytest.raises(FrozenInstanceError):
            setattr(record, field, value)


@pytest.mark.parametrize("field,value", [
    ("epoch", True), ("epoch", 2), ("epoch", "1"), ("epoch", 1.0),
    ("capture_action_ordinal", 2), ("save_generation", 4), ("stage", "post_room"),
    ("schema_version", 9), ("schema_version", True), ("build_sha256", "0" * 64),
    ("save_sha256", "not-a-digest"), ("id", ""), ("entry_room_depth", 2),
    ("act", 2), ("entry_act", 2), ("floor", 2), ("entry_floor", 1),
    ("act_floor", 1), ("entry_act_floor", 3), ("entry_room_kind", "EVENT.NEOW"),
    ("point_type", "RestSite"), ("coord", {"col": False, "row": 1}),
    ("coord", {"col": 0, "row": 2}),
])
def test_capture_rejects_stale_or_wrong_typed_domain(data, field, value):
    data["before"]["replay_evidence"]["checkpoint"][field] = value
    with pytest.raises(ValueError, match="checkpoint:"):
        validate(data)


@pytest.mark.parametrize("field", [
    "id", "epoch", "capture_action_ordinal", "save_generation", "stage", "build_sha256",
    "save_sha256", "schema_version", "act", "floor", "act_floor", "coord", "point_type",
    "entry_room_kind", "entry_room_depth", "entry_act", "entry_floor", "entry_act_floor", "saved_projection",
])
def test_missing_capture_field_rejected(data, field):
    del data["before"]["replay_evidence"]["checkpoint"][field]
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("record,field,value", [
    ("header", "replay_version", 7), ("header", "replay_version", True),
    ("header", "run_schema_version", 20), ("header", "starting_max_hp", 79),
    ("header", "seed", "other"), ("header", "character", "REGENT"),
    ("header", "ascension", False), ("header", "ascension", 1),
    ("header", "player_count", True), ("header", "player_count", 2),
    ("header", "game_mode", "custom"), ("header", "modifiers", ["x"]),
    ("header", "mods", [{"affects_gameplay": False}]), ("header", "build_id_full", "v0.111.0+other"),
    ("header", "starting_relics", ["WINGED_BOOTS", "BURNING_BLOOD"]),
    ("resume", "hp", 79), ("resume", "hp", True), ("resume", "gold", 98),
    ("resume", "gold", "99"), ("resume", "gold", 99.0), ("resume", "deck_size", 9),
    ("resume", "reloads", 2), ("header", "reloads", 0), ("resume", "s", 42),
    ("room", "s", 43), ("room", "id", "OTHER"), ("room", "coord", "1,0"),
    ("room", "kind", "event"), ("room", "depth", True), ("room", "depth", 2),
    ("room", "floor", 1), ("resume", "combat_id", "1.1:SLIMES_WEAK"),
])
def test_supplied_source_mismatch_or_type_confusion_rejected(data, record, field, value):
    data[record][field] = value
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("record,field", [
    ("header", "starting_max_hp"), ("header", "starting_deck"), ("header", "rng_state"),
    ("header", "starting_relics"), ("header", "run_schema_version"), ("resume", "hp"),
    ("resume", "gold"), ("resume", "deck_size"), ("resume", "reloads"),
    ("resume", "combat_id"), ("room", "coord"), ("room", "floor"),
])
def test_missing_source_assertions_fail_closed(data, record, field):
    del data[record][field]
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("record", ["header", "resume", "room"])
def test_unknown_source_semantic_field_is_not_silently_ignored(data, record):
    data[record]["new_gameplay_state"] = {"value": 3}
    with pytest.raises(ValueError, match="unsupported source"):
        validate(data)


@pytest.mark.parametrize("change", ["missing", "wrong", "bool", "string", "float", "extra"])
def test_all_source_rng_streams_are_exact(data, change):
    rng = data["resume"]["rng_state"]
    if change == "missing":
        del rng["player_transformations"]
    elif change == "extra":
        rng["new_rng"] = 0
    else:
        rng["shuffle"] = {"wrong": 1, "bool": False, "string": "0", "float": 0.0}[change]
    with pytest.raises(ValueError, match="RNG"):
        validate(data)


@pytest.mark.parametrize("change", ["missing_word", "bool_word", "overflow", "missing_counter", "float_counter"])
def test_native_rng_state_must_be_complete_and_typed(data, change):
    row = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["rng"]["rngs"]["shuffle"]
    if change == "missing_word":
        del row["s0"]
    elif change == "missing_counter":
        del row["counter"]
    else:
        key, value = {"bool_word": ("s0", True), "overflow": ("s3", 2**64), "float_counter": ("counter", 0.0)}[change]
        row[key] = value
    with pytest.raises(ValueError, match="RNG"):
        validate(data)


@pytest.mark.parametrize("change", ["id", "duplicate_cid", "bool_cid", "missing_up", "float_up", "reorder", "unknown"])
def test_ordered_deck_identity_and_complete_metadata(data, change):
    deck = data["header"]["starting_deck"]
    if change == "id":
        deck[0]["id"] = "BASH"
    elif change == "duplicate_cid":
        deck[1]["c"] = deck[0]["c"]
    elif change == "bool_cid":
        deck[0]["c"] = True
    elif change == "missing_up":
        del deck[0]["up"]
    elif change == "float_up":
        deck[0]["up"] = 0.0
    elif change == "reorder":
        deck[0], deck[-1] = deck[-1], deck[0]
    else:
        deck[0]["new_cost"] = 0
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("amount", [0, 2])
def test_enchantment_and_upgrades_compare_serialized_schema_fields(data, amount):
    source = data["header"]["starting_deck"][0]
    native = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["deck"][0]
    source.update(up=1, enchantment="SHARP", amount=amount)
    native.update(current_upgrade_level=1, enchantment={"id": "ENCHANTMENT.SHARP", "amount": amount})
    assert validate(data).source_card_ids[0] == 17
    source["amount"] = 999
    with pytest.raises(ValueError, match="enchantment"):
        validate(data)


def test_source_absence_never_asserts_empty_potions_or_native_relic_state(data):
    native = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]
    native["potions"] = [{"id": "POTION.FIRE_POTION", "slot_index": 1}]
    native["relics"][1]["props"]["ints"][0]["value"] = 2
    proof = validate(data)
    assert proof.capture.saved_projection["players"][0] == native
    data["header"]["potions"] = []
    with pytest.raises(ValueError, match="unsupported source header"):
        validate(data)


@pytest.mark.parametrize("field,value", [
    ("schema_version", 9), ("pre_finished_room", {}), ("current_act_index", True),
    ("current_act_index", 1), ("visited_map_coords", []), ("num_reloads", 1),
    ("players", []), ("players", [{}, {}]), ("game_mode", "daily"),
])
def test_native_saved_domain_and_reload_are_bound(data, field, value):
    data["before"]["replay_evidence"]["checkpoint"]["saved_projection"][field] = value
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("owner,key", [("run", "odds"), ("run", "shared_relic_grab_bag"),
                                      ("player", "odds"), ("player", "relic_grab_bag"), ("player", "unlock_state")])
def test_full_hidden_save_fields_are_retained_not_reconstructed(data, owner, key):
    saved = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]
    target = saved if owner == "run" else saved["players"][0]
    del target[key]
    with pytest.raises(ValueError, match="hidden save state"):
        validate(data)


@pytest.mark.parametrize("field,value", [
    ("id", "foreign"), ("save_sha256", "0" * 64), ("old_epoch", 2), ("old_epoch", True),
    ("epoch", 1), ("epoch", "2"), ("native_reload_count", 2), ("native_reload_count", True),
    ("stage", "post_room"),
])
def test_receipt_is_exact_one_shot_restore(data, field, value):
    proof = validate(data)
    data["after"]["replay_evidence"]["restored_checkpoint"][field] = value
    with pytest.raises(ValueError):
        validate_restored_checkpoint(proof, data["before"], data["after"])


@pytest.mark.parametrize("field", ["id", "save_sha256", "old_epoch", "epoch", "stage", "saved_projection", "native_reload_count"])
def test_missing_receipt_fields_rejected(data, field):
    proof = validate(data)
    del data["after"]["replay_evidence"]["restored_checkpoint"][field]
    with pytest.raises(ValueError, match="receipt fields"):
        validate_restored_checkpoint(proof, data["before"], data["after"])


@pytest.mark.parametrize("field", ["odds", "shared_relic_grab_bag", "rng", "players"])
def test_receipt_cannot_replace_any_hidden_saved_state(data, field):
    proof = validate(data)
    data["after"]["replay_evidence"]["restored_checkpoint"]["saved_projection"][field] = {}
    with pytest.raises(ValueError, match="saved projection changed"):
        validate_restored_checkpoint(proof, data["before"], data["after"])


@pytest.mark.parametrize("field", ["energy_player_ref", "energy_pcs_ref", "creature_combat_ref"])
def test_restored_native_objects_cannot_reuse_old_epoch(data, field):
    proof = validate(data)
    data["after"]["replay_evidence"][field] = data["before"]["replay_evidence"][field]
    if field == "creature_combat_ref":
        data["after"]["replay_evidence"]["energy_combat_ref"] = data["before"]["replay_evidence"][field]
    with pytest.raises(ValueError, match="reused"):
        validate_restored_checkpoint(proof, data["before"], data["after"])


@pytest.mark.parametrize("field,value", [
    ("checkpoint_version", True), ("checkpoint_version", 2), ("checkpoint_epoch", 1),
    ("checkpoint_epoch", 2.0), ("checkpoint", {}), ("checkpoint_save_generation", 0),
    ("pending_energy_sets", ["pending"]), ("energy_combat_ref", "foreign"),
])
def test_restore_capability_domain_pending_and_generation(data, field, value):
    proof = validate(data)
    data["after"]["replay_evidence"][field] = value
    with pytest.raises(ValueError):
        validate_restored_checkpoint(proof, data["before"], data["after"])


def test_old_revision_and_changed_capture_rejected(data):
    proof = validate(data)
    original = data["after"]["autospire"]["revision"]
    data["after"]["autospire"]["revision"] = data["before"]["autospire"]["revision"]
    with pytest.raises(ValueError, match="reused"):
        validate_restored_checkpoint(proof, data["before"], data["after"])
    data["after"]["autospire"]["revision"] = original
    data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0]["gold"] = 999
    with pytest.raises(ValueError, match="capture changed"):
        validate_restored_checkpoint(proof, data["before"], data["after"])


def test_epoch_validation_never_consumes_new_initial_draws(data):
    proof = validate(data)
    data["after"]["replay_evidence"]["drawn_cards"] = [{"ref": f"new-{i}"} for i in range(5)]
    unchanged = deepcopy(data)
    result = validate_restored_checkpoint(proof, data["before"], data["after"])
    assert data == unchanged
    assert not hasattr(result, "draw_cursor")
    assert result.saved.requires_native_opening_rng


def test_capture_action_and_build_must_be_explicit_caller_expectations(data):
    ev = data["before"]["replay_evidence"]
    with pytest.raises(ValueError):
        validate_checkpoint_capture(ev, expected_build_sha256=data["build"], expected_capture_action_ordinal=True)
    with pytest.raises(ValueError):
        validate_checkpoint_capture(ev, expected_build_sha256="0" * 64, expected_capture_action_ordinal=data["action"])


def test_non_finite_or_non_json_native_projection_rejected(data):
    saved = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]
    saved["odds"] = {"x": float("nan")}
    with pytest.raises(ValueError, match="non-JSON"):
        validate(data)
    saved["odds"] = {"x": object()}
    with pytest.raises(ValueError, match="non-JSON"):
        validate(data)


@pytest.mark.parametrize("record,key,value", [
    ("header", "start_time", True), ("header", "mod_version", 17),
    ("header", "platform_type", {}), ("resume", "run_time", "30"),
    ("resume", "wall_clock", 1.0), ("room", "replay_depth_origin", False),
])
def test_optional_source_metadata_is_typed_but_not_native_time_equality(data, record, key, value):
    data[record][key] = value
    with pytest.raises(ValueError):
        validate(data)


def test_source_time_and_platform_are_not_native_save_clock_or_schema(data):
    native_start = data["before"]["replay_evidence"]["checkpoint"]["saved_projection"]["start_time"]
    data["header"].update(start_time=native_start + 1000, platform_type="steam", mod_version="v1.0.17")
    assert validate(data).capture.schema_version == 20


@pytest.mark.parametrize("point_type,room_type", [("Monster", "Elite"), ("Unknown", "Monster")])
def test_supplied_room_type_cannot_be_guessed_from_encounter(data, point_type, room_type):
    data["before"]["replay_evidence"]["checkpoint"]["point_type"] = point_type
    data["room"]["room_type"] = room_type
    with pytest.raises(ValueError, match="source room type"):
        validate(data)


def test_cross_act_source_total_floor_does_not_use_native_context_local_floor(data):
    cap = data["before"]["replay_evidence"]["checkpoint"]
    cap.update(act=2, entry_act=2, floor=18, entry_floor=19)
    cap["saved_projection"]["current_act_index"] = 1
    for key in ("header", "resume", "room"):
        data[key].update(act=2, floor=19)
    data["resume"]["combat_id"] = "2.19:SLIMES_WEAK"
    for key in ("before", "after"):
        data[key]["context"].update(act=2, floor=2)
    data["after"]["replay_evidence"]["restored_checkpoint"]["saved_projection"] = deepcopy(cap["saved_projection"])
    proof = validate(data)
    assert validate_restored_checkpoint(proof, data["before"], data["after"]).epoch == 2
    data["resume"]["floor"] = 2
    with pytest.raises(ValueError, match="entry location"):
        validate(data)


def test_duplicate_native_projection_numbers_do_not_treat_bool_as_int_in_receipt(data):
    proof = validate(data)
    data["after"]["replay_evidence"]["restored_checkpoint"]["saved_projection"]["current_act_index"] = False
    with pytest.raises(ValueError, match="saved projection changed"):
        validate_restored_checkpoint(proof, data["before"], data["after"])
