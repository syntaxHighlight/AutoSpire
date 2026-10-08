"""Raw-source plans preserve lineage; they do not claim native entry/load proof."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import autospire.replay.execution.restart_planning as execution_restart_planning
from autospire.replay.recovery.checkpoint_plan import (
    CombatRestartPlan,
    SourceRange,
    build_combat_restart_plan,
)

FIXTURE = Path(__file__).parents[2] / "fixtures/replay/checkpoint-plan"
MANIFEST = json.loads((FIXTURE / "manifest.json").read_text())


@pytest.fixture(params=MANIFEST, ids=lambda row: row["run_hash"][:4])
def source(request):
    row = request.param
    raw = gzip.decompress((FIXTURE / (row["run_hash"] + ".jsonl.gz")).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == row["decompressed_sha256"]
    events = [json.loads(line) for line in raw.splitlines()]
    first_input = 54 if row["resume_index"] == 43 else 665
    # Use the existing exact remap/deck/restart contract. Stop planning after
    # the target's first input, before later unsupported event reloads.
    branches, _ = execution_restart_planning.replay_restarts(deepcopy(events[: first_input + 1]))
    metadata = [value for _, value in branches]
    target = next(
        i for i, value in enumerate(metadata) if value["resume_sequence"] == row["resume_index"]
    )
    return {
        "raw": raw,
        "sha": row["decompressed_sha256"],
        "events": events,
        "index": row["resume_index"],
        "metadata": metadata[target],
        "earlier": metadata[:target],
    }


def build(source, *, events=None, metadata=None, earlier=None, mapper=None):
    raw = (
        source["raw"]
        if events is None
        else b"\n".join(json.dumps(e).encode() for e in events) + b"\n"
    )
    return build_combat_restart_plan(
        raw,
        expected_source_sha256=hashlib.sha256(raw).hexdigest(),
        resume_index=source["index"],
        restart_metadata=source["metadata"] if metadata is None else metadata,
        earlier_restart_metadata=source["earlier"] if earlier is None else earlier,
        checkpoint_card_mapper=mapper or execution_restart_planning.checkpoint_card_mapping,
    )


def test_actual_source_sha_and_exact_raw_ranges(source):
    plan = build(source)
    assert type(plan) is CombatRestartPlan and plan.source_sha256 == source["sha"]
    plan.require_source(source["raw"])
    r = plan.restart
    expected = (
        (19, 20, 27, 35, 41, 42, 43, 44, 45, 46, 47, 54)
        if source["index"] == 43
        else (621, 623, 633, 642, 648, 649, 650, 651, 652, 653, 655, 665)
    )
    assert (
        r.original_room_index,
        r.original_combat_start_index,
        r.original_first_input_index,
        r.interrupted_end_turn_index,
        r.exit_index,
        r.saved_header_index,
        r.resume_index,
        r.remap_index,
        r.saved_deck_index,
        r.resumed_room_index,
        r.resumed_combat_start_index,
        r.resumed_first_input_index,
    ) == expected
    assert (
        plan.rows(r.original_opening)
        == source["events"][r.original_room_index : r.original_first_input_index]
    )
    assert (
        plan.rows(r.abandoned_branch)
        == source["events"][r.original_first_input_index : r.exit_index]
    )
    assert plan.rows(r.saved_boundary) == source["events"][r.exit_index : r.resumed_room_index]
    assert (
        plan.rows(r.resumed_opening)
        == source["events"][r.resumed_room_index : r.resumed_first_input_index]
    )
    assert (
        plan.rows(r.interrupted_tail)
        == source["events"][r.interrupted_end_turn_index + 1 : r.exit_index]
    )
    assert plan.rows(plan.original_prefix) == source["events"][: r.original_first_input_index]
    assert plan.original_room == source["events"][r.original_room_index]
    assert plan.saved_header == source["events"][r.saved_header_index]
    assert plan.resume == source["events"][r.resume_index]
    assert plan.remap == source["events"][r.remap_index]
    assert plan.saved_deck == source["events"][r.saved_deck_index]
    assert plan.resumed_room == source["events"][r.resumed_room_index]
    assert r.metadata == source["metadata"]


def test_plan_never_claims_entry_or_native_execution(source):
    plan = build(source)
    assert not hasattr(plan, "entry_proof") and not hasattr(plan, "native_epoch")
    assert not hasattr(plan.restart, "executed")
    assert plan.restart.expected_reload_count == 1 + len(plan.earlier_reloads)
    if source["index"] == 650:
        earlier = plan.earlier_reloads[0]
        assert earlier.resume_index == 345 and earlier.exit_index == 343
        assert earlier.original_room_index == 282 and earlier.resumed_room_index == 348
        assert earlier.last_input_index == 340
        assert earlier.interrupted_end_turn_index is None  # Real last input is Defy.
        assert earlier.interrupted_tail is None
        assert [row["s"] for row in plan.rows(plan.original_prefix) if row["t"] == "resume"] == [
            345
        ]
        assert plan.row(622)["t"] == plan.row(654)["t"] == "power"
        assert plan.restart.resumed_combat_start_index == 655  # Preserve pre-opening power654.
    else:
        assert plan.earlier_reloads == ()


def test_all_rows_ranges_and_metadata_are_immutable(source):
    plan = build(source)
    original = deepcopy(plan.saved_header)
    header = plan.saved_header
    header["starting_deck"][0]["id"] = "BAD"
    decoded = plan.rows(plan.restart.resumed_opening)
    decoded[0]["id"] = "BAD"
    metadata = plan.restart.metadata
    metadata["card_mapping"].clear()
    source["metadata"]["card_mapping"].clear()
    source["events"][plan.restart.saved_header_index]["starting_deck"].clear()
    assert plan.saved_header == original
    assert plan.restart.card_mapping and plan.restart.metadata["card_mapping"]
    assert plan.rows(plan.restart.resumed_opening)[0].get("id") != "BAD"
    for record, name, value in [
        (plan, "source_sha256", "0" * 64),
        (plan.restart, "exit_index", 1),
        (plan.original_prefix, "stop", 0),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(record, name, value)


def test_binding_rejects_same_sequence_mutated_row_or_changed_bytes(source):
    plan = build(source)
    events = deepcopy(source["events"])
    events[plan.restart.resume_index]["ms"] += 1  # Same s/index, different exact source row.
    with pytest.raises(ValueError, match="digest changed"):
        plan.require_source(b"\n".join(json.dumps(e).encode() for e in events))
    with pytest.raises(ValueError, match="digest changed"):
        plan.require_source(source["raw"] + b"\n")


@pytest.mark.parametrize(
    "fault",
    [
        "missing_sequence",
        "duplicate_sequence",
        "boolean_sequence",
        "wrong_room",
        "wrong_coord",
        "wrong_act",
        "wrong_floor",
        "nested_room",
        "wrong_run",
        "death_exit",
        "game_over_exit",
        "zero_hp_exit",
        "combat_end",
        "death_row",
        "unknown_tail",
        "player_turn_tail",
        "wrong_round",
        "boolean_end_round",
        "wrong_attempt",
        "wrong_tail_location",
        "late_manual_input",
        "missing_first_input",
        "nonexact_remap",
        "duplicate_remap",
        "boolean_remap",
        "wrong_remap",
        "wrong_saved_deck",
        "wrong_deck_order",
        "duplicate_draw",
        "wrong_opening_enemy",
        "changed_opening_rng",
        "missing_opening_rng",
        "saved_rng_mismatch",
        "wrong_reload_count",
        "unexpected_header",
        "gap_prefix",
        "wrong_both_coords",
        "boss_map_point",
    ],
)
def test_source_contradictions_fail_closed(source, fault):
    events = deepcopy(source["events"])
    plan = build(source)
    r = plan.restart
    if fault == "missing_sequence":
        del events[r.exit_index - 1]
    elif fault == "duplicate_sequence":
        events[r.resume_index]["s"] = r.resume_index - 1
    elif fault == "boolean_sequence":
        events[r.resume_index]["s"] = True
    elif fault == "wrong_room":
        events[r.resumed_room_index]["id"] = "OTHER"
    elif fault == "wrong_coord":
        events[r.resumed_room_index]["coord"] = "4,1"
    elif fault == "wrong_act":
        events[r.saved_header_index]["act"] = 2
    elif fault == "wrong_floor":
        events[r.original_room_index]["floor"] += 1
    elif fault == "nested_room":
        events[r.original_room_index]["depth"] = events[r.resumed_room_index]["depth"] = 2
    elif fault == "wrong_run":
        events[r.saved_header_index]["seed"] = "different"
    elif fault == "death_exit":
        events[r.exit_index]["terminal_reason"] = "death"
    elif fault == "game_over_exit":
        events[r.exit_index]["is_game_over"] = True
    elif fault == "zero_hp_exit":
        events[r.exit_index]["hp"] = 0
    elif fault == "combat_end":
        events[r.exit_index - 1]["t"] = "combat_end"
    elif fault == "death_row":
        events[r.exit_index - 1]["t"] = "death"
    elif fault == "unknown_tail":
        events[r.exit_index - 1]["t"] = "unsupported_callback"
    elif fault == "player_turn_tail":
        events[r.interrupted_tail.start]["side"] = "player"
    elif fault == "wrong_round":
        events[r.interrupted_tail.start]["n"] += 1
    elif fault == "boolean_end_round":
        events[r.interrupted_end_turn_index]["n"] = True
    elif fault == "wrong_attempt":
        events[r.resumed_combat_start_index]["attempt_id"] += 1
    elif fault == "wrong_tail_location":
        events[r.exit_index - 1]["floor"] += 1
    elif fault == "late_manual_input":
        events[r.exit_index - 1] = {**events[r.original_first_input_index], "s": r.exit_index - 1}
    elif fault == "missing_first_input":
        events[r.original_first_input_index]["auto"] = True
    elif fault == "nonexact_remap":
        events[r.remap_index]["exact"] = False
    elif fault == "duplicate_remap":
        events[r.remap_index]["cards"][1]["from"] = events[r.remap_index]["cards"][0]["from"]
    elif fault == "boolean_remap":
        events[r.remap_index]["cards"][0]["from"] = True
    elif fault == "wrong_remap":
        events[r.remap_index]["cards"][0]["to"] += 10000
    elif fault == "wrong_saved_deck":
        events[r.saved_deck_index]["cards"][0]["up"] += 1
    elif fault == "wrong_deck_order":
        events[r.saved_header_index]["starting_deck"].reverse()
        events[r.saved_deck_index]["cards"].reverse()
    elif fault == "duplicate_draw":
        draws = [
            i
            for i in range(r.resumed_room_index, r.resumed_first_input_index)
            if events[i]["t"] == "draw"
        ]
        events[draws[1]]["c"] = events[draws[0]]["c"]
    elif fault == "wrong_opening_enemy":
        events[r.resumed_combat_start_index]["enemies"][0]["hp"] += 1
    elif fault == "changed_opening_rng":
        events[r.resumed_combat_start_index]["rng_state"]["up_front"] += 1
    elif fault == "missing_opening_rng":
        del events[r.original_combat_start_index]["rng_state"]["up_front"]
    elif fault == "saved_rng_mismatch":
        events[r.saved_header_index]["rng_state"]["up_front"] += 1
    elif fault == "wrong_reload_count":
        events[r.resume_index]["reloads"] += 1
    elif fault == "unexpected_header":
        events[r.original_room_index - 1]["t"] = "header"
    elif fault == "gap_prefix":
        events[1]["t"] = "gap"
    elif fault == "wrong_both_coords":
        events[r.original_room_index]["coord"] = events[r.resumed_room_index]["coord"] = "255,1"
    elif fault == "boss_map_point":
        original_map = next(
            x
            for x in reversed(events[: r.original_room_index])
            if x["t"] == "map" and x["act"] == events[r.original_room_index]["act"]
        )
        next(
            n for n in original_map["nodes"] if n["coord"] == events[r.original_room_index]["coord"]
        )["kind"] = "boss"
    with pytest.raises(ValueError):
        build(source, events=events)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_resume",
        "wrong_exit",
        "wrong_boundary",
        "wrong_room",
        "wrong_mapping",
        "boolean_mapping",
        "unvalidated_precision",
    ],
)
def test_caller_metadata_must_bind_exact_raw_records(source, fault):
    metadata = deepcopy(source["metadata"])
    if fault == "wrong_resume":
        metadata["resume_sequence"] += 1
    elif fault == "wrong_exit":
        metadata["exit_sequence"] -= 1
    elif fault == "wrong_boundary":
        metadata["discard_from_sequence"] -= 1
    elif fault == "wrong_room":
        metadata["room"] = "OTHER"
    elif fault == "wrong_mapping":
        metadata["card_mapping"][next(iter(metadata["card_mapping"]))] += 10000
    elif fault == "boolean_mapping":
        metadata["card_mapping"][next(iter(metadata["card_mapping"]))] = True
    elif fault == "unvalidated_precision":
        metadata["mapping_origin"] = "checkpoint_order"
    with pytest.raises(ValueError):
        build(source, metadata=metadata)


def test_missing_or_wrong_earlier_lineage_is_not_canonicalized_away(source):
    if not source["earlier"]:
        with pytest.raises(ValueError, match="earlier reload lineage"):
            build(source, earlier=[source["metadata"]])
    else:
        for earlier in [[], source["earlier"] * 2, [source["metadata"]]]:
            with pytest.raises(ValueError):
                build(source, earlier=earlier)


def test_hash_and_indices_cannot_be_supplied_as_loose_aliases(source):
    kwargs = dict(
        resume_index=source["index"],
        restart_metadata=source["metadata"],
        earlier_restart_metadata=source["earlier"],
        checkpoint_card_mapper=execution_restart_planning.checkpoint_card_mapping,
    )
    with pytest.raises(ValueError, match="SHA mismatch"):
        build_combat_restart_plan(source["raw"], expected_source_sha256="0" * 64, **kwargs)
    for index in [True, -1, len(source["events"]), source["index"] + 1]:
        with pytest.raises(ValueError):
            build_combat_restart_plan(
                source["raw"],
                expected_source_sha256=source["sha"],
                **{**kwargs, "resume_index": index},
            )
    with pytest.raises(ValueError, match="duplicate JSON field"):
        raw = source["raw"].replace(b'"s":0', b'"s":0,"s":0', 1)
        # The recorder fixture uses compact JSON; make the duplicate explicitly if whitespace differs.
        if raw == source["raw"]:
            raw = source["raw"].replace(b'"s": 0', b'"s": 0,"s":0', 1)
        build_combat_restart_plan(
            raw, expected_source_sha256=hashlib.sha256(raw).hexdigest(), **kwargs
        )


def test_mapping_contract_is_reused_and_cannot_return_wrong_or_boolean_cids(source):
    calls = []

    def spy(previous, deck, remap):
        calls.append((deepcopy(previous), deepcopy(deck), deepcopy(remap)))
        return execution_restart_planning.checkpoint_card_mapping(previous, deck, remap)

    plan = build(source, mapper=spy)
    assert len(calls) == len(plan.earlier_reloads) + 1
    assert dict(plan.restart.card_mapping) == source["metadata"]["card_mapping"]

    def wrong(previous, deck, remap):
        mapped = execution_restart_planning.checkpoint_card_mapping(previous, deck, remap)
        mapped[next(iter(mapped))] = True
        return mapped

    with pytest.raises(ValueError):
        build(source, mapper=wrong)


def test_invalid_decoded_range_and_boolean_row_index_are_rejected(source):
    plan = build(source)
    for span in [
        SourceRange(-1, 2),
        SourceRange(2, 1),
        SourceRange(True, 2),
        SourceRange(0, len(plan.source_rows_json) + 1),
    ]:
        with pytest.raises(ValueError):
            plan.rows(span)
    for index in [True, -1, len(plan.source_rows_json)]:
        with pytest.raises(ValueError):
            plan.row(index)
