"""Pure source plans retain completed and abandoned branches without native claims."""

import gzip
import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from autospire.replay.recovery.reward_restart_plan import (
    RewardSourceRange,
    plan_reward_restart,
)

F = Path(__file__).parents[2] / "fixtures/replay"
MANIFEST = json.loads((F / "reward-checkpoint-source-manifest.json").read_text())


def source(version=6):
    record = next(r for r in MANIFEST if r["recorder_version"] == version)
    path = F / record["fixture"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["compressed_sha256"]
    raw = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == record["source_sha256"]
    return raw, record


def plan(raw, record, **kw):
    return plan_reward_restart(
        raw,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        resume_sequence=record["resume_sequence"],
        listed_build=record["listed_build"],
        allow_unknown_environment=True,
        **kw,
    )


def changed(version, mutate):
    raw, record = source(version)
    rows = [json.loads(line) for line in raw.splitlines()]
    mutate(rows, record["resume_sequence"])
    return b"".join((json.dumps(r) + "\n").encode() for r in rows), record


def test_repeated_source_planning_decodes_raw_only_once(monkeypatch):
    import autospire.replay.recovery.reward_restart_plan as planning

    raw, record = source()
    raw += b"\n\n\n"  # A distinct byte key, independent of earlier tests.
    decode = planning._decode
    calls = []

    def counted(value):
        calls.append(value)
        return decode(value)

    monkeypatch.setattr(planning, "_decode", counted)
    first = plan(raw, record)
    for _ in range(3):
        current = plan(raw, record)
        current.require_source(raw)
        assert current == first
    assert len(calls) == 1


def test_reused_plan_preserves_isolation_and_checks_every_cache_key():
    from dataclasses import replace

    raw, record = source()
    first = plan(raw, record)
    first.saved_header["starting_deck"].clear()
    assert plan(raw, record).saved_header["starting_deck"]
    with pytest.raises(ValueError, match="source rows changed"):
        replace(first, source_rows_json=first.source_rows_json[:-1]).require_source(raw)
    with pytest.raises(ValueError, match="source digest"):
        first.require_source(raw + b"\n")
    for overrides in (
        {"allow_unknown_environment": False},
        {"resume_sequence": first.resume_index + 1},
        {"resume_sequence": True},
        {"source_sha256": "0" * 64},
    ):
        options = dict(source_sha256=first.source_sha256, resume_sequence=first.resume_index,
                       listed_build=record["listed_build"], allow_unknown_environment=True)
        with pytest.raises(ValueError):
            plan_reward_restart(raw, **(options | overrides))
    other = plan_reward_restart(raw, **(options | {"listed_build": "v0.0.0"}))
    assert other.listed_build == "v0.0.0" and other != first


@pytest.mark.parametrize("version", [6, 7])
def test_real_completed_reward_save_structure_keeps_complete_raw_branch(version):
    raw, record = source(version)
    value = plan(raw, record)
    value.require_source(raw)
    assert value.row(value.combat_end_index)["result"] == "victory"
    assert value.resume["combat_id"] == value.row(value.combat_end_index)["combat_id"]
    assert value.new_offer["decision_type"] == "card_reward"
    assert [e["t"] for e in value.rows(value.saved_boundary)] == [
        "header",
        "resume",
        "remap",
        "deck",
    ]
    assert value.row(value.exit_index)["terminal_reason"] == "left_run"
    assert value.original_room["s"] < value.row(value.combat_end_index)["s"] < value.old_offer["s"]
    assert value.eligibility_version == (2 if version == 6 else 1)
    assert value.environment == ("unknown" if version == 6 else "declared_unmodified")
    assert value.potions is None if version == 6 else value.potions[0]["id"] == "RADIANT_TINCTURE"
    assert value.new_offer_index < len(value.source_rows_json) - 1
    assert not hasattr(value, "native_restored")


def test_54316_abandoned_real_gold_and_relic_effects_remain_separate_from_saved_stage():
    raw, record = source()
    value = plan(raw, record)
    assert (
        value.combat_end_index,
        value.old_offer_index,
        value.exit_index,
        value.resume_index,
        value.new_offer_index,
    ) == (666, 667, 672, 674, 677)
    assert [e["t"] for e in value.rows(value.abandoned_rewards)] == [
        "decision",
        "gold",
        "resolve",
        "relic",
        "resolve",
    ]
    assert value.resume["gold"] == 51 and value.row(668)["gold"] == 77
    assert value.row(670)["id"] == "FESTIVE_POPPER"
    assert "FESTIVE_POPPER" not in value.saved_header["starting_relics"]
    assert value.saved_header["rng_state"]["player_rewards"] == 54
    assert value.rows(value.restored_callbacks) == []


def test_plan_and_returned_nested_values_are_immutable():
    raw, record = source()
    value = plan(raw, record)
    value.saved_header["starting_deck"][0]["id"] = "FORGED"
    value.old_offer["options"].clear()
    assert value.saved_header["starting_deck"][0]["id"] == "STRIKE_SILENT"
    assert len(value.old_offer["options"]) == 3
    with pytest.raises(FrozenInstanceError):
        value.resume_index = 0
    with pytest.raises(ValueError, match="invalid source range"):
        value.rows(RewardSourceRange(True, 1))
    with pytest.raises(ValueError, match="digest"):
        value.require_source(raw + b"\n")


@pytest.mark.parametrize("omit_all_pairs", [False, True])
def test_partial_remap_retains_uncertainty_with_complete_ordered_saved_deck(omit_all_pairs):
    def mutate(rows, ri):
        remap = rows[ri + 1]
        remap["exact"] = False
        remap["ambiguous"] = len(remap["cards"]) if omit_all_pairs else 2
        if omit_all_pairs:
            remap.pop("cards")
        else:
            remap["cards"] = remap["cards"][2:]

    raw, record = changed(6, mutate)
    value = plan(raw, record)
    assert value.row(value.remap_index)["exact"] is False
    assert len(value.card_mapping) == len(value.saved_deck["cards"])
    value.require_source(raw)


@pytest.mark.parametrize("fault", ["wrong_pair", "duplicate", "foreign_from", "foreign_to",
                                   "changed_deck", "negative_ambiguous", "boolean_ambiguous"])
def test_partial_remap_does_not_relax_deck_or_recorded_pair_consistency(fault):
    def mutate(rows, ri):
        remap = rows[ri + 1]
        remap.update(exact=False, ambiguous=2)
        remap["cards"] = remap["cards"][2:]
        if fault == "wrong_pair":
            remap["cards"][0]["to"], remap["cards"][1]["to"] = (
                remap["cards"][1]["to"], remap["cards"][0]["to"])
        elif fault == "duplicate":
            remap["cards"][1] = remap["cards"][0].copy()
        elif fault == "foreign_from":
            remap["cards"][0]["from"] = 99999
        elif fault == "foreign_to":
            remap["cards"][0]["to"] = 99999
        elif fault == "changed_deck":
            rows[ri - 1]["starting_deck"][0]["up"] += 1
            rows[ri + 2]["cards"][0]["up"] += 1
        elif fault == "negative_ambiguous":
            remap["ambiguous"] = -1
        else:
            remap["ambiguous"] = True

    raw, record = changed(6, mutate)
    with pytest.raises(ValueError):
        plan(raw, record)


@pytest.mark.parametrize(
    "fault",
    [
        "untyped_exact",
        "partial_remap",
        "duplicate_remap",
        "wrong_pair",
        "boolean_cid",
        "deck_order",
        "deck_enchantment",
        "header_deck",
        "deck_size",
        "rng",
        "rng_bool",
        "hp",
        "gold_bool",
        "reload",
        "identity",
        "floor",
        "death",
        "gameover",
        "combat_result",
        "combat_identity",
        "room_id",
        "nested",
        "new_room",
        "offer_order",
        "offer_content",
        "offer_flags",
        "offer_count",
        "offer_id",
        "body_potions",
        "header_null_potions",
        "unsupported_prefix",
        "source_sequence",
    ],
)
def test_mutations_of_real_v6_source_fail_closed(fault):
    def mutate(rows, ri):
        h, resume, remap, deck, offer = (rows[ri + offset] for offset in (-1, 0, 1, 2, 3))
        if fault == "untyped_exact":
            remap["exact"] = 0
        elif fault == "partial_remap":
            remap["cards"].pop()
        elif fault == "duplicate_remap":
            remap["cards"][1] = remap["cards"][0].copy()
        elif fault == "wrong_pair":
            remap["cards"][0]["to"] += 1
        elif fault == "boolean_cid":
            remap["cards"][0]["from"] = True
        elif fault == "deck_order":
            h["starting_deck"].reverse()
            deck["cards"].reverse()
        elif fault == "deck_enchantment":
            h["starting_deck"][15]["amount"] += 1
            deck["cards"][15]["amount"] += 1
        elif fault == "header_deck":
            h["starting_deck"][0]["up"] += 1
        elif fault == "deck_size":
            resume["deck_size"] += 1
        elif fault == "rng":
            resume["rng_state"]["player_rewards"] += 1
        elif fault == "rng_bool":
            h["rng_state"]["combat_targets"] = True
            resume["rng_state"]["combat_targets"] = True
        elif fault == "hp":
            resume["hp"] = 1000
        elif fault == "gold_bool":
            resume["gold"] = True
        elif fault == "reload":
            resume["reloads"] += 1
        elif fault == "identity":
            h["seed"] = "FOREIGN"
        elif fault == "floor":
            resume["floor"] += 1
        elif fault == "death":
            rows[ri - 2]["terminal_reason"] = "death"
        elif fault == "gameover":
            rows[ri - 2]["is_game_over"] = True
        elif fault == "combat_result":
            rows[666]["result"] = "loss"
        elif fault == "combat_identity":
            resume["combat_id"] = "FOREIGN"
        elif fault == "room_id":
            rows[500]["id"] = "FOREIGN"
        elif fault == "nested":
            rows[500]["depth"] = 2
        elif fault == "new_room":
            rows[670]["t"] = "room"
        elif fault == "offer_order":
            offer["options"].reverse()
        elif fault == "offer_content":
            offer["options"][0]["option_id"] = "DEFEND_SILENT"
        elif fault == "offer_flags":
            offer["options"][0]["selectable"] = 1
        elif fault == "offer_count":
            offer["n_selectable"] = True
        elif fault == "offer_id":
            offer["decision_id"] = rows[667]["decision_id"]
        elif fault == "body_potions":
            h["potions"] = []
            resume["potions"] = [{"slot": 0, "id": "WEAK_POTION"}]
        elif fault == "header_null_potions":
            h["potions"] = None
        elif fault == "unsupported_prefix":
            rows[670]["t"] = "play"
        elif fault == "source_sequence":
            offer["s"] += 1

    raw, record = changed(6, mutate)
    with pytest.raises(ValueError):
        plan(raw, record)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_mods",
        "missing_header_potions",
        "missing_body_potions",
        "gameplay_mod",
        "slot",
        "inventory_disagreement",
    ],
)
def test_v7_recorded_inventory_and_environment_are_strict(fault):
    def mutate(rows, ri):
        h, resume = rows[ri - 1], rows[ri]
        if fault == "missing_mods":
            h.pop("mods")
        elif fault == "missing_header_potions":
            h.pop("potions")
        elif fault == "missing_body_potions":
            resume.pop("potions")
        elif fault == "gameplay_mod":
            h["mods"][0]["affects_gameplay"] = True
        elif fault == "slot":
            resume["potions"][0]["slot"] = True
        elif fault == "inventory_disagreement":
            resume["potions"][0]["id"] = "FIRE_POTION"

    raw, record = changed(7, mutate)
    with pytest.raises(ValueError):
        plan(raw, record)


def test_v6_unknown_environment_requires_explicit_existing_admission_opt_in():
    raw, record = source()
    with pytest.raises(ValueError, match="unknown_environment"):
        plan_reward_restart(raw, source_sha256=record["source_sha256"], resume_sequence=674)


def test_duplicate_json_fields_and_unbound_sha_reject():
    raw, record = source()
    duplicate = raw.replace(b'"s":0', b'"s":0,"s":0', 1)
    if duplicate == raw:
        duplicate = raw.replace(b'"s": 0', b'"s": 0,"s":0', 1)
    assert duplicate != raw
    with pytest.raises(ValueError, match="duplicate JSON"):
        plan(duplicate, record)
    with pytest.raises(ValueError, match="digest"):
        plan_reward_restart(raw, source_sha256="0" * 64, resume_sequence=674)


def test_body_only_v6_inventory_is_known_and_returned_by_value():
    raw, record = changed(
        6, lambda rows, ri: rows[ri].update(potions=[{"slot": 0, "id": "WEAK_POTION"}])
    )
    value = plan(raw, record)
    assert value.potions == [{"slot": 0, "id": "WEAK_POTION"}]
    value.potions[0]["id"] = "FORGED"
    assert value.potions[0]["id"] == "WEAK_POTION"


def test_new_offer_cannot_reuse_an_old_offer_instance():
    raw, record = changed(
        6,
        lambda rows, ri: rows[ri + 3]["options"][0].update(
            instance_id=rows[667]["options"][0]["instance_id"]
        ),
    )
    with pytest.raises(ValueError, match="aliases earlier"):
        plan(raw, record)


def test_unordered_remap_rows_still_bind_the_exact_ordered_deck():
    raw, record = changed(6, lambda rows, ri: rows[ri + 1]["cards"].reverse())
    value = plan(raw, record)
    assert value.card_mapping[0] == (1, 113)


def test_nonfinite_source_is_not_a_typed_json_snapshot():
    raw, record = source()
    raw = raw.replace(b'"gold":51', b'"gold":NaN', 1)
    if b"NaN" not in raw:
        raw = raw.replace(b'"gold": 51', b'"gold": NaN', 1)
    assert b"NaN" in raw
    with pytest.raises(ValueError, match="nonfinite"):
        plan(raw, record)


@pytest.mark.parametrize("field,value", [("seed", None), ("seed", ""), ("ascension", True)])
def test_typed_run_identity_is_not_inferred(field, value):
    def mutate(rows, ri):
        for row in rows:
            if row["t"] == "header":
                row[field] = value

    raw, record = changed(6, mutate)
    with pytest.raises(ValueError):
        plan(raw, record)


def test_v6_explicit_empty_inventory_is_distinct_from_missing_telemetry():
    raw, record = changed(6, lambda rows, ri: rows[ri].update(potions=[]))
    assert plan(raw, record).potions == []
