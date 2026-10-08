"""Generic cleanup proof uses caller-owned identities, never creature name guesses."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.effect_cleanup import bind_effect_history, prove_effect_removals


def state(count=4):
    return {
        "player": {"character": "IRONCLAD"},
        "replay_evidence": {"energy_player_ref": "player-ref", "creature_events": []},
        "autospire": {
            "enemies": [{"kind": "MONSTER.SAME_KIND", "ref": "enemy-a"},
                        {"kind": "MONSTER.SAME_KIND", "ref": "enemy-b"}],
            "pets": [{"kind": "MONSTER.OTHER_ALLY", "ref": "ally"}],
            "effects": [{"kind": f"POWER.OTHER_EFFECT_{i}", "ref": f"effect-{i}",
                         "owner": ["enemy-a", "enemy-b", "ally", "player"][i % 4],
                         "amount": i + 2} for i in range(count)],
        },
    }


BINDINGS = {13: "enemy-a", 14: "enemy-b", 15: "ally"}


def removals(value, *, semantics="process_teardown"):
    result = []
    for i, effect in enumerate(value["autospire"]["effects"]):
        owner = effect["owner"]
        row = {"t": "power_lost", "s": 100 + i, "act": 2, "floor": 21,
               "id": effect["kind"].split(".", 1)[1], "n": -effect["amount"],
               "amount": 0, "tgt": "IRONCLAD" if owner == "player" else
               "OTHER_ALLY" if owner == "ally" else "SAME_KIND"}
        if owner != "player":
            row["tgt_cid"] = next(cid for cid, ref in BINDINGS.items() if ref == owner)
        if semantics == "combat_retirement":
            row["post_combat"] = True
        result.append(row)
    return result


@pytest.mark.parametrize("count", [0, 1, 2, 4, 7])
@pytest.mark.parametrize("semantics", ["process_teardown", "combat_retirement"])
def test_any_effect_count_and_amount_with_distinct_same_kind_creatures(count, semantics):
    before = state(count)
    after = deepcopy(before)
    if semantics == "combat_retirement":
        after["autospire"]["effects"] = []
    receipt = prove_effect_removals(removals(before, semantics=semantics), before, after,
        bindings=BINDINGS, semantics=semantics, act=2, floor=21)
    assert len(receipt) == count
    assert all(r["native_event_consumed"] is False for r in receipt)
    assert all(r["observed_removal_hook"] is False for r in receipt)
    assert {r["live_power"]["ref"] for r in receipt} == {
        e["ref"] for e in before["autospire"]["effects"]}


@pytest.mark.parametrize("fault", ["amount", "swapped_actor", "unknown_actor", "duplicate",
    "mixed_event", "dead", "post_combat", "wrong_floor", "duplicate_effect", "missing_effect",
    "effect_changed", "effect_retired", "aliased_binding", "explicit_null"])
def test_teardown_rejects_contradictions_and_never_changes_state(fault):
    before = state()
    after = deepcopy(before)
    rows, bindings = removals(before), dict(BINDINGS)
    if fault == "amount":
        rows[0]["n"] -= 1
    elif fault == "swapped_actor":
        rows[0]["tgt_cid"] = 14
    elif fault == "unknown_actor":
        rows[0]["tgt_cid"] = 99
    elif fault == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif fault == "mixed_event":
        rows.append({"t": "hit", "s": 200})
    elif fault in {"dead", "post_combat"}:
        rows[0][fault] = True
    elif fault == "wrong_floor":
        rows[0]["floor"] += 1
    elif fault == "duplicate_effect":
        before["autospire"]["effects"].append(deepcopy(before["autospire"]["effects"][0]))
    elif fault == "missing_effect":
        before["autospire"]["effects"].pop(0)
    elif fault == "effect_changed":
        after["autospire"]["effects"][0]["amount"] += 1
    elif fault == "effect_retired":
        after["autospire"]["effects"].pop(0)
    elif fault == "aliased_binding":
        bindings[13] = bindings[14]
    else:
        rows[-1]["tgt_cid"] = None
    original = deepcopy((before, after, rows, bindings))
    with pytest.raises(ValueError):
        prove_effect_removals(rows, before, after, bindings=bindings,
                              semantics="process_teardown", act=2, floor=21)
    assert (before, after, rows, bindings) == original


def test_retirement_requires_actual_missing_projection():
    before = state(1)
    with pytest.raises(ValueError, match="did not retire"):
        prove_effect_removals(removals(before, semantics="combat_retirement"), before, before,
            bindings=BINDINGS, semantics="combat_retirement", act=2, floor=21)


def power_rows():
    source = [{"t": "power", "s": i, "act": 2, "floor": 21, "id": "OTHER_POWER",
               "n": delta, "amount": amount, "src": "effect", "tgt": "SAME_KIND",
               "tgt_cid": 13} for i, delta, amount in [(1, 2, 2), (2, 3, 5)]]
    native = [{"event": "power", "cursor": i - 1, "combat_ref": "combat", "act": 2,
               "floor": 21, "power_kind": "POWER.OTHER_POWER", "power_ref": "power-ref",
               "n": delta, "amount_after": str(amount), "actor_ref": None,
               "target_ref": "enemy-a", "target_kind": "MONSTER.SAME_KIND",
               "target_is_player": False, "player_ref": "player-ref"}
              for i, delta, amount in [(1, 2, 2), (2, 3, 5)]]
    effect = {"kind": "POWER.OTHER_POWER", "ref": "power-ref", "owner": "enemy-a", "amount": 5}
    return source, native, effect


def test_ordered_multiple_power_updates_bind_live_amount_without_search():
    source, native, effect = power_rows()
    bindings, receipt = bind_effect_history(source, native, effect, BINDINGS, domain="combat")
    assert bindings == BINDINGS
    assert receipt == {"source_power_sequence": 2, "native_power_cursor": 1}


@pytest.mark.parametrize("fault", ["amount", "swapped_actor", "history_count", "order", "domain"])
def test_power_history_rejects_missing_changed_or_ambiguous_updates(fault):
    source, native, effect = power_rows()
    if fault == "amount":
        native[0]["amount_after"] = "9"
    elif fault == "swapped_actor":
        native[0]["target_ref"] = "enemy-b"
    elif fault == "history_count":
        source.pop(0)
    elif fault == "order":
        native.reverse()
    else:
        native[0]["combat_ref"] = "foreign"
    with pytest.raises(ValueError):
        bind_effect_history(source, native, effect, BINDINGS, domain="combat")


@pytest.mark.parametrize("character", ["SILENT", "DEFECT", "REGENT", "OTHER_CHARACTER"])
def test_player_teardown_uses_stable_character_without_any_native_power_history(character):
    before = state(4)
    before["player"].pop("character")
    before["autospire"]["character"] = "CHARACTER." + character
    row = removals(state(4))[-1]
    row["tgt"] = character
    assert not before["replay_evidence"]["creature_events"]
    proof = prove_effect_removals([row], before, bindings=BINDINGS,
        semantics="process_teardown", act=2, floor=21)
    assert proof[0]["native_creature_ref"] == "player-ref"
    row["tgt"] = "WRONG_CHARACTER"
    with pytest.raises(ValueError, match="player target"):
        prove_effect_removals([row], before, bindings=BINDINGS,
            semantics="process_teardown", act=2, floor=21)


def actual_external_cleanup():
    import gzip
    import hashlib
    import json
    from pathlib import Path

    from autospire.game.wire import decision_response

    fixture = Path(__file__).parents[2] / "fixtures/replay/external-combat-checkpoint"
    provenance = json.loads((fixture / "provenance.json").read_text())
    frame_bytes = (fixture / "native.json").read_bytes()
    assert hashlib.sha256(frame_bytes).hexdigest() == provenance["native_fixture_sha256"]
    frame = decision_response(json.loads(frame_bytes)["action1947-after-before-exit1954"])
    raw = gzip.decompress((fixture / provenance["source_fixture"]).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == provenance["source_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    opening = rows[1917]
    enemies = frame["autospire"]["enemies"]
    bindings = {recorded["cid"]: actual["ref"]
                for recorded, actual in zip(opening["enemies"], enemies, strict=True)}
    return rows[1917:1951], frame, rows[1951:1954], bindings


def test_actual_external_power_history_completes_missing_ally_binding():
    from autospire.replay.evidence.effect_cleanup import complete_cleanup_bindings

    source, frame, removals, enemy_only = actual_external_cleanup()
    original = deepcopy(enemy_only)
    mapping, receipts = complete_cleanup_bindings(source, frame, removals, enemy_only,
        domain=frame["replay_evidence"]["creature_combat_ref"])
    assert enemy_only == original
    assert len(mapping) == len(enemy_only) + 1
    assert len(receipts) == 1
    assert receipts[0]["native_creature_ref"] == frame["autospire"]["pets"][0]["ref"]
    assert receipts[0]["native_event_consumed"] is False
    assert len(prove_effect_removals(removals, frame, bindings=mapping,
        semantics="process_teardown", act=2, floor=24)) == 3


@pytest.mark.parametrize("fault", ["wrong_owner", "same_kind_ambiguity", "missing_history",
                                    "different_cid", "wrong_native_amount", "wrong_native_n",
                                    "wrong_native_target", "wrong_domain"])
def test_cleanup_binding_cannot_guess_omitted_ally_identity(fault):
    from autospire.replay.evidence.effect_cleanup import complete_cleanup_bindings

    source, frame, removals, mapping = actual_external_cleanup()
    domain = frame["replay_evidence"]["creature_combat_ref"]
    pet = frame["autospire"]["pets"][0]
    effect = next(e for e in frame["autospire"]["effects"] if e["owner"] == pet["ref"])
    if fault == "wrong_owner":
        effect["owner"] = frame["autospire"]["enemies"][0]["ref"]
    elif fault == "same_kind_ambiguity":
        other_pet, other_effect = deepcopy(pet), deepcopy(effect)
        other_pet["ref"] = "other-pet"
        other_effect.update(ref="other-effect", owner="other-pet")
        frame["autospire"]["pets"].append(other_pet)
        frame["autospire"]["effects"].append(other_effect)
    elif fault == "missing_history":
        frame["replay_evidence"]["creature_events"] = [e for e in
            frame["replay_evidence"]["creature_events"] if e.get("power_ref") != effect["ref"]]
    elif fault == "different_cid":
        removals[0]["tgt_cid"] = 999
    elif fault == "wrong_native_amount":
        next(e for e in frame["replay_evidence"]["creature_events"]
             if e.get("power_ref") == effect["ref"])["amount_after"] = "999"
    elif fault == "wrong_native_n":
        next(e for e in frame["replay_evidence"]["creature_events"]
             if e.get("power_ref") == effect["ref"])["n"] = 999
    elif fault == "wrong_native_target":
        next(e for e in frame["replay_evidence"]["creature_events"]
             if e.get("power_ref") == effect["ref"])["target_ref"] = "swapped-target"
    else:
        frame["replay_evidence"]["creature_combat_ref"] = "foreign"
    with pytest.raises(ValueError):
        complete_cleanup_bindings(source, frame, removals, mapping,
            domain=domain)


def test_existing_binding_conflict_remains_rejected_by_shared_removal_proof():
    from autospire.replay.evidence.effect_cleanup import complete_cleanup_bindings

    source, frame, removals, mapping = actual_external_cleanup()
    mapping[removals[0]["tgt_cid"]] = "other-ref"
    completed, receipts = complete_cleanup_bindings(source, frame, removals, mapping,
        domain=frame["replay_evidence"]["creature_combat_ref"])
    assert completed == mapping and receipts == []
    with pytest.raises(ValueError, match="creature kind mismatch"):
        prove_effect_removals(removals, frame, bindings=completed,
            semantics="process_teardown", act=2, floor=24)
