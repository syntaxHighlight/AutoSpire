"""Complete recorded identity lineages preserve objects and lifetime exclusions."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

import autospire.replay.execution.restart_planning as execution_restart_planning
from autospire.replay.evidence import deck_identity as identity

ROOT = Path(__file__).parents[3]
ACTUAL = json.loads((ROOT / "tests/fixtures/replay/deck-identity-in-process.json").read_text())
PRE_NAVIGATION = json.loads((ROOT / "tests/fixtures/replay/deck-identity-pre-navigation.json").read_text())


def test_captured_reward_exit_proves_pre_navigation_without_input_or_journal_changes():
    state = copy.deepcopy(PRE_NAVIGATION["native_state"])
    before = identity.frozen(state)
    assert "round" not in state and state["decision"] == "reward_screen"
    assert PRE_NAVIGATION["creature_consumer_cursor"] == len(state["replay_evidence"]["creature_events"])
    assert PRE_NAVIGATION["gold_consumer_cursor"] == len(state["replay_evidence"]["gold_changes"])
    identity.require_pre_navigation_boundary(state, PRE_NAVIGATION["following_room"],
                                             PRE_NAVIGATION["owned_recovered_room_json"])
    assert identity.frozen(state) == before


@pytest.mark.parametrize("fault", ["no_exit", "exit_args", "wrong_room", "missing_room", "room_act_bool",
                                   "room_floor_float", "new_combat", "false_round", "card_reward"])
def test_captured_pre_navigation_rejects_unowned_or_non_stable_boundary(fault):
    state = copy.deepcopy(PRE_NAVIGATION["native_state"])
    following = copy.deepcopy(PRE_NAVIGATION["following_room"])
    if fault == "no_exit":
        state["autospire"]["legal_actions"] = [a for a in state["autospire"]["legal_actions"]
                                               if a["tokens"] != ["leave_rewards"]]
    elif fault == "exit_args":
        next(a for a in state["autospire"]["legal_actions"] if a["tokens"] == ["leave_rewards"])["command"]["args"] = {"extra": True}
    elif fault == "wrong_room":
        following["coord"] = "unrelated"
    elif fault == "missing_room":
        following = None
    elif fault == "room_act_bool":
        following["act"] = True
    elif fault == "room_floor_float":
        following["floor"] = float(following["floor"])
    elif fault == "card_reward":
        state["decision"] = "card_reward"
    else:
        state["round"] = False if fault == "false_round" else 1
    before = identity.frozen(state)
    with pytest.raises(ValueError):
        identity.require_pre_navigation_boundary(state, following, PRE_NAVIGATION["owned_recovered_room_json"])
    assert identity.frozen(state) == before


def fixture(index=0):
    record = copy.deepcopy(ACTUAL[index])
    rows, proofs = record["rows"], []
    def deck(i, field):
        return identity.DeckSource(i, field, identity.frozen(rows[i]))
    for p in record["proofs"]:
        proofs.append(identity.DeckIdentityTransition(p["remap_index"], identity.frozen(rows[p["remap_index"]]),
            deck(p["previous_index"], p["previous_field"]), deck(p["saved_index"], "cards"),
            p["old_room_index"], identity.frozen(rows[p["old_room_index"]]),
            p["new_room_index"], identity.frozen(rows[p["new_room_index"]]), identity.frozen(p["normalized_room"])))
    canonical = [rows[proofs[-1].saved.index]]
    plan = identity.DeckIdentityPlan.create(rows, canonical, [(0, tuple(proofs))])
    native = [{"ref": f"permanent-{i}", "kind": "CARD." + card["id"], "upgrade": card.get("up", 0),
               **({"enchantment": {"kind": "ENCHANTMENT." + card["enchantment"],
                                    "amount": str(card.get("amount", 0))}} if card.get("enchantment") else {})}
              for i, card in enumerate(proofs[0].previous.cards)]
    bindings = execution_restart_planning.ordered_deck_bindings(proofs[0].previous.cards, native, {})
    return plan, native, bindings


def apply(plan, native, bindings, retired=(), epoch=0):
    return identity.transition_candidate(plan, plan.schedule[0][2], native, bindings, retired, epoch,
                                         ordered_bind=execution_restart_planning.ordered_deck_bindings)


@pytest.mark.parametrize("intervening", [None, "hit", "acquire", "outcome", "deck"])
@pytest.mark.parametrize("coordinate", ["owned", "other"])
def test_map_outcome_moves_identity_only_across_owned_adjacent_entry(intervening, coordinate):
    original, _, _ = fixture()
    chain = original.schedule[0][2]
    source = json.loads(original.source_json)
    room = json.loads(chain[-1].room_json)
    outcome = {"t": "outcome", "decision_type": "map_node", "outcome": "chosen",
               "option_id": room["coord"]}
    boundary = [{"t": "room_exit"}]
    if intervening:
        boundary.append({"t": intervening})
    anchor = 1 + len(boundary)
    canonical = [outcome, *boundary, json.loads(chain[-1].saved.row_json), room]
    plan = identity.DeckIdentityPlan.create(source, canonical, [(anchor, chain)])
    before = identity.frozen(canonical)
    found = plan.before_navigation(0, room["coord"] if coordinate == "owned" else "unrelated")
    assert found == ((anchor, canonical[anchor]) if intervening is None and coordinate == "owned" else None)
    assert identity.frozen(canonical) == before


@pytest.mark.parametrize("fault", [None, "source", "live_source", "live_native", "fresh_ref",
                                   "different_kind", "duplicate_reward", "missing_snapshot", "unknown_cid"])
def test_departed_permanent_identity_can_return_only_as_its_original_reward_object(fault):
    event = {"t": "acquire", "source": "granted", "c": 60, "id": "ANY_CARD"}
    snapshot, native, bindings = [], [], {60: "original-object"}
    rewards = [{"kind": "special_card", "card": "original-object", "model_id": "CARD.ANY_CARD"}]
    if fault == "source":
        event["source"] = "reward"
    elif fault == "live_source":
        snapshot.append({"c": 60})
    elif fault == "live_native":
        native.append({"ref": "original-object"})
    elif fault == "fresh_ref":
        rewards[0]["card"] = "replacement-object"
    elif fault == "different_kind":
        rewards[0]["model_id"] = "CARD.OTHER_CARD"
    elif fault == "duplicate_reward":
        rewards.append(rewards[0].copy())
    elif fault == "missing_snapshot":
        snapshot = None
    elif fault == "unknown_cid":
        event["c"] = 999
    before = identity.frozen((event, snapshot, native, bindings, rewards))
    assert identity.is_returned_permanent_card(event, snapshot, bindings, native, rewards) is (fault is None)
    assert identity.frozen((event, snapshot, native, bindings, rewards)) == before


@pytest.mark.parametrize("fault", [None, "missing_pick", "different_indices", "different_count",
                                   "boolean_index", "different_location", "different_decision", "effect"])
def test_map_entry_accepts_only_matching_late_receipt_for_completed_deck_pick(fault):
    original, _, _ = fixture()
    chain = original.schedule[0][2]
    source = json.loads(original.source_json)
    room = json.loads(chain[-1].room_json)
    pick = {"t": "pick", "selector": "human", "decision_type": "deck_select_enchant",
            "decision_id": 14, "act": 1, "floor": 7, "n_picked": 1, "cards": [{"option_index": 5}]}
    receipt = {"t": "outcome", "decision_type": "deck_select_enchant", "decision_id": 14,
               "act": 1, "floor": 7, "outcome": "select", "n_selected": 1, "selected_option_indices": [5]}
    if fault == "missing_pick":
        pick["t"] = "ignored"
    elif fault == "different_indices":
        receipt["selected_option_indices"] = [6]
    elif fault == "different_count":
        receipt["n_selected"] = 2
    elif fault == "boolean_index":
        receipt["selected_option_indices"] = [True]
    elif fault == "different_location":
        receipt["floor"] = 8
    elif fault == "different_decision":
        receipt["decision_id"] = 15
    elif fault == "effect":
        receipt["t"] = "enchant"
    canonical = [pick, {"t": "outcome", "decision_type": "map_node", "outcome": "chosen",
                        "option_id": room["coord"]}, {"t": "room_exit"}, receipt,
                 json.loads(chain[-1].saved.row_json), room]
    plan = identity.DeckIdentityPlan.create(source, canonical, [(4, chain)])
    assert plan.before_navigation(1, room["coord"]) == ((4, canonical[4]) if fault is None else None)


@pytest.mark.parametrize("index,count", [(0, 1), (1, 4)])
def test_actual_complete_mapping_and_four_step_chain_keep_every_native_object(index, count):
    plan, native, old = fixture(index)
    before = copy.deepcopy((native, old))
    result = apply(plan, native, old)
    assert len(result.provenance) == count
    assert result.epoch == count
    assert execution_restart_planning.ordered_deck_bindings(result.snapshot, native, result.bindings) == result.bindings
    assert [result.bindings[card["c"]] for card in result.snapshot] == [card["ref"] for card in native]
    assert result.retired >= set(old)
    assert before == (native, old)
    if index == 1:
        assert [proof.verify(json.loads(plan.source_json))[cid] for proof, cid in
                zip(plan.schedule[0][2], [1, 154, 195, 237])] == [154, 195, 237, 278]
        assert [row["raw_remap_index"] for row in result.provenance] == [p.remap_index for p in plan.schedule[0][2]]


@pytest.mark.parametrize("fault", ["native_order", "native_ref", "native_kind", "native_upgrade",
                                   "native_bool_upgrade", "native_float_upgrade", "retired_destination",
                                   "departed_destination", "departed_native_ref", "live_destination"])
def test_mapping_fails_atomically_without_dropping_tombstones(fault):
    plan, native, bindings = fixture()
    destination = plan.schedule[0][2][0].saved.cards[0]["c"]
    retired = set()
    if fault == "native_order":
        native[:2] = native[1::-1]
    elif fault == "native_ref":
        native[0]["ref"] = "different"
    elif fault == "native_kind":
        native[0]["kind"] = "CARD.WRONG"
    elif fault == "native_upgrade":
        native[0]["upgrade"] += 1
    elif fault == "native_bool_upgrade":
        native[0]["upgrade"] = False
    elif fault == "native_float_upgrade":
        native[0]["upgrade"] = 0.0
    elif fault == "retired_destination":
        retired.add(destination)
    elif fault in {"departed_destination", "live_destination"}:
        bindings[destination] = "departed-object"
    else:
        bindings[9999] = native[0]["ref"]
    before = copy.deepcopy((native, bindings, retired))
    with pytest.raises(ValueError):
        apply(plan, native, bindings, retired)
    assert before == (native, bindings, retired)


def test_unmapped_departed_objects_and_retired_ids_survive_all_steps():
    plan, native, bindings = fixture(1)
    bindings[9000] = "removed-native-ref"
    result = apply(plan, native, bindings, {9001})
    assert result.bindings[9000] == "removed-native-ref"
    assert 9001 in result.retired
    for cid in result.retired:
        with pytest.raises(ValueError):
            identity.require_live_cid(cid, result.retired)
    identity.require_live_cid(9999, result.retired)
    new_snapshot = result.snapshot + [{"c": 9999, "id": "STRIKE", "up": 0}]
    new_native = native + [{"ref": "new-object", "kind": "CARD.STRIKE", "upgrade": 0}]
    assert execution_restart_planning.ordered_deck_bindings(new_snapshot, new_native, result.bindings)[9999] == "new-object"
    bad_native = native + [{"ref": "removed-native-ref", "kind": "CARD.STRIKE", "upgrade": 0}]
    with pytest.raises(ValueError, match="persistent"):
        execution_restart_planning.ordered_deck_bindings(new_snapshot, bad_native, result.bindings)


@pytest.mark.parametrize("fault", ["raw_index", "aliased_sequence", "bool_index", "float_index",
                                   "raw_remap", "source_deck", "saved_deck", "room", "canonical",
                                   "repeat", "chain_order", "unowned_chain"])
def test_full_raw_index_anchor_and_owned_chain_are_required(fault):
    plan, native, bindings = fixture(1)
    source = json.loads(plan.source_json)
    canonical = json.loads(plan.canonical_json)
    chain = plan.schedule[0][2]
    proof = chain[0]
    if fault == "raw_index":
        chain = (replace(proof, remap_index=proof.remap_index + 1), *chain[1:])
    elif fault == "aliased_sequence":
        source.append(json.loads(proof.remap_json))
        chain = (replace(proof, remap_index=len(source) - 1), *chain[1:])
    elif fault in {"bool_index", "float_index"}:
        chain = (replace(proof, remap_index=True if fault == "bool_index" else float(proof.remap_index)), *chain[1:])
    elif fault == "raw_remap":
        source[proof.remap_index]["cards"][0]["to"] += 1
    elif fault == "source_deck":
        source[proof.previous.index][proof.previous.field][0]["up"] += 1
    elif fault == "saved_deck":
        source[proof.saved.index]["cards"][0]["up"] += 1
    elif fault == "room":
        source[proof.new_room_index]["floor"] += 1
    elif fault == "canonical":
        canonical[0]["cards"][0]["up"] += 1
    elif fault == "repeat":
        chain = (*chain, chain[-1])
    elif fault == "chain_order":
        chain = (chain[1], chain[0], *chain[2:])
    else:
        with pytest.raises(ValueError, match="unowned"):
            identity.transition_candidate(plan, tuple(list(chain)), native, bindings, (), 0,
                                           ordered_bind=execution_restart_planning.ordered_deck_bindings)
        return
    before = copy.deepcopy(bindings)
    with pytest.raises(ValueError):
        changed = identity.DeckIdentityPlan.create(source, canonical, [(0, tuple(chain))])
        apply(changed, native, bindings)
    assert bindings == before


@pytest.mark.parametrize("fault", ["bool_from", "float_from", "bool_to", "float_to", "duplicate",
                                   "incomplete", "upgrade", "bool_upgrade", "enchantment", "amount", "order"])
def test_jointly_changed_source_snapshot_and_remap_do_not_weaken_typed_proof(fault):
    plan, _, _ = fixture()
    proof = plan.schedule[0][2][0]
    old, saved, remap = proof.previous.cards, proof.saved.cards, json.loads(proof.remap_json)
    if "from" in fault:
        remap["cards"][0]["from"] = True if fault.startswith("bool") else float(remap["cards"][0]["from"])
    elif "to" in fault:
        remap["cards"][0]["to"] = True if fault.startswith("bool") else float(remap["cards"][0]["to"])
    elif fault == "duplicate":
        remap["cards"][1]["to"] = remap["cards"][0]["to"]
    elif fault == "incomplete":
        remap["cards"].pop()
    elif fault == "upgrade":
        saved[0]["up"] += 1
    elif fault == "bool_upgrade":
        saved[0]["up"] = False
    elif fault == "enchantment":
        saved[0]["enchantment"] = "NIMBLE"
    elif fault == "amount":
        saved[0]["amount"] = 2
    else:
        saved[0], saved[-1] = saved[-1], saved[0]
    with pytest.raises(ValueError):
        identity.card_mapping(old, saved, remap)


@pytest.mark.parametrize("field,value", [("act", 999), ("floor", 999), ("act", True), ("floor", 2.0),
                                        ("s", True), ("s", 3.0)])
def test_saved_deck_location_and_sequence_are_strict_even_with_refrozen_raw_row(field, value):
    plan, _, _ = fixture()
    source = json.loads(plan.source_json)
    proof = plan.schedule[0][2][0]
    source[proof.saved.index][field] = value
    changed = replace(proof, saved=replace(proof.saved, row_json=identity.frozen(source[proof.saved.index])))
    with pytest.raises(ValueError):
        changed.verify(source)


@pytest.mark.parametrize("value", [True, 1.0, 2])
def test_explicit_old_room_depth_cannot_be_replaced_by_a_normalized_new_room(value):
    plan, _, _ = fixture()
    source = json.loads(plan.source_json)
    proof = plan.schedule[0][2][0]
    source[proof.old_room_index]["depth"] = value
    changed = replace(proof, old_room_json=identity.frozen(source[proof.old_room_index]))
    with pytest.raises(ValueError):
        changed.verify(source)
