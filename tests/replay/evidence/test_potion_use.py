"""Legacy energy completion requires a legal input and exact native gain."""
from collections import Counter
from copy import deepcopy

import pytest

from autospire.replay.evidence.potion_use import (
    plan_legacy_energy_potion,
    validate_legacy_energy_potion,
)
from tests.replay.evidence.test_energy import states
from tests.replay.evidence.test_v6_potion_selection import fixture


def energy_fixture():
    before, _, _, room, _ = fixture("ENERGY_POTION")
    room.update(act=2, floor=33)
    a, b = states(before=2, amount="2", after=4)
    before.update(a)
    after = deepcopy(before)
    after.update(b)
    after["autospire"]["potions"] = []
    after["player"]["potions"] = []
    event = {"t": "potion_used", "id": "ENERGY_POTION", "s": 519, "act": 2, "floor": 33}
    return before, after, room, event


def plan(before, room, event, version=6):
    return plan_legacy_energy_potion(event, recorder_version=version, state=before, room=room,
                                     expected_potions=Counter(ENERGY_POTION=1))


def test_energy_completion_is_proved_by_one_actual_gain_and_inventory_removal():
    before, after, room, event = energy_fixture()
    original = deepcopy((before, after, event))
    proof = plan(before, room, event)
    validate_legacy_energy_potion(proof, before, after, character="DEFECT")
    assert proof.potion_ref == "potion" and proof.sequence == 519
    assert (before, after, event) == original


def test_energy_gain_may_enable_a_previously_unaffordable_card():
    before, after, room, event = energy_fixture()
    before["autospire"]["cards"][0]["can_play"] = False
    after["autospire"]["cards"][0]["can_play"] = True
    validate_legacy_energy_potion(plan(before, room, event), before, after, character="DEFECT")


def test_removing_nonlast_potion_preserves_other_instances_after_index_compaction():
    before, after, room, event = energy_fixture()
    other = {"ref": "other", "kind": "POTION.ATTACK_POTION", "index": 1, "target_type": "AnyPlayer"}
    before["autospire"]["potions"].append(other)
    after["autospire"]["potions"] = [{**other, "index": 0}]
    proof = plan_legacy_energy_potion(event, recorder_version=6, state=before, room=room,
                                     expected_potions=Counter(ENERGY_POTION=1, ATTACK_POTION=1))
    validate_legacy_energy_potion(proof, before, after, character="DEFECT")


@pytest.mark.parametrize("history", ["generated_cards", "player_hp_changes"])
def test_other_native_effects_cannot_be_hidden_by_unchanged_final_resources(history):
    before, after, room, event = energy_fixture()
    before["replay_evidence"][history] = []
    after["replay_evidence"][history] = [{"before": 10, "after": 9}, {"before": 9, "after": 10}]
    with pytest.raises(ValueError, match="unrelated native history"):
        validate_legacy_energy_potion(plan(before, room, event), before, after, character="DEFECT")


@pytest.mark.parametrize("fault", ["wrong_floor", "target", "duplicate", "illegal"])
def test_ambiguous_or_illegal_completion_is_rejected(fault):
    before, _, room, event = energy_fixture()
    if fault == "wrong_floor":
        event["floor"] += 1
    elif fault == "target":
        event["target_cid"] = 3
    elif fault == "duplicate":
        before["autospire"]["potions"].append({**before["autospire"]["potions"][0], "ref": "other"})
    else:
        before["autospire"]["legal_actions"] = []
    with pytest.raises(ValueError):
        plan(before, room, event)


@pytest.mark.parametrize("fault", ["no_gain", "fake_balance", "wrong_instance", "gold", "stars",
                                  "missing_stars", "card", "wrong_combat", "extra_gain"])
def test_native_potion_effects_cannot_hide_unrelated_changes(fault):
    before, after, room, event = energy_fixture()
    proof = plan(before, room, event)
    if fault == "no_gain":
        after["replay_evidence"]["energy_changes"] = []
    elif fault == "fake_balance":
        after["energy"] += 1
    elif fault == "wrong_instance":
        after["autospire"]["potions"] = deepcopy(before["autospire"]["potions"])
    elif fault == "gold":
        after["player"]["gold"] += 1
    elif fault == "stars":
        after["autospire"]["stars"] += 1
    elif fault == "missing_stars":
        before["autospire"].pop("stars")
        after["autospire"].pop("stars")
    elif fault == "card":
        after["autospire"]["cards"].pop()
    elif fault == "wrong_combat":
        after["replay_evidence"]["energy_changes"][0]["combat_ref"] = "other"
    else:
        after["replay_evidence"]["energy_changes"].append(deepcopy(after["replay_evidence"]["energy_changes"][0]))
    with pytest.raises(ValueError):
        validate_legacy_energy_potion(proof, before, after, character="DEFECT")


def test_other_recorder_or_potion_requires_a_separate_proof():
    before, _, room, event = energy_fixture()
    assert plan(before, room, event, version=7) is None
    assert plan(before, room, {**event, "id": "FLEX_POTION"}) is None
