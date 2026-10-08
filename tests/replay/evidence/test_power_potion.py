"""Power-potion effects need exact source order and real native callbacks."""
from collections import Counter
from copy import deepcopy

import pytest

from autospire.replay.evidence.power_potion import (
    plan_legacy_power_potion,
    validate_legacy_power_potion,
)
from tests.replay.evidence.test_v6_potion_selection import fixture


def power_fixture(kind="FLEX_POTION"):
    before, _, _, room, _ = fixture(kind)
    powers = {"FLEX_POTION": ["STRENGTH_POWER", "FLEX_POTION_POWER"],
              "SPEED_POTION": ["DEXTERITY_POWER", "SPEED_POTION_POWER"],
              "STRENGTH_POTION": ["STRENGTH_POWER"], "DEXTERITY_POTION": ["DEXTERITY_POWER"],
              "REGEN_POTION": ["REGEN_POWER"], "RADIANT_TINCTURE": ["RADIANCE_POWER"],
              "HEART_OF_IRON": ["PLATING_POWER"], "LIQUID_BRONZE": ["THORNS_POWER"],
              "AMBERGRIS": ["AMBERGRIS_POWER"], "DUPLICATOR": ["DUPLICATION_POWER"]}[kind]
    before["replay_evidence"].update(creature_history_version=1, creature_combat_ref="combat",
                                      energy_player_ref="player", creature_events=[])
    logs = [{"t": "power", "s": 10 + i, "act": 1, "floor": 1, "src": "player",
             "tgt": "IRONCLAD", "id": power, "n": 5} for i, power in enumerate(powers)]
    logs.append({"t": "potion_used", "s": 10 + len(powers), "act": 1, "floor": 1, "id": kind})
    after = deepcopy(before)
    after["autospire"]["potions"] = []
    after["player"]["potions"] = []
    for i, power in enumerate(powers):
        after["replay_evidence"]["creature_events"].append({
            "event": "power", "cursor": i, "combat_ref": "combat", "player_ref": "player",
            "actor_ref": "player", "actor_is_player": True, "actor_kind": "CHARACTER.IRONCLAD",
            "target_ref": "player", "target_is_player": True, "target_kind": "CHARACTER.IRONCLAD",
            "act": 1, "floor": 1, "round": before["round"], "power_ref": f"power-{i}",
            "power_kind": "POWER." + power, "n": 5, "delta": "5", "amount_after": "5",
        })
        after["autospire"]["effects"].append({"ref": f"power-{i}", "kind": "POWER." + power,
                                              "owner": "player", "amount": 5})
    return before, after, room, logs


def plan(before, room, logs, version=6):
    return plan_legacy_power_potion(logs, 0, recorder_version=version, character="IRONCLAD",
        state=before, room=room, expected_potions=Counter(p["kind"].split(".", 1)[1]
                                                       for p in before["autospire"]["potions"]))


@pytest.mark.parametrize("kind", ["FLEX_POTION", "SPEED_POTION", "STRENGTH_POTION", "DEXTERITY_POTION"])
def test_source_powers_are_verified_without_consuming_or_modifying_history(kind):
    before, after, room, logs = power_fixture(kind)
    old = deepcopy((before, after, logs))
    validate_legacy_power_potion(plan(before, room, logs), before, after)
    assert (before, after, logs) == old


@pytest.mark.parametrize("fault", ["sequence", "floor", "target", "amount", "duplicate_potion", "illegal"])
def test_source_and_input_ambiguity_reject(fault):
    before, _, room, logs = power_fixture()
    if fault == "sequence":
        logs[1]["s"] += 1
    elif fault == "floor":
        logs[1]["floor"] += 1
    elif fault == "target":
        logs[0]["tgt"] = "OTHER"
    elif fault == "amount":
        logs[1]["n"] += 1
    elif fault == "duplicate_potion":
        before["autospire"]["potions"].append({**before["autospire"]["potions"][0], "ref": "other"})
    else:
        before["autospire"]["legal_actions"] = []
    with pytest.raises(ValueError):
        plan(before, room, logs)


@pytest.mark.parametrize("fault", ["missing_callback", "extra_callback", "wrong_player", "wrong_amount",
                                  "hidden_hp_write", "energy", "inventory", "other_effect", "card"])
def test_native_effect_or_domain_contradictions_reject(fault):
    before, after, room, logs = power_fixture()
    proof = plan(before, room, logs)
    rows = after["replay_evidence"]["creature_events"]
    if fault == "missing_callback":
        rows.pop()
    elif fault == "extra_callback":
        rows.append(deepcopy(rows[-1]))
    elif fault == "wrong_player":
        rows[0]["target_ref"] = "other"
    elif fault == "wrong_amount":
        rows[0]["amount_after"] = "6"
    elif fault == "hidden_hp_write":
        after["replay_evidence"]["hp_changes"] = [{"before": 10, "after": 9}, {"before": 9, "after": 10}]
    elif fault == "energy":
        after["energy"] += 1
    elif fault == "inventory":
        after["autospire"]["potions"] = deepcopy(before["autospire"]["potions"])
    elif fault == "other_effect":
        after["autospire"]["effects"].append({"ref": "extra", "kind": "POWER.OTHER", "owner": "player", "amount": 1})
    else:
        after["autospire"]["cards"].pop()
    with pytest.raises(ValueError):
        validate_legacy_power_potion(proof, before, after)


def test_recorder_version_or_interleaved_input_is_not_inferred():
    before, _, room, logs = power_fixture()
    assert plan(before, room, logs, version=7) is None
    logs.insert(1, {"t": "play", "s": 11})
    assert plan(before, room, logs) is None


@pytest.mark.parametrize('version', [1, 2, 3])
def test_matching_native_capabilities_keep_exact_power_validation(version):
    before, after, room, logs = power_fixture()
    before['replay_evidence']['creature_history_version'] = version
    after['replay_evidence']['creature_history_version'] = version
    if version == 3:
        for state in (before, after):
            state['replay_evidence'].update(creature_death_transition_version=1,
                                            pending_creature_death_transitions=[])
    proof = plan(before, room, logs)
    validate_legacy_power_potion(proof, before, after)
    after['replay_evidence']['creature_events'].append({'event': 'heal'})
    with pytest.raises(ValueError, match='callback count'):
        validate_legacy_power_potion(proof, before, after)


@pytest.mark.parametrize('old,new', [(1, 2), (2, 1), (3, 3), (True, True), (1, True)])
def test_unknown_or_changed_native_capability_rejects(old, new):
    before, after, room, logs = power_fixture()
    before['replay_evidence']['creature_history_version'] = old
    after['replay_evidence']['creature_history_version'] = new
    with pytest.raises(ValueError, match='domain'):
        validate_legacy_power_potion(plan(before, room, logs), before, after)
