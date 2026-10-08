"""Only a consumed fatal hit and complete native Steam transition restore HP."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay.evidence.creatures import CreatureTimeline


def fixture():
    rows = json.loads((Path(__file__).parents[2] / 'fixtures/replay/giant-transition.json').read_text())['events']
    hit = rows[0]
    evidence = {'creature_history_version': 3, 'creature_death_transition_version': 1,
                'pending_creature_death_transitions': [], 'creature_combat_ref': hit['combat_ref'],
                'creature_events': []}
    ledger = CreatureTimeline(hit['combat_ref'], hit['player_ref'], hit['act'], hit['floor'])
    ledger.observe(evidence)
    ledger.bind_opening([{'cid': 1, 'id': 'WATERFALL_GIANT', 'hp': 5, 'max_hp': 240}],
                        [{'ref': hit['target_ref'], 'kind': hit['target_kind'], 'hp': 5, 'max_hp': 240}],
                        opening_cursor=0)
    evidence['creature_events'] = rows
    ledger.observe(evidence)
    ledger.consume({'t': 'hit', 's': 10, 'act': hit['act'], 'floor': hit['floor'],
                    'src': 'player', 'dst': 'WATERFALL_GIANT', 'dst_cid': 1,
                    'card': 'STRIKE_IRONCLAD', 'dmg': 5, 'blocked': 0, 'killed': True})
    return ledger, evidence


def test_real_native_transition_updates_existing_identity_only_after_complete():
    ledger, _ = fixture()
    ref = ledger.bindings[1]
    assert ledger.hp[ref] == 0 and ledger.cursor == 1
    ledger.require_idle()
    assert ledger.hp[ref] == 999999999 and ledger.cursor == 4
    assert ledger.bindings == {1: ref}
    ledger.require_idle()
    assert len(ledger.consumed_death_transitions) == 1


@pytest.mark.parametrize('fault', ['no_fatal', 'wrong_fatal', 'no_source', 'wrong_target',
    'incomplete', 'wrong_move', 'pending', 'not_dead', 'wrong_delta', 'wrong_cause', 'duplicate', 'bool_hp'])
def test_incomplete_unproved_or_unrelated_transition_never_resets_accounted_hp(fault):
    ledger, _ = fixture()
    rows = ledger.rows
    if fault == 'no_fatal':
        for row in rows[1:]:
            row['fatal_hit_cursor'] = None
    elif fault == 'wrong_fatal':
        rows[0]['target_ref'] = 'other'
    elif fault == 'no_source':
        ledger.proofs = []
    elif fault == 'wrong_target':
        rows[2]['target_ref'] = 'other'
    elif fault == 'incomplete':
        rows.pop()
    elif fault == 'wrong_move':
        rows[-1]['actual_next_state_id'] = 'EXPLODE_MOVE'
    elif fault == 'pending':
        ledger.pending_death_transitions = [rows[1]['transition_ref']]
    elif fault == 'not_dead':
        ledger.hp[ledger.bindings[1]] = 176
    elif fault == 'wrong_delta':
        rows[2]['delta'] = 1
    elif fault == 'wrong_cause':
        for row in rows[1:]:
            row['cause_owner_ref'] = 'other'
    elif fault == 'duplicate':
        ledger.consumed_death_transitions.add(rows[1]['transition_ref'])
    else:
        rows[2]['before'] = False
    old = deepcopy(ledger.hp)
    with pytest.raises(ValueError):
        ledger.require_idle()
    assert ledger.hp == old and ledger.cursor == 1


def test_version_three_requires_complete_explicit_capability():
    ledger, evidence = fixture()
    evidence.pop('pending_creature_death_transitions')
    with pytest.raises(ValueError, match='capability'):
        ledger.observe(evidence)


@pytest.mark.parametrize('stage,key,value', [
    (1, 'before_max_hp', 241), (1, 'before_max_hp', 999999999),
    (2, 'room_kind', 'ENCOUNTER.OTHER'), (2, 'room_type', 'Monster'),
    (2, 'act_floor', 2), (2, 'side', 'enemy'), (2, 'target_is_pet', True),
    (2, 'was_removal_prevented', 0), (2, 'fatal_hit_cursor', False),
    (3, 'target_is_player', 0), (3, 'target_is_enemy', 1),
])
def test_every_stage_preserves_strict_domain_types_and_maximum_baseline(stage, key, value):
    ledger, _ = fixture()
    ledger.rows[stage][key] = value
    with pytest.raises(ValueError):
        ledger.require_idle()
    assert ledger.hp[ledger.bindings[1]] == 0
    assert ledger.max_hp[ledger.bindings[1]] == 240
    assert ledger.cursor == 1


def test_failed_observation_cannot_clear_pending_transition_guard():
    ledger, evidence = fixture()
    transition = ledger.rows[1]['transition_ref']
    evidence['pending_creature_death_transitions'] = [transition]
    ledger.observe(evidence)
    broken = deepcopy(evidence)
    broken['pending_creature_death_transitions'] = []
    broken['creature_events'][0]['unblocked_damage'] = 999
    with pytest.raises(ValueError, match='history changed'):
        ledger.observe(broken)
    assert ledger.pending_death_transitions == [transition]
    with pytest.raises(ValueError):
        ledger.require_idle()
    assert ledger.hp[ledger.bindings[1]] == 0
