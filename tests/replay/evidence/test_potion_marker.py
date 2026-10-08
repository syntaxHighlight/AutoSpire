"""Potion completion is an immutable hook cursor, not the command's final state."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.potion_marker import (
    CURSOR_HISTORIES,
    require_potion_marker_cursors,
    validate_native_potion_use,
)
from tests.replay.evidence.test_effect_potion import fixture as effect_fixture


def fixture():
    before, after, _, _, _ = effect_fixture()
    for state in (before, after):
        state['context'].update(act=1, floor=1)
        ev = state['replay_evidence']
        ev.update(potion_use_history_version=1, potion_use_owner_ref='owner',
                  potion_use_player_ref='player', potion_use_run_ref='run', potion_uses=[])
        for history in CURSOR_HISTORIES.values():
            ev.setdefault(history, [])
    target = before['autospire']['enemies'][0]
    row = {'cursor': 0, 'stage': 'after_potion_used_prefix', 'potion_ref': 'potion',
           'potion_kind': 'POTION.FIRE_POTION', 'owner_ref': 'owner', 'player_ref': 'player',
           'player_kind': 'CHARACTER.IRONCLAD', 'run_ref': 'run', 'owner_run_ref': 'run',
           'target_ref': target['ref'], 'target_kind': target['kind'], 'combat_ref': 'combat',
           'history_combat_ref': 'combat', 'creature_combat_ref': 'combat', 'act': before['context']['act'],
           'floor': before['context']['floor'], 'act_floor': before['context']['floor'],
           'round': before['round'], 'history_round': before['round'],
           **{key: len(after['replay_evidence'][history]) for key, history in CURSOR_HISTORIES.items()}}
    after['replay_evidence']['potion_uses'] = [row]
    return before, after


def validate(before, after):
    return validate_native_potion_use(before, after, potion_ref='potion',
        potion_kind='POTION.FIRE_POTION', target_ref=before['autospire']['enemies'][0]['ref'])


def test_marker_captures_used_before_later_creature_callback():
    before, after = fixture()
    after['replay_evidence']['creature_events'].append({'event': 'power'})
    marker = validate(before, after)
    assert marker['creature_cursor'] == 1
    assert len(after['replay_evidence']['creature_events']) == 2
    cursors = {key: marker[key] for key in CURSOR_HISTORIES}
    require_potion_marker_cursors(marker, cursors)
    cursors['creature_cursor'] = 2
    with pytest.raises(ValueError, match='completion cursor'):
        require_potion_marker_cursors(marker, cursors)


def test_null_supplied_combat_keeps_verified_retired_history_epoch():
    before, after = fixture()
    after['decision'] = 'reward_screen'
    after.pop('round')
    after['replay_evidence']['energy_combat_ref'] = None
    after['replay_evidence']['potion_uses'][0].update(combat_ref=None, round=None)
    assert validate(before, after)['history_combat_ref'] == 'combat'


@pytest.mark.parametrize('field', ['combat_ref', 'round', 'target_ref', 'target_kind'])
def test_missing_nullable_evidence_is_not_explicit_null(field):
    before, after = fixture()
    row = after['replay_evidence']['potion_uses'][0]
    row.update(combat_ref=None, round=None, target_ref=None, target_kind=None)
    del row[field]
    with pytest.raises(ValueError, match='missing nullable evidence'):
        validate_native_potion_use(before, after, potion_ref='potion',
            potion_kind='POTION.FIRE_POTION', target_ref=None)


def test_explicit_null_target_is_valid():
    before, after = fixture()
    after['replay_evidence']['potion_uses'][0].update(target_ref=None, target_kind=None)
    assert validate_native_potion_use(before, after, potion_ref='potion',
        potion_kind='POTION.FIRE_POTION', target_ref=None)['target_ref'] is None


def test_marker_distinguishes_total_floor_from_act_floor():
    before, after = fixture()
    for state in (before, after):
        state['context'].update(act=2, floor=2)
        for event in state['replay_evidence']['creature_events']:
            event.update(act=2, floor=19, act_floor=2)
    after['replay_evidence']['potion_uses'][0].update(act=2, floor=19, act_floor=2)
    assert validate(before, after)['floor'] == 19
    after['replay_evidence']['potion_uses'][0]['act_floor'] = 19
    with pytest.raises(ValueError, match='combat domain'):
        validate(before, after)


@pytest.mark.parametrize('foreign', [False, True])
def test_marker_requires_independent_current_combat_location(foreign):
    before, after = fixture()
    after['replay_evidence']['creature_events'] = ([{'combat_ref': 'other', 'act': 1, 'floor': 1}]
                                                   if foreign else [])
    after['replay_evidence']['potion_uses'][0].update(floor=999, creature_cursor=int(foreign))
    with pytest.raises(ValueError, match='combat domain'):
        validate(before, after)


def test_first_potion_can_use_owned_native_energy_location_anchor():
    before, after = fixture()
    after['replay_evidence']['creature_events'] = []
    after['replay_evidence']['energy_changes'] = [
        {'combat_ref': 'combat', 'player_ref': 'player', 'act': 1, 'floor': 1}]
    after['replay_evidence']['potion_uses'][0].update(creature_cursor=0, energy_cursor=1)
    assert validate(before, after)['floor'] == 1
    after['replay_evidence']['energy_changes'][0]['player_ref'] = 'other'
    with pytest.raises(ValueError, match='combat domain'):
        validate(before, after)


@pytest.mark.parametrize('field,value', [
    ('cursor', True), ('cursor', 1), ('stage', 'postfix'), ('potion_ref', 'other'),
    ('potion_kind', 'POTION.OTHER'), ('owner_ref', 'other'), ('player_ref', 'other'),
    ('run_ref', 'other'), ('owner_run_ref', 'other'), ('target_ref', 'other'),
    ('target_kind', 'MONSTER.OTHER'), ('combat_ref', 'other'), ('history_combat_ref', None),
    ('creature_combat_ref', 'other'), ('round', None), ('history_round', 999),
    ('act', True), ('floor', 999), ('act_floor', True), ('act_floor', None),
    ('act_floor', 999), ('creature_cursor', -1), ('creature_cursor', 2),
    ('draw_cursor', None), ('hp_cursor', True),
])
def test_marker_domain_identity_and_cursor_contradictions_reject(field, value):
    before, after = fixture()
    after['replay_evidence']['potion_uses'][0][field] = value
    with pytest.raises(ValueError):
        validate(before, after)


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'epoch', 'capability', 'prefix', 'missing_stream'])
def test_marker_requires_one_append_and_immutable_history_prefix(fault):
    before, after = fixture()
    if fault == 'missing':
        after['replay_evidence']['potion_uses'] = []
    elif fault == 'duplicate':
        after['replay_evidence']['potion_uses'] *= 2
    elif fault == 'epoch':
        after['replay_evidence']['potion_use_owner_ref'] = 'other'
    elif fault == 'capability':
        after['replay_evidence']['potion_use_history_version'] = True
    elif fault == 'prefix':
        before['replay_evidence']['potion_uses'] = [{'cursor': 0}]
        after['replay_evidence']['potion_uses'].insert(0, {'cursor': 999})
    else:
        after['replay_evidence'].pop('player_hp_changes')
    with pytest.raises(ValueError):
        validate(before, after)


def test_frozen_marker_and_complete_cursor_vector_are_required():
    before, after = fixture()
    marker = validate(before, after)
    after['replay_evidence']['potion_uses'][0]['creature_cursor'] = 999
    assert marker['creature_cursor'] == 1
    cursors = {key: marker[key] for key in CURSOR_HISTORIES}
    cursors.pop('hp_cursor')
    with pytest.raises(ValueError):
        require_potion_marker_cursors(marker, cursors)


def test_old_engine_compatibility_requires_capability_absent_on_both_sides():
    before, after = fixture()
    before['replay_evidence'].pop('potion_use_history_version')
    with pytest.raises(ValueError):
        validate(before, after)
    after['replay_evidence'].pop('potion_use_history_version')
    assert validate(before, after) is None


def test_post_used_draw_remains_after_its_marker():
    before, after = fixture()
    original = deepcopy(after['replay_evidence']['drawn_cards'])
    after['replay_evidence']['drawn_cards'].append({'ref': 'later'})
    marker = validate(before, after)
    assert marker['draw_cursor'] == len(original)


@pytest.mark.parametrize('adapter', ['energy', 'power', 'selection'])
@pytest.mark.parametrize('fault', [None, 'missing_target', 'late_cursor', 'wrong_potion'])
def test_existing_adapters_require_proved_completion_marker(adapter, fault):
    if adapter == 'energy':
        from autospire.replay.evidence.potion_use import validate_legacy_energy_potion
        from tests.replay.evidence.test_potion_use import energy_fixture, plan
        before, after, room, source = energy_fixture()
        def check(proof):
            validate_legacy_energy_potion(proof, before, after, character='DEFECT')
    elif adapter == 'power':
        from autospire.replay.evidence.power_potion import validate_legacy_power_potion
        from tests.replay.evidence.test_power_potion import plan, power_fixture
        before, after, room, source = power_fixture()
        def check(proof):
            validate_legacy_power_potion(proof, before, after)
    else:
        from autospire.replay.evidence.potion_selection import validate_legacy_potion_selection
        from tests.replay.evidence.test_v6_potion_selection import fixture as selection_fixture
        from tests.replay.evidence.test_v6_potion_selection import plan
        before, _, after, room, source = selection_fixture()
        def check(proof):
            validate_legacy_potion_selection(proof, before, after, selected_ref='generated')
    for state in (before, after):
        ev = state['replay_evidence']
        state['context'].update(act=room['act'], floor=room['floor'])
        ev.update(potion_use_history_version=1, potion_use_owner_ref='owner',
                  potion_use_player_ref='player', potion_use_run_ref='run', potion_uses=[],
                  energy_player_ref='player', creature_combat_ref='combat')
        for history in CURSOR_HISTORIES.values():
            ev.setdefault(history, [])
    potion = before['autospire']['potions'][0]
    if not after['replay_evidence']['creature_events']:
        for state in (before, after):
            state['replay_evidence']['creature_events'] = [
                {'combat_ref': 'combat', 'act': state['context']['act'],
                 'floor': state['context']['floor']}]
    if after['replay_evidence']['creature_events']:
        location = after['replay_evidence']['creature_events'][0]
        for state in (before, after):
            state['context'].update(act=location['act'], floor=location['floor'])
    row = {'cursor': 0, 'stage': 'after_potion_used_prefix',
           'potion_ref': potion['ref'], 'potion_kind': potion['kind'],
           'owner_ref': 'owner', 'player_ref': 'player', 'player_kind': 'CHARACTER.IRONCLAD',
           'run_ref': 'run', 'owner_run_ref': 'run', 'target_ref': 'player',
           'target_kind': 'CHARACTER.IRONCLAD', 'combat_ref': 'combat',
           'history_combat_ref': 'combat', 'creature_combat_ref': 'combat',
           'act': before['context']['act'], 'floor': before['context']['floor'],
           'act_floor': before['context']['floor'],
           'round': before['round'], 'history_round': before['round'],
           **{key: len(after['replay_evidence'][history]) for key, history in CURSOR_HISTORIES.items()}}
    after['replay_evidence']['potion_uses'] = [row]
    proof = plan(before, room, source)
    if fault == 'missing_target':
        del row['target_ref']
    elif fault == 'late_cursor':
        after['replay_evidence']['hand_flushes'].append({'unexpected': True})
    elif fault == 'wrong_potion':
        row['potion_ref'] = 'other'
    if fault:
        with pytest.raises(ValueError):
            check(proof)
    else:
        check(proof)
