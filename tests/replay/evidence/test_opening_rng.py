"""Boundary assertions reject counters copied from a different native stage."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.opening_rng import SOURCE_RNG_STREAMS, validate_opening_rng


def fixture():
    counters = dict.fromkeys(SOURCE_RNG_STREAMS, 0)
    counters.update(up_front=408, shuffle=8, niche=1)
    source = {'t': 'combat_start', 's': 47, 'act': 2, 'floor': 19,
              'encounter': 'SLUDGE_SPINNER_WEAK', 'combat_id': '2.19:SLUDGE_SPINNER_WEAK',
              'rng_state': dict(counters)}
    snapshot = dict(stage='before_combat_start_prefix', combat_ref='combat', run_ref='run',
                    owner_ref='owner', player_ref='player', player_kind='CHARACTER.REGENT',
                    pcs_ref='pcs', act=2, floor=19, act_floor=2, round=1, room_type='Monster',
                    room_kind='ENCOUNTER.SLUDGE_SPINNER_WEAK', rng_state=counters,
                    error=None, capture_count=1)
    evidence = dict(opening_rng_history_version=1, opening_rng=snapshot,
                    creature_combat_ref='combat', energy_combat_ref='combat',
                    energy_player_ref='player', potion_use_player_ref='player',
                    energy_pcs_ref='pcs', potion_use_run_ref='run', potion_use_owner_ref='owner')
    state = dict(decision='combat_play', round=1, context={'act': 2, 'floor': 2},
                 replay_evidence=evidence)
    return state, source


def validate(state, source):
    return validate_opening_rng(state, source, player_kind='CHARACTER.REGENT')


def test_exact_opening_counters_are_frozen_independently_of_source_and_native_mutation():
    state, source = fixture()
    proof = validate(state, source)
    assert dict(proof.counters)['shuffle'] == 8
    source['rng_state']['shuffle'] = 0
    state['replay_evidence']['opening_rng']['rng_state']['shuffle'] = 0
    assert dict(proof.counters)['shuffle'] == 8


@pytest.mark.parametrize('stream', SOURCE_RNG_STREAMS)
@pytest.mark.parametrize('side', ['source', 'native'])
def test_each_counter_requires_independent_exact_match(stream, side):
    state, source = fixture()
    target = source if side == 'source' else state['replay_evidence']['opening_rng']
    target['rng_state'][stream] += 1
    with pytest.raises(ValueError, match='counter mismatch'):
        validate(state, source)


@pytest.mark.parametrize('value', [True, 0.0, '0', None, -1, 2**31])
def test_equal_looking_or_out_of_range_counters_are_not_accepted(value):
    state, source = fixture()
    source['rng_state']['monster_ai'] = value
    state['replay_evidence']['opening_rng']['rng_state']['monster_ai'] = value
    with pytest.raises(ValueError, match='counter mismatch'):
        validate(state, source)


@pytest.mark.parametrize('field,value', [
    ('stage', 'combat_play'), ('error', 'incomplete_native_rng_streams'),
    ('capture_count', 2), ('capture_count', True), ('round', True), ('round', 2),
    ('combat_ref', 'other'), ('player_ref', 'other'), ('owner_ref', 'other'),
    ('pcs_ref', 'other'), ('run_ref', 'other'), ('player_kind', 'CHARACTER.SILENT'),
    ('act', True), ('floor', 2), ('act_floor', 19),
    ('room_kind', 'ENCOUNTER.OTHER'), ('room_type', 'Event'),
])
def test_wrong_stage_domain_and_encounter_are_rejected(field, value):
    state, source = fixture()
    state['replay_evidence']['opening_rng'][field] = value
    with pytest.raises(ValueError):
        validate(state, source)


@pytest.mark.parametrize('side', ['source', 'native'])
@pytest.mark.parametrize('change', ['missing', 'extra'])
def test_stream_set_must_be_complete_without_invented_defaults(side, change):
    state, source = fixture()
    counters = source['rng_state'] if side == 'source' else state['replay_evidence']['opening_rng']['rng_state']
    if change == 'missing':
        counters.pop('player_rewards')
    else:
        counters['unknown'] = 0
    with pytest.raises(ValueError, match='streams'):
        validate(state, source)


def test_current_or_saved_state_cannot_replace_hook_capability():
    state, source = fixture()
    saved = deepcopy(state)
    del saved['replay_evidence']['opening_rng_history_version']
    with pytest.raises(ValueError, match='capability'):
        validate(saved, source)
    state['round'] = 2
    with pytest.raises(ValueError, match='opening decision'):
        validate(state, source)


def test_saved_counter_snapshot_is_a_different_boundary():
    state, source = fixture()
    source['rng_state'].update(shuffle=0, niche=0)
    with pytest.raises(ValueError, match='counter mismatch'):
        validate(state, source)
