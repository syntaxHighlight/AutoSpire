"""Completion tokens cannot release unconsumed post-use native effects."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.effect_potion import EffectPotionWindow
from autospire.replay.evidence.potion_marker import CURSOR_HISTORIES
from tests.replay.evidence.test_effect_potion import fixture, plan
from tests.replay.evidence.test_potion_marker import fixture as marker_fixture


def window(*, suffix=None, fault=None):
    before, after = marker_fixture()
    _, _, room, trace, ledger = fixture()
    proof = plan(before, room, trace, ledger)
    if suffix:
        history = after['replay_evidence'][CURSOR_HISTORIES[suffix]]
        history.append({**history[0], 'cursor': len(history)} if suffix == 'creature_cursor'
                       else {'later': True})
    start = {key: len(before['replay_evidence'][history])
             for key, history in CURSOR_HISTORIES.items()
             if key not in {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}}
    if fault == 'prior':
        start['draw_cursor'] += 1
    elif fault == 'prefix_hp':
        after['replay_evidence']['player_hp_changes'].append({'hidden': True})
        after['replay_evidence']['potion_uses'][0]['hp_cursor'] += 1
    elif fault in {'foreign_round', 'boolean_round', 'missing_round'}:
        row = after['replay_evidence']['creature_events'][-1]
        if fault == 'missing_round':
            row.pop('round')
        else:
            row['round'] = True if fault == 'boolean_round' else 999
    return EffectPotionWindow(proof, before, after, ledger, start), trace


def consume_prefix(value, trace):
    value.consume_source(trace[0], 0, value.marker_cursors)
    value.consume_source(trace[1], 1, value.marker_cursors)


def test_used_releases_only_an_already_consumed_action():
    value, trace = window()
    with pytest.raises(ValueError, match='unconsumed'):
        value.require_drained()
    consume_prefix(value, trace)
    value.require_drained()


@pytest.mark.parametrize('fault', ['foreign_round', 'boolean_round', 'missing_round'])
def test_post_use_creature_suffix_requires_actual_action_round(fault):
    with pytest.raises(ValueError, match='callback round mismatch'):
        window(suffix='creature_cursor', fault=fault)


@pytest.mark.parametrize('stream', ['creature_cursor', 'hp_cursor', 'player_damage_cursor', 'energy_cursor'])
def test_used_keeps_native_suffix_until_ordinary_consumer_proves_it(stream):
    value, trace = window(suffix=stream)
    consume_prefix(value, trace)
    with pytest.raises(ValueError, match='unconsumed'):
        value.require_drained()
    event = {'t': 'hp', 's': 12, 'act': 1, 'floor': 1}
    # This state-machine test supplies the verified consumer's result. The
    # respective resource adapter must prove that result during integration.
    value.consume_source(event, 2, value.end_cursors)
    value.require_drained()


@pytest.mark.parametrize('fault', ['prior', 'prefix_hp'])
def test_unproved_prior_or_prefix_resources_reject(fault):
    with pytest.raises(ValueError):
        window(fault=fault)


@pytest.mark.parametrize('fault', ['index', 'trace', 'overrun', 'missing', 'boolean'])
def test_prefix_consumption_cannot_skip_change_or_cross_marker(fault):
    value, trace = window(suffix='hp_cursor')
    event, cursors, index = deepcopy(trace[0]), value.marker_cursors, 0
    if fault == 'index':
        index = 1
    elif fault == 'trace':
        event['dmg'] += 1
    elif fault == 'overrun':
        cursors['hp_cursor'] += 1
    elif fault == 'missing':
        cursors.pop('hp_cursor')
    else:
        cursors['hp_cursor'] = False
    with pytest.raises(ValueError):
        value.consume_source(event, index, cursors)
    assert not value.used


def test_cursor_snapshots_do_not_allow_external_mutation():
    value, trace = window(suffix='hp_cursor')
    value.end_cursors['hp_cursor'] = 0
    value.marker_cursors['hp_cursor'] = 1
    value.cursors['hp_cursor'] = 1
    consume_prefix(value, trace)
    with pytest.raises(ValueError, match='unconsumed'):
        value.require_drained()


def test_new_input_cannot_close_an_unconsumed_suffix():
    value, trace = window(suffix='hp_cursor')
    consume_prefix(value, trace)
    with pytest.raises(ValueError, match='input before suffix'):
        value.consume_source({'t': 'play', 's': 12, 'act': 1, 'floor': 1}, 2, value.end_cursors)


@pytest.mark.parametrize('kind', ['hp', 'max_hp', 'energy'])
def test_unproved_source_resources_cannot_cancel_with_empty_native_prefix(kind):
    before, after = marker_fixture()
    _, _, room, trace, ledger = fixture()
    trace[1:1] = [{'t': kind, 's': 11, 'act': 1, 'floor': 1, 'hp': 999, 'energy': 999},
                  {'t': kind, 's': 12, 'act': 1, 'floor': 1, 'hp': before['player']['hp'], 'energy': 3}]
    trace[-1]['s'] = 13
    proof = plan(before, room, trace, ledger)
    start = {key: len(before['replay_evidence'][history])
             for key, history in CURSOR_HISTORIES.items()
             if key not in {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}}
    with pytest.raises(ValueError, match='unproved source resource'):
        EffectPotionWindow(proof, before, after, ledger, start)
