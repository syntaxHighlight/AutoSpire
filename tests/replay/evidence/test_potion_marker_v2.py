"""The additional native turn-end stream cannot disappear at a potion boundary."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.effect_potion import EffectPotionWindow
from autospire.replay.evidence.potion_marker import (
    marker_cursor_histories,
    require_potion_marker_cursors,
)
from tests.replay.evidence.test_effect_potion import fixture as effect_fixture
from tests.replay.evidence.test_effect_potion import plan
from tests.replay.evidence.test_potion_marker import fixture, validate


def v2_fixture():
    before, after = fixture()
    for state in (before, after):
        state['replay_evidence'].update(
            potion_use_history_version=2, turn_end_card_history_version=4,
            turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
            pending_turn_end_cards=[], turn_end_card_events=[])
    after['replay_evidence']['potion_uses'][0].update(
        turn_end_card_combat_ref='combat', turn_end_card_cursor=0)
    return before, after


def test_v2_completion_requires_additional_cursor_even_when_zero():
    before, after = v2_fixture()
    marker = validate(before, after)
    cursors = {key: marker[key] for key in marker_cursor_histories(marker)}
    require_potion_marker_cursors(marker, cursors)
    cursors.pop('turn_end_card_cursor')
    with pytest.raises(ValueError, match='completion cursor'):
        require_potion_marker_cursors(marker, cursors)


def test_potion_v2_accepts_stable_turn_end_v2_capability():
    before, after = v2_fixture()
    for state in (before, after):
        state['replay_evidence']['turn_end_card_history_version'] = 4
    assert validate(before, after)['turn_end_card_cursor'] == 0


@pytest.mark.parametrize('old,new', [(1, 2), (2, 1)])
def test_potion_cannot_bridge_turn_end_capability_change(old, new):
    before, after = v2_fixture()
    before['replay_evidence']['turn_end_card_history_version'] = old
    after['replay_evidence']['turn_end_card_history_version'] = new
    with pytest.raises(ValueError, match='turn-end card domain'):
        validate(before, after)


@pytest.mark.parametrize('field,value', [
    ('turn_end_card_history_version', True), ('turn_end_card_history_version', 2),
    ('turn_end_card_combat_ref', 'foreign'), ('turn_end_card_player_ref', 'foreign'),
    ('pending_turn_end_cards', [{'status': 'fault'}]), ('pending_turn_end_cards', None),
])
@pytest.mark.parametrize('side', [0, 1])
def test_v2_requires_both_native_domains_and_idle_operations(field, value, side):
    states = v2_fixture()
    states[side]['replay_evidence'][field] = value
    with pytest.raises(ValueError, match='turn-end card domain'):
        validate(*states)


@pytest.mark.parametrize('cursor', [True, None, -1, 1])
def test_v2_rejects_unproved_marker_cursor(cursor):
    before, after = v2_fixture()
    after['replay_evidence']['potion_uses'][0]['turn_end_card_cursor'] = cursor
    with pytest.raises(ValueError):
        validate(before, after)


def test_v2_rejects_rewritten_turn_end_prefix():
    before, after = v2_fixture()
    before['replay_evidence']['turn_end_card_events'] = [{'cursor': 0, 'card_ref': 'original'}]
    after['replay_evidence']['turn_end_card_events'] = [{'cursor': 0, 'card_ref': 'foreign'}]
    after['replay_evidence']['potion_uses'][0]['turn_end_card_cursor'] = 1
    with pytest.raises(ValueError, match='history cursor'):
        validate(before, after)


def test_v1_cannot_smuggle_an_unversioned_additional_stream():
    before, after = v2_fixture()
    for state in (before, after):
        state['replay_evidence']['potion_use_history_version'] = 1
    with pytest.raises(ValueError, match='unexpected turn-end'):
        validate(before, after)


def test_v1_cannot_hide_advertised_stream_by_deleting_marker_fields():
    before, after = v2_fixture()
    for state in (before, after):
        state['replay_evidence']['potion_use_history_version'] = 1
    marker = after['replay_evidence']['potion_uses'][0]
    marker.pop('turn_end_card_cursor')
    marker.pop('turn_end_card_combat_ref')
    after['replay_evidence']['turn_end_card_events'] = [{'result_success': True}]
    with pytest.raises(ValueError, match='unexpected turn-end'):
        validate(before, after)


@pytest.mark.parametrize('history,cursor', [
    ('turn_end_card_events', 'turn_end_card_cursor'), ('drawn_cards', 'draw_cursor')])
@pytest.mark.parametrize('old,new', [(True, 1), (0, False), (1, 1.0)])
def test_old_history_rejects_equal_valued_recursive_type_rewrite(history, cursor, old, new):
    before, after = v2_fixture()
    before['replay_evidence'][history] = [{'nested': [{'value': old}]}]
    after['replay_evidence'][history] = [{'nested': [{'value': new}]}]
    after['replay_evidence']['potion_uses'][0][cursor] = 1
    with pytest.raises(ValueError, match='history cursor'):
        validate(before, after)


def test_v2_window_cannot_release_or_omit_unconsumed_turn_end_suffix():
    before, after = v2_fixture()
    _, _, room, trace, ledger = effect_fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['turn_end_card_events'] = [{'cursor': 0, 'stage': 'authorized'}]
    marker = validate(before, after)
    start = {key: len(before['replay_evidence'][history])
             for key, history in marker_cursor_histories(marker).items()
             if key not in {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}}
    missing = deepcopy(start)
    missing.pop('turn_end_card_cursor')
    with pytest.raises(ValueError, match='prior histories'):
        EffectPotionWindow(proof, before, after, ledger, missing)
    window = EffectPotionWindow(proof, before, after, ledger, start)
    for index, event in enumerate(trace):
        window.consume_source(event, index, window.marker_cursors)
    with pytest.raises(ValueError, match='unconsumed'):
        window.require_drained()
    missing = window.end_cursors
    missing.pop('turn_end_card_cursor')
    with pytest.raises(ValueError, match='crossed boundary'):
        window.consume_source({'t': 'hp', 's': 12, 'act': 1, 'floor': 1}, 2, missing)
