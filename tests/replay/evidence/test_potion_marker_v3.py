"""Blocked automatic moves remain visible across potion completion markers."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.effect_potion import EffectPotionWindow
from autospire.replay.evidence.potion_marker import (
    marker_cursor_histories,
    require_potion_marker_cursors,
)
from tests.replay.evidence.test_effect_potion import fixture as effect_fixture
from tests.replay.evidence.test_effect_potion import plan
from tests.replay.evidence.test_potion_marker import validate
from tests.replay.evidence.test_potion_marker_v2 import v2_fixture


def v3_fixture():
    before, after = v2_fixture()
    for state in (before, after):
        state['replay_evidence'].update(potion_use_history_version=3,
            blocked_auto_history_version=2, blocked_auto_combat_ref='combat',
            blocked_auto_player_ref='player', blocked_auto_events=[], pending_blocked_auto=[])
    after['replay_evidence']['potion_uses'][0].update(
        blocked_auto_combat_ref='combat', blocked_auto_cursor=0, blocked_auto_pending=[])
    return before, after


def test_v3_requires_all_thirteen_consumed_cursors():
    before, after = v3_fixture()
    marker = validate(before, after)
    assert len(marker_cursor_histories(marker)) == 13
    cursors = {key: marker[key] for key in marker_cursor_histories(marker)}
    require_potion_marker_cursors(marker, cursors)
    del cursors['blocked_auto_cursor']
    with pytest.raises(ValueError, match='completion cursor'):
        require_potion_marker_cursors(marker, cursors)


def test_v3_lethal_potion_preserves_opened_history_epoch_and_nonzero_cursor():
    before, after = v3_fixture()
    for state in (before, after):
        state['replay_evidence']['blocked_auto_events'] = [{'cursor': 0, 'stage': 'blocked'}]
    row = after['replay_evidence']['potion_uses'][0]
    row.update(combat_ref=None, round=None, blocked_auto_cursor=1)
    after['decision'] = 'reward_screen'
    after.pop('round')
    assert validate(before, after)['blocked_auto_cursor'] == 1
    row['blocked_auto_combat_ref'] = None
    row['blocked_auto_cursor'] = 0
    with pytest.raises(ValueError, match='blocked-auto domain'):
        validate(before, after)


@pytest.mark.parametrize('field,value', [
    ('blocked_auto_history_version', True), ('blocked_auto_history_version', 1),
    ('blocked_auto_combat_ref', None), ('blocked_auto_combat_ref', 'foreign'),
    ('blocked_auto_player_ref', 'foreign'), ('pending_blocked_auto', None),
    ('pending_blocked_auto', [{'operation_id': 1, 'status': 'awaiting_helper'}]),
])
@pytest.mark.parametrize('side', [0, 1])
def test_v3_rejects_changed_domain_or_pending_helper(field, value, side):
    states = v3_fixture()
    states[side]['replay_evidence'][field] = value
    with pytest.raises(ValueError, match='blocked-auto domain'):
        validate(*states)


@pytest.mark.parametrize('field', ['blocked_auto_cursor', 'blocked_auto_combat_ref', 'blocked_auto_pending'])
def test_v3_requires_explicit_marker_fields(field):
    before, after = v3_fixture()
    del after['replay_evidence']['potion_uses'][0][field]
    with pytest.raises(ValueError, match='blocked-auto domain'):
        validate(before, after)


@pytest.mark.parametrize('pending', [None, False, {}, [{'operation_id': 1, 'status': 'awaiting_helper'}]])
def test_final_idle_cannot_prove_helper_completed_before_marker(pending):
    before, after = v3_fixture()
    after['replay_evidence']['blocked_auto_events'] = [{'cursor': i} for i in range(5)]
    row = after['replay_evidence']['potion_uses'][0]
    row.update(blocked_auto_cursor=5, blocked_auto_pending=pending)
    assert after['replay_evidence']['pending_blocked_auto'] == []
    with pytest.raises(ValueError, match='blocked-auto domain'):
        validate(before, after)


@pytest.mark.parametrize('cursor', [True, None, -1, 1.0, 1])
def test_v3_cursor_is_typed_and_bounded_by_actual_history(cursor):
    before, after = v3_fixture()
    after['replay_evidence']['potion_uses'][0]['blocked_auto_cursor'] = cursor
    with pytest.raises(ValueError):
        validate(before, after)


@pytest.mark.parametrize('version', [1, 2, None])
def test_older_or_missing_marker_cannot_hide_advertised_blocked_auto_stream(version):
    before, after = v3_fixture()
    for state in (before, after):
        if version is None:
            del state['replay_evidence']['potion_use_history_version']
        else:
            state['replay_evidence']['potion_use_history_version'] = version
    row = after['replay_evidence']['potion_uses'][0]
    del row['blocked_auto_cursor']
    del row['blocked_auto_combat_ref']
    with pytest.raises(ValueError, match='blocked-auto capability'):
        validate(before, after)


@pytest.mark.parametrize('side', [0, 1])
def test_v3_cannot_upgrade_or_downgrade_during_potion(side):
    states = v3_fixture()
    states[side]['replay_evidence']['potion_use_history_version'] = 2
    with pytest.raises(ValueError, match='capability changed'):
        validate(*states)


def test_v2_cannot_smuggle_extra_marker_cursor_without_capability():
    before, after = v2_fixture()
    after['replay_evidence']['potion_uses'][0]['blocked_auto_cursor'] = 0
    with pytest.raises(ValueError, match='unexpected blocked-auto'):
        validate(before, after)


@pytest.mark.parametrize('old,new', [(True, 1), (1, 1.0), ('original', 'changed')])
def test_blocked_auto_history_prefix_is_typed_and_immutable(old, new):
    before, after = v3_fixture()
    before['replay_evidence']['blocked_auto_events'] = [{'value': [old]}]
    after['replay_evidence']['blocked_auto_events'] = [{'value': [new]}]
    after['replay_evidence']['potion_uses'][0]['blocked_auto_cursor'] = 1
    with pytest.raises(ValueError, match='history cursor'):
        validate(before, after)


def test_v3_effect_window_retains_unconsumed_blocked_auto_suffix():
    before, after = v3_fixture()
    _, _, room, trace, ledger = effect_fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['blocked_auto_events'] = [{'cursor': 0, 'stage': 'blocked'}]
    marker = validate(before, after)
    start = {key: len(before['replay_evidence'][history])
             for key, history in marker_cursor_histories(marker).items()
             if key not in {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}}
    missing = deepcopy(start)
    del missing['blocked_auto_cursor']
    with pytest.raises(ValueError, match='prior histories'):
        EffectPotionWindow(proof, before, after, ledger, missing)
    window = EffectPotionWindow(proof, before, after, ledger, start)
    for index, event in enumerate(trace):
        window.consume_source(event, index, window.marker_cursors)
    with pytest.raises(ValueError, match='unconsumed'):
        window.require_drained()
    missing = window.end_cursors
    del missing['blocked_auto_cursor']
    with pytest.raises(ValueError, match='crossed boundary'):
        window.consume_source({'t': 'hp', 's': 12, 'act': 1, 'floor': 1}, 2, missing)
