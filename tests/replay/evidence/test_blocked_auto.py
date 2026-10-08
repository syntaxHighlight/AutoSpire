"""Blocked auto receipts require a real input and the complete independent chain."""
import json
from copy import deepcopy

import pytest

from autospire.replay.evidence.blocked_auto import BlockedAutoTimeline


def fixture():
    domain = dict(combat_ref='combat', player_ref='player', player_kind='CHARACTER.IRONCLAD',
                  pcs_ref='pcs', act=1, floor=17, act_floor=17)
    ledger = BlockedAutoTimeline(**domain)
    identity = dict(**domain, operation_id=1, card_ref='card', card_kind='CARD.STRIKE_IRONCLAD', upgrade=0,
        card_owner_ref='player', round=5, initial_pile='Hand', auto_type='default', should_play=False,
        preventer_ref='power', preventer_kind='POWER.RINGING_POWER', target_ref=None, target_kind=None)
    rows = []
    details = dict.fromkeys(('destination', 'index', 'receipt_cursor', 'result_success', 'result_old_pile',
                             'result_target_pile', 'position', 'skip_visuals'))
    for i, stage in enumerate(('blocked', 'to_play_receipt', 'to_play_completed',
                               'to_result_receipt', 'to_result_completed')):
        row = dict(**identity, **details, cursor=i, stage=stage, error=None,
                   first_cursor=None, completed=None, target_pile=None)
        if i in (1, 3):
            row.update(destination='Play' if i == 1 else 'Discard', index=0, position='Bottom', skip_visuals=False)
        elif i in (2, 4):
            row.update(receipt_cursor=i-1, result_success=True, result_old_pile='Hand' if i == 2 else 'Play',
                       result_target_pile='Play' if i == 2 else 'Discard')
        rows.append(row)
    rows.append(dict(**identity, **details, cursor=5, stage='outer_completed', error=None,
                     first_cursor=0, completed=True, target_pile='Discard'))
    before = dict(blocked_auto_history_version=2, blocked_auto_combat_ref='combat', blocked_auto_player_ref='player',
                  blocked_auto_events=[], pending_blocked_auto=[], creature_combat_ref='combat',
                  energy_player_ref='player', energy_pcs_ref='pcs')
    after = {**deepcopy(before), 'blocked_auto_events': rows}
    state = dict(round=5, context=dict(act=1, floor=17), replay_evidence=before,
                 autospire=dict(cards=[dict(ref='card', kind='CARD.STRIKE_IRONCLAD', upgrade=0, zone='hand')]))
    source = dict(t='play_blocked', s=1347, act=1, floor=17, c=242, id='STRIKE_IRONCLAD', up=0,
                  reason='blocked', preventer='RINGING_POWER', auto_type='default')
    proof = ledger.freeze_input(state, action=('end_turn',), source_index=1349,
        source_event=dict(t='end_turn', s=1349, act=1, floor=17, side='player', round=5, n=5),
        submitted_index=1347, submitted_sequence=1347, room_sequence=1200,
        previous_hand=[242], card_refs={242: 'card'}, source_receipts=((1347, json.dumps(dict(
            t='discard', s=1347, c=242, id='STRIKE_IRONCLAD', up=0, act=1, floor=17), sort_keys=True)),))
    return ledger, state, after, source, proof


def test_complete_owned_chain_consumes_once_without_normal_play_or_departure():
    ledger, _, after, source, proof = fixture()
    ledger.bind_after_input(after, proof)
    assert ledger.cursor == 0
    with pytest.raises(ValueError, match='unconsumed'):
        ledger.require_idle()
    transfer = ledger.consume_source(source, 1347, proof, ceiling=6)
    assert transfer.card_id == 242 and transfer.card_ref == 'card' and transfer.last_cursor == 5
    ledger.require_idle()
    ledger.require_flush_boundary(dict(round=5, blocked_auto_cursor=6, blocked_auto_pending=[]), source_round=5, flush_index=0)
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof)


@pytest.mark.parametrize('index,key,value', [
    (0, 'player_ref', 'foreign'), (0, 'pcs_ref', 'foreign'), (0, 'combat_ref', 'foreign'),
    (0, 'card_owner_ref', 'foreign'), (0, 'player_kind', 'CHARACTER.SILENT'), (0, 'round', 6),
    (0, 'round', 5.0), (0, 'card_ref', 'foreign'), (0, 'upgrade', False), (0, 'should_play', 0),
    (0, 'preventer_kind', 'POWER.OTHER'), (0, 'preventer_ref', None), (0, 'initial_pile', 'Draw'),
    (0, 'auto_type', 'random'), (0, 'operation_id', True), (0, 'operation_id', 2),
    (0, 'target_kind', 'MONSTER.OTHER'), (5, 'completed', 1), (5, 'completed', False),
    (5, 'first_cursor', True), (5, 'first_cursor', 1), (5, 'first_cursor', -1),
    (5, 'target_pile', None), (5, 'target_pile', 'discard'), (5, 'error', 'fault'),
    (5, 'operation_id', 2), (5, 'card_ref', 'foreign'), (5, 'result_success', True),
])
def test_false_permission_or_invalid_outer_completion_never_consumes(index, key, value):
    ledger, _, after, source, proof = fixture()
    after['blocked_auto_events'][index][key] = value
    with pytest.raises(ValueError):
        ledger.bind_after_input(after, proof)
        ledger.consume_source(source, 1347, proof)
    assert ledger.cursor == 0


@pytest.mark.parametrize('key,value', [('c', True), ('c', 999), ('id', 'DEFEND_IRONCLAD'), ('up', False),
    ('reason', 'unplayable'), ('preventer', 'OTHER'), ('auto_type', None), ('floor', 17.0),
    ('act', True), ('target_cid', 9), ('src', 'enemy')])
def test_source_is_an_assertion_of_bound_instance_not_transfer_permission(key, value):
    ledger, _, after, source, proof = fixture()
    ledger.bind_after_input(after, proof)
    source[key] = value
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof)
    assert ledger.cursor == 0


@pytest.mark.parametrize('pending', [[dict(operation_id=1, status='awaiting_helper')],
    [dict(operation_id=1, status='failed')], [dict(operation_id=1, status='blocked')],
    [dict(operation_id=1, status='to_play_completed')]])
def test_five_rows_do_not_substitute_for_original_outer_helper_completion(pending):
    ledger, _, after, source, proof = fixture()
    after['blocked_auto_events'].pop()
    after['pending_blocked_auto'] = pending
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError, match='helper'):
        ledger.consume_source(source, 1347, proof)
    with pytest.raises(ValueError, match='pending'):
        ledger.require_idle()


@pytest.mark.parametrize('ceiling', [False, 0, 1, 4, 5, 7])
def test_completion_after_actual_marker_cannot_be_consumed(ceiling):
    ledger, _, after, source, proof = fixture()
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof, ceiling=ceiling)
    assert ledger.cursor == 0


def test_prefix_capability_and_flush_cursors_are_strict_and_frozen():
    ledger, _, after, source, proof = fixture()
    ledger.bind_after_input(after, proof)
    ledger.consume_source(source, 1347, proof)
    rewritten = deepcopy(after)
    rewritten['blocked_auto_events'][4]['result_success'] = 1
    with pytest.raises(ValueError, match='prefix'):
        ledger.observe(rewritten)
    after['blocked_auto_history_version'] = True
    with pytest.raises(ValueError, match='capability'):
        ledger.observe(after)
    for cursor in (None, 0, True, 6.0, 7):
        with pytest.raises(ValueError):
            ledger.require_flush_boundary(dict(round=5, blocked_auto_cursor=cursor), source_round=5, flush_index=0)


def test_card_model_preventer_matches_full_native_model_id_entry():
    ledger, _, after, source, proof = fixture()
    source['preventer'] = 'NORMALITY'
    for row in after['blocked_auto_events']:
        row['preventer_kind'] = 'CARD.NORMALITY'
    ledger.bind_after_input(after, proof)
    assert ledger.consume_source(source, 1347, proof).preventer_kind == 'CARD.NORMALITY'


@pytest.mark.parametrize('kind', ['NORMALITY', '.NORMALITY', 'CARD..NORMALITY', 'card.NORMALITY', 'CARD.NORMALITY.extra'])
def test_preventer_entry_suffix_cannot_hide_malformed_native_model_id(kind):
    ledger, _, after, source, proof = fixture()
    source['preventer'] = 'NORMALITY'
    for row in after['blocked_auto_events']:
        row['preventer_kind'] = kind
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof)


@pytest.mark.parametrize('fault', [None, 'missing', 'foreign_card', 'future', 'before_input', 'wrong_origin', 'false_cursor'])
def test_slydiscard_owns_movement_but_requires_previously_consumed_source_departure(fault):
    ledger, _, after, source, proof = fixture()
    source['auto_type'] = 'slydiscard'
    for row in after['blocked_auto_events']:
        row.update(auto_type='slydiscard', initial_pile='Discard')
    after['blocked_auto_events'][2]['result_old_pile'] = 'Discard'
    departure = dict(event='discard', card_id=242, source_index=1347, sequence=1347,
                     native_cursor=0, origin='native_card_departure', source_event=dict(
                         t='discard', s=1347, c=242, id='STRIKE_IRONCLAD', up=0, act=1, floor=17))
    source['s'] = 1348
    if fault == 'missing':
        departure = None
    elif fault == 'foreign_card':
        departure['card_id'] = 999
    elif fault == 'future':
        departure['source_index'] = 1348
    elif fault == 'before_input':
        departure['source_index'] = 1346
    elif fault == 'wrong_origin':
        departure['origin'] = 'source_only'
    elif fault == 'false_cursor':
        departure['native_cursor'] = False
    ledger.bind_after_input(after, proof)
    if fault:
        with pytest.raises(ValueError, match='discard receipt'):
            ledger.consume_source(source, 1348, proof, departure=departure)
        assert ledger.cursor == 0
    else:
        assert ledger.consume_source(source, 1348, proof, departure=departure).initial_pile == 'Discard'
        ledger.require_idle()


def test_native_hand_extras_never_create_source_instance_bindings():
    ledger, state, after, source, _ = fixture()
    state['autospire']['cards'].append(dict(ref='unbound', kind='CARD.STRIKE_IRONCLAD', upgrade=0, zone='hand'))
    proof = ledger.freeze_input(state, action=('end_turn',), source_index=1349,
        source_event=dict(t='end_turn', s=1349, act=1, floor=17), submitted_index=1347,
        submitted_sequence=1347, room_sequence=1200, previous_hand=[242], card_refs={242: 'card'})
    for row in after['blocked_auto_events']:
        row['card_ref'] = 'unbound'
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof)


@pytest.mark.parametrize('pending', [None, False, {}, [dict(operation_id=1, status='awaiting_helper')]])
def test_final_helper_completion_cannot_rewrite_an_earlier_flush_boundary(pending):
    ledger, _, after, source, proof = fixture()
    ledger.bind_after_input(after, proof)
    ledger.consume_source(source, 1347, proof)
    assert ledger.pending == []
    with pytest.raises(ValueError, match='flush capture'):
        ledger.require_flush_boundary(dict(round=5, blocked_auto_cursor=6, blocked_auto_pending=pending),
                                      source_round=5, flush_index=0)


def test_supplied_target_cannot_borrow_an_instance_outside_actual_input():
    ledger, _, after, source, proof = fixture()
    for row in after['blocked_auto_events']:
        row.update(target_ref='foreign', target_kind='MONSTER.JAW_WORM')
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError, match='target'):
        ledger.consume_source(source, 1347, proof)


@pytest.mark.parametrize('key,value', [('source_index', 1346), ('sequence', 1346), ('source_index', 1347.0),
                                      ('source_event', dict(t='discard', s=1347, c=242,
                                           id='STRIKE_IRONCLAD', up=0, act=1, floor=17, unexpected=True))])
def test_discard_source_receipt_must_match_frozen_whole_row_index_and_sequence(key, value):
    ledger, _, after, source, proof = fixture()
    source.update(s=1348, auto_type='slydiscard')
    for row in after['blocked_auto_events']:
        row.update(auto_type='slydiscard', initial_pile='Discard')
    after['blocked_auto_events'][2]['result_old_pile'] = 'Discard'
    departure = dict(event='discard', card_id=242, source_index=1347, sequence=1347,
                     native_cursor=0, origin='native_card_departure', source_event=dict(
                         t='discard', s=1347, c=242, id='STRIKE_IRONCLAD', up=0, act=1, floor=17))
    departure[key] = value
    ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError, match='discard receipt'):
        ledger.consume_source(source, 1348, proof, departure=departure)
    assert ledger.cursor == 0


@pytest.mark.parametrize('extra_diagnostics', [0, 1, 7])
def test_frozen_outer_receipt_owns_completion_without_fixed_internal_path(extra_diagnostics):
    ledger, _, after, source, proof = fixture()
    entry, completion = after['blocked_auto_events'][0], after['blocked_auto_events'][-1]
    rows = [entry]
    for cursor in range(1, extra_diagnostics + 1):
        # Diagnostic implementation details carry identity but do not authorize
        # source consumption; a different internal path needs no Python rules.
        diagnostic = dict(entry, cursor=cursor, stage='native_diagnostic',
                          destination='Exhaust', position='Top', skip_visuals=True)
        rows.append(diagnostic)
    rows.append(dict(completion, cursor=len(rows)))
    after['blocked_auto_events'] = rows
    ledger.bind_after_input(after, proof)
    transfer = ledger.consume_source(source, 1347, proof)
    assert transfer.target_pile == 'Discard'
    assert ledger.cursor == len(rows)
    ledger.require_idle()


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'nested', 'outside_input', 'at_marker'])
def test_only_unique_same_operation_completion_inside_actual_input_can_be_consumed(fault):
    ledger, _, after, source, proof = fixture()
    rows = after['blocked_auto_events']
    if fault == 'missing':
        rows.pop()
    elif fault == 'duplicate':
        rows.append(dict(rows[-1], cursor=6))
    elif fault == 'nested':
        rows[2]['operation_id'] = 2
    if fault == 'duplicate':
        with pytest.raises(ValueError, match='duplicate'):
            ledger.bind_after_input(after, proof)
        return
    if fault == 'outside_input':
        completion = rows.pop()
        ledger.bind_after_input(after, proof)
        later = deepcopy(after)
        later['blocked_auto_events'].append(completion)
        ledger.observe(later)
    else:
        ledger.bind_after_input(after, proof)
    with pytest.raises(ValueError):
        ledger.consume_source(source, 1347, proof, ceiling=5 if fault == 'at_marker' else None)
    assert ledger.cursor == 0
