"""A self-discounting relic's displayed receipt is not its actual debit."""

import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from autospire.replay.evidence.shop_relic import MembershipCardPurchase

ROOT = Path(__file__).parents[3]


def purchase():
    fixture = json.loads((ROOT / 'tests/fixtures/replay/membership-purchase.json').read_text())
    logs, before = fixture['source'], fixture['before']
    after = copy.deepcopy(before)
    after['player']['gold'] = 116
    after['player']['relics'].append({'name': 'Membership Card'})
    after['autospire']['relics'].append({'ref': 'membership-owned', 'kind': 'RELIC.MEMBERSHIP_CARD'})
    choice = next(c for c in before['autospire']['choices'] if c['kind'] == 'RELIC.MEMBERSHIP_CARD')
    after['autospire']['choices'] = [c for c in after['autospire']['choices'] if c['ref'] != choice['ref']]
    for c in after['autospire']['choices']:
        if type(c.get('price')) is int:
            c['price'] //= 2
    after['autospire']['legal_actions'] = [a for a in after['autospire']['legal_actions']
                                         if choice['ref'] not in a['tokens']]
    old = before['replay_evidence']['gold_changes']
    after['replay_evidence']['gold_changes'].append({
        'cursor': len(old), 'before': 324, 'after': 116, 'delta': -208,
        'operation': 'lose_gold', 'requested': 208, 'loss_type': 'Spent', 'was_stolen_back': None,
        'player_ref': before['replay_evidence']['energy_player_ref'],
        'player_kind': before['autospire']['character'], 'act': 1, 'floor': 14, 'act_floor': 14,
        'room_type': 'Shop', 'room_kind': None, 'round': None,
        'actor_ref': None, 'actor_kind': None, 'actor_slot': None, 'cause_ref': None, 'cause_kind': None})
    return logs, before, after, choice


def bind(logs, before):
    return MembershipCardPurchase(logs, 3, before, logs[0], logs[1], logs[0]['s'])


def test_actual_stock_debit_and_post_acquisition_receipt_are_separate():
    logs, before, after, choice = purchase()
    original = copy.deepcopy((logs, before, after))
    proof = bind(logs, before)
    proof.require_input(('buy_relic', choice['ref']), logs[3])
    evidence = proof.observe_completion(after)
    assert evidence['cost'] == 208
    assert evidence['recorded_cost_current'] == 104
    assert evidence['gold_before'] - evidence['gold_after'] == 208
    assert (logs, before, after) == original


@pytest.mark.parametrize('field,value', [('cost_current', 0), ('cost_current', 103),
    ('cost_current', True), ('slot', True), ('gold_on_hand', 117), ('cost_resource', 'hp'),
    ('id', 'OTHER'), ('floor', 15)])
def test_source_receipt_mutations_reject(field, value):
    logs, before, _, _ = purchase()
    logs[3][field] = value
    with pytest.raises(ValueError):
        bind(logs, before)


@pytest.mark.parametrize('fault', ['price', 'disabled', 'duplicate', 'owned', 'prompt', 'round',
                                  'stock', 'balance', 'completed_stock', 'missing_history', 'order'])
def test_unproved_purchase_boundary_rejects(fault):
    logs, before, _, choice = purchase()
    if fault == 'price':
        choice['price'] = 104
    elif fault == 'disabled':
        choice['enabled'] = False
    elif fault == 'duplicate':
        before['autospire']['choices'].append(copy.deepcopy(choice))
    elif fault == 'owned':
        before['autospire']['relics'].append({'ref': 'old-membership', 'kind': 'RELIC.MEMBERSHIP_CARD'})
    elif fault == 'prompt':
        before['autospire']['prompt'] = {'kind': 'card_select'}
    elif fault == 'round':
        before['round'] = 1
    elif fault == 'stock':
        logs[1]['relics'][2]['stocked'] = False
    elif fault == 'balance':
        before['player']['gold'] = 325
    elif fault == 'completed_stock':
        logs[4]['relics'][2]['stocked'] = True
    elif fault == 'missing_history':
        before['replay_evidence'].pop('gold_history_version')
    elif fault == 'order':
        logs[2]['s'] = logs[3]['s']
    with pytest.raises(ValueError):
        bind(logs, before)


@pytest.mark.parametrize('fault', ['amount', 'actor', 'owner', 'assignment', 'extra_refund',
                                  'old_history', 'hp', 'missing_relic', 'same_ref', 'still_stocked'])
def test_native_receipt_and_side_effects_must_match(fault):
    logs, before, after, choice = purchase()
    proof = bind(logs, before)
    row = after['replay_evidence']['gold_changes'][-1]
    if fault == 'amount':
        row['requested'] = 104
    elif fault == 'actor':
        row['actor_ref'] = 'unrelated'
    elif fault == 'owner':
        row['player_ref'] = 'unrelated'
    elif fault == 'assignment':
        row['operation'] = 'assignment'
    elif fault == 'extra_refund':
        after['replay_evidence']['gold_changes'].append(dict(row, delta=0))
    elif fault == 'old_history':
        after['replay_evidence']['gold_changes'][0]['delta'] += 1
    elif fault == 'hp':
        after['player']['hp'] -= 1
    elif fault == 'missing_relic':
        after['autospire']['relics'].pop()
    elif fault == 'same_ref':
        after['autospire']['relics'][-1]['ref'] = after['autospire']['relics'][0]['ref']
    elif fault == 'still_stocked':
        after['autospire']['choices'].append(choice)
    with pytest.raises(ValueError):
        proof.observe_completion(after)


def test_proof_owns_original_receipt_and_exact_native_input():
    logs, before, _, choice = purchase()
    proof = bind(logs, before)
    logs[3]['cost_current'] = 208
    with pytest.raises(ValueError, match='unbound payment input'):
        proof.require_input(('buy_relic', choice['ref']), logs[3])


@pytest.mark.parametrize('field,value', [('s', 706.0), ('floor', 14.0), ('act', True), ('slot', 2.0),
                                       ('cost_current', 104.0)])
def test_frozen_input_receipt_is_type_sensitive(field, value):
    logs, before, _, choice = purchase()
    proof = bind(logs, before)
    event = copy.deepcopy(logs[3])
    event[field] = value
    with pytest.raises(ValueError, match='unbound payment input'):
        proof.require_input(('buy_relic', choice['ref']), event)


@pytest.mark.parametrize('field', ['round', 'room_kind', 'actor_ref', 'actor_kind', 'actor_slot',
                                  'cause_ref', 'cause_kind'])
def test_native_noncombat_receipt_requires_explicit_null_domain_fields(field):
    logs, before, after, _ = purchase()
    proof = bind(logs, before)
    del after['replay_evidence']['gold_changes'][-1][field]
    with pytest.raises(ValueError):
        proof.observe_completion(after)


@pytest.mark.parametrize('field,value', [('cursor', 0.0), ('requested', True), ('delta', True)])
def test_native_gold_prefix_is_frozen_with_types(field, value):
    logs, before, after, _ = purchase()
    # Make one original native field equal by Python coercion, then rewrite its
    # type after binding. This is a prefix mutation, not a new debit amount.
    before['replay_evidence']['gold_changes'][0][field] = 1 if value is True else 0
    after['replay_evidence']['gold_changes'][0][field] = value
    proof = bind(logs, before)
    with pytest.raises(ValueError, match='missing exact native debit'):
        proof.observe_completion(after)


def run_converter_purchase(monkeypatch, version, *, fault=None, act2=False, requested=None, entry=False):
    logs, before, after, choice = purchase()
    if not entry:
        logs[0].pop('coord')  # This fixture starts inside the merchant, without a map input.
    before['replay_evidence']['gold_changes'] = []
    after['replay_evidence']['gold_changes'] = [after['replay_evidence']['gold_changes'][-1]]
    after['replay_evidence']['gold_changes'][0]['cursor'] = 0
    row = after['replay_evidence']['gold_changes'][0]
    if act2:
        for event in logs:
            event.update(act=2, floor=19)
        for state in (before, after):
            state['context'].update(act=2, floor=2)
        row.update(act=2, floor=19, act_floor=2)
    if requested is not None:
        row['requested'] = requested
    if fault == 'after_location':
        after['context']['floor'] = 999
    elif fault == 'after_act':
        after['context']['act'] = 999
    elif fault == 'after_context_type':
        after['context']['floor'] = float(after['context']['floor'])
    elif fault == 'after_room_type':
        after['context']['room_type'] = 'Monster'
    elif fault == 'after_round':
        after['round'] = 1
    elif fault == 'gold_round':
        row['round'] = 999
    elif fault == 'gold_act_floor_float':
        row['act_floor'] = float(row['act_floor'])
    elif fault == 'gold_act_floor_bool':
        row['act_floor'] = True
    elif fault == 'gold_actor_slot':
        row['actor_slot'] = 0
    elif fault == 'gold_missing_round':
        del row['round']
    elif fault == 'history_type_rewrite':
        after['replay_evidence']['gold_history_version'] = True
    elif fault == 'resource_type_rewrite':
        after['player']['max_hp'] = float(after['player']['max_hp'])
    elif fault == 'evidence_type_rewrite':
        before['replay_evidence']['unchanged_receipt'] = {'cursor': 1}
        after['replay_evidence']['unchanged_receipt'] = {'cursor': 1.0}
    elif fault == 'before_native_act':
        before['context']['act'] = after['context']['act'] = 999
    elif fault == 'before_native_floor_type':
        before['context']['floor'] = after['context']['floor'] = 14.0
    elif fault == 'act2_wrong_cumulative_floor':
        row['floor'] = 2
    elif fault == 'act2_wrong_act_floor':
        row['act_floor'] = 19
    elif fault == 'stolen_false':
        row['was_stolen_back'] = False
    elif fault == 'stolen_true':
        row['was_stolen_back'] = True
    elif fault == 'stolen_zero':
        row['was_stolen_back'] = 0
    elif fault == 'stolen_missing':
        del row['was_stolen_back']
    map_state = None
    if entry:
        room = logs[0]
        room.update(room_type='shop', point_type='shop', depth=1)
        logs[:2] = [logs[1], room]
        map_state = copy.deepcopy(before)
        map_state['decision'] = 'map_select'
        col, map_row = map(int, room['coord'].split(','))
        map_state['autospire'].update(choices=[], map=[{'ref': 'merchant-node', 'col': col, 'row': map_row,
                                                      'kind': 'shop', 'visited': False, 'current': False,
                                                      'children': []}],
            legal_actions=[{'tokens': ['select_map_node', 'merchant-node'],
                            'command': {'cmd': 'action', 'action': 'select_map_node',
                                        'args': {'col': col, 'row': map_row}}}])
        if fault == 'entry_nonmerchant':
            room['kind'] = 'event'
        elif fault == 'entry_location':
            room['floor'] += 1
        elif fault == 'entry_depth_bool':
            room['depth'] = True
        elif fault == 'entry_extra_event':
            logs.insert(2, {'t': 'gold', 'act': room['act'], 'floor': room['floor'],
                            'gold': before['player']['gold']})
    deck = [{'c': i + 1, 'id': c['kind'].split('.', 1)[1], 'up': c['upgrade']}
            for i, c in enumerate(before['autospire']['cards']) if c['zone'] == 'deck']
    events = [{'t': 'header', 's': 0, 'replay_version': version, 'character': 'IRONCLAD',
               'ascension': 0, 'seed': 'membership', 'starting_deck': deck,
               'potions': [{'id': p['kind'].split('.', 1)[1], 'slot': p['index']}
                           for p in before['autospire']['potions']]}] + logs
    for i, event in enumerate(events):
        event['s'] = i
    submitted = []

    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return map_state if entry else before
        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            if prefix == ('select_map_node', 'merchant-node'):
                return before
            return after

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    return result, samples, submitted, choice


@pytest.mark.parametrize('version', [6, 7])
def test_converter_uses_original_cost_for_native_gold_ledger(monkeypatch, version):
    result, samples, submitted, choice = run_converter_purchase(monkeypatch, version)
    assert result['error'] == 'missing terminal', result
    assert submitted == [('buy_relic', choice['ref'])]
    assert result['normalized_shop_payments'][0]['cost'] == 208
    assert result['checks']['shop_payment'] == 1
    assert samples == []  # No later checked combat: purchase remains unexported.


@pytest.mark.parametrize('version', [6, 7])
@pytest.mark.parametrize('fault', ['after_location', 'after_act', 'after_context_type', 'after_room_type',
                                  'after_round', 'gold_round', 'gold_act_floor_float', 'gold_act_floor_bool',
                                  'gold_actor_slot', 'gold_missing_round', 'history_type_rewrite',
                                  'resource_type_rewrite', 'evidence_type_rewrite', 'before_native_act',
                                  'before_native_floor_type'])
def test_full_converter_rejects_noncombat_domain_and_typed_evidence_mutations(monkeypatch, version, fault):
    result, samples, submitted, _ = run_converter_purchase(monkeypatch, version, fault=fault)
    assert result['error'] != 'missing terminal', result
    assert result['normalized_shop_payments'] == [] and result['checks'].get('shop_payment', 0) == 0
    assert samples == [] and len(submitted) == (0 if fault.startswith('before_') else 1)


@pytest.mark.parametrize('version', [6, 7])
@pytest.mark.parametrize('requested', [208.0, '208.00', Decimal('208.00')])
def test_decimal_payment_request_remains_valid_at_act_two(monkeypatch, version, requested):
    result, samples, submitted, _ = run_converter_purchase(monkeypatch, version, act2=True, requested=requested)
    assert result['error'] == 'missing terminal', result
    assert result['normalized_shop_payments'][0]['cost'] == 208
    assert len(submitted) == 1 and samples == []


@pytest.mark.parametrize('version', [6, 7])
@pytest.mark.parametrize('fault', ['act2_wrong_cumulative_floor', 'act2_wrong_act_floor'])
def test_act_two_receipt_keeps_cumulative_and_native_act_floor_domains_separate(monkeypatch, version, fault):
    result, samples, submitted, _ = run_converter_purchase(monkeypatch, version, act2=True, fault=fault)
    assert result['error'] != 'missing terminal' and result['normalized_shop_payments'] == [], result
    assert samples == [] and len(submitted) == 1


def actual_purchase():
    fixture = json.loads((ROOT / 'tests/fixtures/replay/membership-payment-actual.json').read_text())
    logs = fixture['windows']['cd4d1c83eadfc0aa']['source']
    before, after = fixture['before'], fixture['after']
    choice = next(c for c in before['autospire']['choices'] if c['kind'] == 'RELIC.MEMBERSHIP_CARD')
    assert fixture['command'] == {'cmd': 'action', 'action': 'buy_relic', 'args': {'relic_index': choice['index']}}
    return logs, before, after, choice


def test_captured_actual_before_after_pair_proves_exact_null_lose_gold_receipt():
    logs, before, after, choice = actual_purchase()
    original = copy.deepcopy((logs, before, after))
    assert after['replay_evidence']['gold_changes'][-1]['was_stolen_back'] is None
    proof = bind(logs, before)
    proof.require_input(('buy_relic', choice['ref']), logs[3])
    assert proof.observe_completion(after)['cost'] == 208
    assert (logs, before, after) == original


@pytest.mark.parametrize('value', [False, True, 0, 'null', 'missing'])
def test_captured_actual_lose_gold_null_is_not_a_generic_nullable_boolean(value):
    logs, before, after, _ = actual_purchase()
    proof = bind(logs, before)
    row = after['replay_evidence']['gold_changes'][-1]
    if value == 'missing':
        del row['was_stolen_back']
    else:
        row['was_stolen_back'] = value
    with pytest.raises(ValueError, match='native debit provenance mismatch'):
        proof.observe_completion(after)


@pytest.mark.parametrize('version', [6, 7])
@pytest.mark.parametrize('fault', ['stolen_false', 'stolen_true', 'stolen_zero', 'stolen_missing'])
def test_full_converter_lose_gold_requires_the_pinned_null_contract(monkeypatch, version, fault):
    result, samples, submitted, _ = run_converter_purchase(monkeypatch, version, fault=fault)
    assert result['normalized_shop_payments'] == [] and samples == []
    assert result['error'] == 'MEMBERSHIP_CARD native debit provenance mismatch'
    assert len(submitted) == 1


def test_v7_pre_entry_stock_is_bound_by_the_actual_map_input(monkeypatch):
    result, samples, submitted, choice = run_converter_purchase(monkeypatch, 7, entry=True)
    assert result['error'] == 'missing terminal', result
    assert submitted == [('select_map_node', 'merchant-node'), ('buy_relic', choice['ref'])]
    assert result['normalized_shop_payments'][0]['cost'] == 208
    assert result['checks']['shop_payment'] == 1 and samples == []


@pytest.mark.parametrize('fault', ['entry_nonmerchant', 'entry_location', 'entry_depth_bool',
                                  'entry_extra_event', 'after_location', 'gold_round',
                                  'history_type_rewrite', 'resource_type_rewrite'])
def test_v7_pre_entry_stock_does_not_skip_an_unbound_room_or_effect(monkeypatch, fault):
    result, samples, submitted, _ = run_converter_purchase(monkeypatch, 7, entry=True, fault=fault)
    assert result['error'] != 'missing terminal', result
    assert result['normalized_shop_payments'] == [] and samples == []
    assert submitted[0] == ('select_map_node', 'merchant-node')
    assert len(submitted) <= 2


@pytest.mark.parametrize('run_hash', ['90261a633450a453', '56b0b9ffb84da721',
                                    'e6f8a90a0ee67333', '5db4cf4927115c51'])
def test_all_four_captured_v7_source_shapes_require_the_exact_mid_window_room(run_hash):
    fixture = json.loads((ROOT / 'tests/fixtures/replay/membership-payment-actual.json').read_text())
    logs = fixture['windows'][run_hash]['source']
    assert [e['t'] for e in logs] == ['shop', 'room', 'relic', 'buy', 'shop']
    # Only this native entry projection is synthetic: the four source windows
    # are immutable raw extracts, while the sole captured completion is cd4d.
    _, before, _, choice = actual_purchase()
    before['context'].update(act=logs[1]['act'], floor=logs[1]['floor'])
    before['player']['gold'] = logs[0]['gold']
    choice['price'] = next(r['cost'] for r in logs[0]['relics'] if r.get('id') == 'MEMBERSHIP_CARD')
    proof = MembershipCardPurchase(logs, 3, before, logs[1], logs[0], logs[1]['s'])
    proof.require_input(('buy_relic', choice['ref']), logs[3])
    wrong_room = copy.deepcopy(logs[1])
    wrong_room['depth'] = 1.0
    with pytest.raises(ValueError, match='unbound adjacent merchant entry'):
        MembershipCardPurchase(logs, 3, before, wrong_room, logs[0], wrong_room['s'])
    with pytest.raises(ValueError, match='unbound merchant boundary'):
        MembershipCardPurchase(logs, 3, before, logs[1], logs[0], logs[0]['s'])
