"""Noncombat reloads prove the same saved entry instead of importing effects."""

import copy
from pathlib import Path

import pytest

import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def rest_checkpoint(*, fault=None):
    """Minimized v7 64a36c... pattern: healed 57, but saved entry is 33."""
    location = {'act': 2, 'floor': 32}
    card = {'c': 1, 'id': 'DEFEND_SILENT', 'up': 1, 'enchantment': 'NIMBLE', 'amount': 2}
    header = {'t': 'header', 'replay_version': 7, 'character': 'SILENT', 'ascension': 0, 'seed': 'fixture',
              'floor': 0, 'starting_deck': [card], 'starting_relics': ['RING_OF_THE_SNAKE'], 'potions': []}
    room = {'t': 'room', **location, 'kind': 'restsite', 'room_type': 'restsite', 'depth': 1, 'coord': '5,14'}
    offer = {'t': 'decision', **location, 'decision_id': 51, 'decision_type': 'rest', 'source': 'rest_site',
             'choice_index': 0, 'n_presented': 2, 'n_selectable': 2, 'decline_available': False,
             'options': [{'option_index': 0, 'option_kind': 'rest_option', 'option_id': 'heal',
                          'presented': True, 'selectable': True},
                         {'option_index': 1, 'option_kind': 'rest_option', 'option_id': 'smith',
                          'presented': True, 'selectable': True}]}
    saved = {**card, 'c': 11}
    events = [header, room, offer,
              {'t': 'hp', **location, 'dst': 'player', 'd': 24, 'hp': 57, 'src': 'heal'},
              {'t': 'rest', **location, 'option': 'heal', 'decision_id': 51, 'mimicked': False},
              {'t': 'end', 'terminal_reason': 'left_run', 'is_game_over': False, 'hp': 57, 'max_hp': 82},
              {**header, **location, 'starting_deck': [saved]},
              {'t': 'resume', **location, 'hp': 33, 'gold': 50, 'deck_size': 1,
               'relics': [{'id': 'RING_OF_THE_SNAKE'}], 'potions': []},
              {'t': 'remap', **location, 'exact': True, 'cards': [{'from': 1, 'to': 11}]},
              {'t': 'deck', **location, 'cards': [saved]}, copy.deepcopy(room),
              {**copy.deepcopy(offer), 'decision_id': 52},
              {'t': 'hp', **location, 'dst': 'player', 'd': 24, 'hp': 57, 'src': 'heal'},
              {'t': 'rest', **location, 'option': 'heal', 'decision_id': 52, 'mimicked': False}]
    if fault == 'changed_option':
        events[11]['options'][1]['option_id'] = 'dig'
    elif fault == 'changed_availability':
        events[11]['options'][1]['selectable'] = False
    elif fault == 'choice_index':
        events[11]['choice_index'] = 1
    elif fault == 'offer_room':
        events[11]['floor'] -= 1
    elif fault == 'saved_size':
        events[7]['deck_size'] = True
    elif fault == 'saved_slot':
        events[6]['potions'] = events[7]['potions'] = [{'slot': False, 'id': 'SWIFT_POTION'}]
    elif fault == 'missing_offer':
        events.pop(11)
    elif fault == 'missing_presented':
        events[11]['options'][1].pop('presented')
        events[2]['options'][1].pop('presented')
    elif fault == 'room':
        events[10]['coord'] = '4,14'
    elif fault == 'nested':
        events[10]['depth'] = 2
    elif fault == 'saved_effect':
        events[6]['starting_deck'] = [{**saved, 'up': 2}]
    elif fault == 'boundary':
        events.insert(5, {'t': 'room_exit', **location, 'kind': 'restsite', 'depth': 1})
    for sequence, event in enumerate(events):
        event['s'] = sequence
    return events


def test_rest_reload_rewinds_completed_heal_to_matching_entry():
    branches, canonical = execution_restart_planning.replay_restarts(rest_checkpoint())
    assert len(branches) == 1
    metadata = branches[0][1]
    assert metadata['mode'] == 'restart_room'
    assert metadata['room'] == 'restsite'
    assert metadata['card_mapping'] == {1: 11}
    assert [event['t'] for event in canonical] == ['header', 'replay_resume', 'deck', 'room', 'decision', 'hp', 'rest']
    assert canonical[1]['hp'] == 33
    assert canonical[1]['replay_entry_surface']['decision_type'] == 'rest'
    assert branches[0][0][-1]['hp'] == 57


@pytest.mark.parametrize('fault', ['changed_option', 'changed_availability', 'choice_index', 'missing_offer',
                                   'missing_presented', 'room', 'nested', 'saved_effect', 'boundary', 'offer_room',
                                   'saved_size', 'saved_slot'])
def test_rest_reload_rejects_changed_or_unproved_entry(fault):
    with pytest.raises(execution_restart_planning.RestartPlanError):
        execution_restart_planning.replay_restarts(rest_checkpoint(fault=fault))


def run_saved_rest(monkeypatch, *, fault=None):
    import json
    before = json.loads((ROOT / 'tests/fixtures/protocol/noncombat.json').read_text())['steps'][1]['before']
    before['player'].update(hp=33, max_hp=82, gold=50)
    before['context'].update(act=2, floor=32)
    native_deck = [card for card in before['autospire']['cards'] if card['zone'] == 'deck']
    events = rest_checkpoint()
    original = [{'c': i + 1, 'id': card['kind'].split('.', 1)[1], 'up': card['upgrade']}
                for i, card in enumerate(native_deck)]
    saved = [{**card, 'c': card['c'] + 100} for card in original]
    for index, deck in ((0, original), (6, saved)):
        events[index]['character'] = 'IRONCLAD'
        events[index]['starting_deck'] = copy.deepcopy(deck)
        events[index]['starting_relics'] = [r['kind'].split('.', 1)[1] for r in before['autospire']['relics']]
    events[7]['deck_size'] = len(saved)
    events[7]['relics'] = [{'id': kind} for kind in events[6]['starting_relics']]
    events[8]['cards'] = [{'from': old['c'], 'to': new['c']} for old, new in zip(original, saved)]
    events[9]['cards'] = copy.deepcopy(saved)
    _, canonical = execution_restart_planning.replay_restarts(events)
    if fault == 'hp':
        before['player']['hp'] += 1
    elif fault == 'gold':
        before['player']['gold'] += 1
    elif fault == 'deck':
        native_deck[0]['upgrade'] += 1
    elif fault == 'enchantment':
        native_deck[0]['enchantment'] = {'kind': 'ENCHANTMENT.NIMBLE', 'amount': '2'}
    elif fault == 'relic':
        before['autospire']['relics'].pop()
    elif fault == 'potion':
        before['autospire']['potions'].append({'ref': 'p', 'index': 0, 'kind': 'POTION.SWIFT_POTION'})
    elif fault == 'options':
        before['autospire']['choices'][1]['enabled'] = False
    elif fault == 'phase':
        before['decision'] = 'card_select'
    after = copy.deepcopy(before)
    after['player']['hp'] = 57
    after['decision'] = 'map_select'
    after['autospire']['choices'] = []
    commands = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    result, _ = execution_segment._convert_segment(canonical, ROOT)
    return result, commands


def test_rest_resume_checks_saved_native_entry_before_repeating_heal(monkeypatch):
    result, commands = run_saved_rest(monkeypatch)
    assert result['error'] == 'missing terminal', result
    assert result['checks']['restored_noncombat_entry'] == 1
    assert result['checks']['restarted_room_checkpoint'] == 1
    assert len(commands) == 1


@pytest.mark.parametrize('fault', ['hp', 'gold', 'deck', 'enchantment', 'relic', 'potion', 'options', 'phase'])
def test_rest_resume_refuses_changed_native_entry_before_any_input(monkeypatch, fault):
    result, commands = run_saved_rest(monkeypatch, fault=fault)
    assert result['error'] != 'missing terminal', result
    assert commands == []


def merchant_checkpoint(*, fault=None):
    events = rest_checkpoint()
    for index in (1, 10):
        events[index].update(kind='merchant', room_type='shop')
    shop = {'t': 'shop', 'act': 2, 'floor': 32, 'gold': 50, 'removal_cost': 75, 'removal_stocked': True,
            'cards': [{'slot': 0, 'id': 'DEFEND_SILENT', 'cost': 25, 'stocked': True, 'sale': True, 'pool': 'character'}],
            'relics': [], 'potions': []}
    events[2] = copy.deepcopy(shop)
    events[11] = copy.deepcopy(shop)
    events[3] = {'t': 'buy', 'act': 2, 'floor': 32, 'kind': 'card', 'id': 'DEFEND_SILENT',
                 'cost_resource': 'gold', 'cost_current': 25, 'gold_on_hand': 25}
    events[4] = {**copy.deepcopy(shop), 'gold': 25}
    events[4]['cards'][0]['stocked'] = False
    events[12:] = []
    if fault == 'stock':
        events[11]['cards'][0]['stocked'] = False
    elif fault == 'price':
        events[11]['cards'][0]['cost'] += 1
    elif fault == 'item':
        events[11]['cards'][0]['id'] = 'STRIKE_SILENT'
    elif fault == 'gold':
        events[11]['gold'] = 25
    elif fault == 'removal':
        events[11]['removal_stocked'] = False
    elif fault == 'duplicate_slot':
        for index in (2, 11):
            events[index]['cards'].append(copy.deepcopy(events[index]['cards'][0]))
    elif fault == 'missing_inventory':
        for index in (2, 11):
            events[index].pop('potions')
    elif fault == 'saved_relics':
        events[7]['relics'] = []
    elif fault == 'saved_potions':
        events[7]['potions'] = [{'slot': 0, 'id': 'SWIFT_POTION'}]
    elif fault == 'boundary':
        events.insert(5, {'t': 'room_exit', 'act': 2, 'floor': 32, 'kind': 'merchant', 'depth': 1})
    for sequence, event in enumerate(events):
        event['s'] = sequence
    return events


def test_merchant_reload_rewinds_purchases_to_identical_entry_inventory():
    branches, canonical = execution_restart_planning.replay_restarts(merchant_checkpoint())
    assert branches[0][1]['room'] == 'merchant'
    assert canonical[1]['gold'] == 50
    assert canonical[1]['replay_entry_surface']['cards'][0]['stocked'] is True
    assert not any(e['t'] == 'buy' for e in canonical)


@pytest.mark.parametrize('fault', ['stock', 'price', 'item', 'gold', 'removal', 'duplicate_slot',
                                   'missing_inventory', 'saved_relics', 'saved_potions', 'boundary'])
def test_merchant_reload_rejects_different_saved_inventory(fault):
    with pytest.raises(execution_restart_planning.RestartPlanError):
        execution_restart_planning.replay_restarts(merchant_checkpoint(fault=fault))


def test_treasure_reload_is_not_admitted_by_room_kind_alone():
    events = rest_checkpoint()
    for index in (1, 10):
        events[index].update(kind='treasure', room_type='treasure')
    with pytest.raises(execution_restart_planning.RestartPlanError, match='unsupported room'):
        execution_restart_planning.replay_restarts(events)


def run_saved_merchant(monkeypatch, *, fault=None):
    import json
    before = json.loads((ROOT / 'tests/fixtures/protocol/noncombat.json').read_text())['steps'][6]['before']
    before['player'].update(hp=33, gold=50)
    events = merchant_checkpoint()
    deck = [card for card in before['autospire']['cards'] if card['zone'] == 'deck']
    original = [{'c': i + 1, 'id': card['kind'].split('.', 1)[1], 'up': card['upgrade']}
                for i, card in enumerate(deck)]
    saved = [{**card, 'c': card['c'] + 100} for card in original]
    for index, cards in ((0, original), (6, saved)):
        events[index].update(character='IRONCLAD', starting_deck=copy.deepcopy(cards),
                             starting_relics=[r['kind'].split('.', 1)[1] for r in before['autospire']['relics']],
                             potions=[{'slot': p['index'], 'id': p['kind'].split('.', 1)[1]}
                                      for p in before['autospire']['potions']])
    events[7].update(deck_size=len(saved), relics=[{'id': r} for r in events[6]['starting_relics']],
                     potions=copy.deepcopy(events[6]['potions']))
    events[8]['cards'] = [{'from': old['c'], 'to': new['c']} for old, new in zip(original, saved)]
    events[9]['cards'] = copy.deepcopy(saved)
    for index in (2, 11):
        for category, action in (('cards', 'buy_card'), ('relics', 'buy_relic'), ('potions', 'buy_potion')):
            ids = {c['index']: c['kind'].split('.', 1)[1] for c in before['autospire']['choices'] if c['action'] == action}
            events[index][category] = [{'slot': item['index'], 'cost': item['cost'], 'stocked': item['is_stocked'],
                                        **({'id': ids[item['index']]} if item['is_stocked'] else {}),
                                        **({'sale': item['on_sale']} if category == 'cards' else {})}
                                       for item in before[category]]
        removal = [c for c in before['autospire']['choices'] if c['action'] == 'remove_card']
        events[index].update(removal_cost=removal[0]['price'], removal_stocked=True)
    initial = json.loads((ROOT / 'tests/fixtures/protocol/noncombat.json').read_text())['steps'][8]['after']
    initial['player'] = copy.deepcopy(before['player'])
    node = initial['autospire']['legal_actions'][0]['command']['args']
    for index in (1, 10):
        events[index]['coord'] = f"{node['col']},{node['row']}"
    _, canonical = execution_restart_planning.replay_restarts(events)
    choices = before['autospire']['choices']
    purchase = next(c for c in choices if c['action'] == 'buy_card')
    removal = next(c for c in choices if c['action'] == 'remove_card')
    if fault == 'price':
        purchase['price'] += 1
    elif fault == 'item':
        purchase['kind'] = 'CARD.WRONG'
    elif fault == 'stock':
        choices.remove(purchase)
    elif fault == 'extra_stock':
        choices.append({**copy.deepcopy(purchase), 'index': 999})
    elif fault == 'removal_price':
        removal['price'] += 1
    elif fault == 'removal_absent':
        choices.remove(removal)
    elif fault == 'removal_disabled':
        removal['enabled'] = False
    elif fault == 'stock_snapshot':
        before['cards'][0]['is_stocked'] = not before['cards'][0]['is_stocked']
    elif fault == 'sale':
        before['cards'][0]['on_sale'] = not before['cards'][0]['on_sale']

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return copy.deepcopy(initial)

        def submit(self, prefix, *, revision):
            assert prefix[0] == 'select_map_node'
            return copy.deepcopy(before)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(canonical, ROOT)[0]


def test_merchant_resume_checks_every_native_inventory_item_and_removal_price(monkeypatch):
    result = run_saved_merchant(monkeypatch)
    assert result['error'] == 'missing terminal', result
    assert result['checks']['restored_noncombat_entry'] == 1


@pytest.mark.parametrize('fault', ['price', 'item', 'stock', 'extra_stock', 'removal_price', 'removal_absent',
                                   'removal_disabled', 'stock_snapshot', 'sale'])
def test_merchant_resume_rejects_native_inventory_difference(monkeypatch, fault):
    result = run_saved_merchant(monkeypatch, fault=fault)
    assert result['error'] in {'native resumed merchant inventory mismatch', 'native resumed merchant removal mismatch',
                               'native resumed merchant stock snapshot mismatch', 'native resumed merchant sale mismatch'}, result
