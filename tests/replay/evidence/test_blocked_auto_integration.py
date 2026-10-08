"""A rejected auto transfer consumes its own cursor before flush or another input."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_blocked_auto import fixture as blocked_fixture

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, fault=None, capability=True, manual=False, sly=False, drawn=False, pending_discard=False,
           receipt_fault=None, roomless=False, roomless_source_location=None):
    before = json.loads((ROOT / 'tests/fixtures/replay/generated-card-states.json').read_text())['frames']['before']
    before['context'].update(act=1, floor=2)
    hand = [card for card in before['autospire']['cards'] if card['zone'] == 'hand']
    before['replay_evidence'] = dict(card_payment_version=1, hand_flush_version=1, card_departure_version=1,
        played_cards=[], generated_cards=[], selections=[], card_departures=[], hand_flushes=[], spawned_enemies=[],
        drawn_cards=[dict(ref=c['ref'], kind=c['kind'], turn_start=True) for c in hand],
        creature_combat_ref='combat', energy_player_ref='player', energy_pcs_ref='pcs',
        turn_end_card_history_version=4, turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
        turn_end_card_events=[], pending_turn_end_cards=[])
    if capability:
        before['replay_evidence'].update(blocked_auto_history_version=2, blocked_auto_combat_ref='combat',
            blocked_auto_player_ref='player', blocked_auto_events=[], pending_blocked_auto=[])
    after = deepcopy(before)
    after['round'] = 2
    after['hand'] = []
    after['autospire']['legal_actions'] = [a for a in after['autospire']['legal_actions'] if a['tokens'] == ['end_turn']]
    for card in after['autospire']['cards']:
        if card['zone'] == 'hand':
            card['zone'] = 'discard'
    _, _, evidence, _, _ = blocked_fixture()
    rows = evidence['blocked_auto_events']
    for row in rows:
        row.update(card_ref=hand[0]['ref'], card_kind=hand[0]['kind'], upgrade=hand[0]['upgrade'],
                   player_kind='CHARACTER.REGENT', floor=2, act_floor=2, round=1)
    ev = after['replay_evidence']
    if capability:
        ev['blocked_auto_events'] = rows
    flushed = deepcopy(hand[1:])
    ev['hand_flushes'] = [dict(round=1, flushed=flushed, retained=[], departure_cursor=0, play_cursor=0,
        draw_cursor=len(hand), turn_end_card_cursor=0, blocked_auto_cursor=6 if capability else 0, blocked_auto_pending=[])]
    events = [dict(t='header', character='REGENT', ascension=10, seed='blocked', replay_version=7),
        dict(t='room', kind='combat', id='fixture', depth=1, coord='1,1'),
        dict(t='combat_start', enemies=[dict(cid=i, id=c['kind'].split('.', 1)[1],
            hp=before['enemies'][i]['hp'], max_hp=before['enemies'][i]['max_hp'])
            for i, c in enumerate(before['autospire']['enemies'])]),
        *[dict(t='draw', c=i, id=c['kind'].split('.', 1)[1]) for i, c in enumerate(hand)],
        dict(t='hp', dst='player', hp=before['player']['hp']), dict(t='gold', gold=before['player']['gold']),
        dict(t='energy', energy=before['energy']), dict(t='turn', side='player', n=1),
        dict(t='play_blocked', c=0, id=hand[0]['kind'].split('.', 1)[1], up=hand[0]['upgrade'],
             reason='blocked', preventer='RINGING_POWER', auto_type='default'),
        dict(t='flush', flushed_c=list(range(1, len(hand))), retained_c=[]),
        dict(t='end_turn', side='player', n=1, round=1), dict(t='replay_pause')]
    # Source recorder card ids are positive; keep the mapping explicit.
    for event in events:
        if 'c' in event:
            event['c'] += 1
        if 'flushed_c' in event:
            event['flushed_c'] = [cid + 1 for cid in event['flushed_c']]
    if fault == 'missing_source':
        events = [e for e in events if e['t'] != 'play_blocked']
    elif fault == 'missing_end_turn':
        events = [e for e in events if e['t'] != 'end_turn']
    elif fault == 'duplicate_source':
        at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
        events.insert(at + 1, deepcopy(events[at]))
    elif fault == 'wrong_partition':
        next(e for e in events if e['t'] == 'flush')['flushed_c'].append(1)
    elif fault == 'next_input':
        events = [e for e in events if e['t'] != 'play_blocked']
    elif fault == 'ceiling':
        ev['hand_flushes'][0]['blocked_auto_cursor'] = 4
    elif fault == 'pending':
        ev['pending_blocked_auto'] = [dict(operation_id=1, status='awaiting_helper')]
    elif fault == 'owner':
        rows[0]['card_owner_ref'] = 'foreign'
    elif fault == 'capability':
        ev.pop('blocked_auto_history_version')
    elif fault == 'non_model':
        event = next(e for e in events if e['t'] == 'play_blocked')
        event.update(reason='no_target')
        event.pop('preventer')
        event.pop('auto_type')
        # This rejection does not move a card; ordinary flush owns all cards.
        if capability:
            ev['blocked_auto_events'] = []
        ev['hand_flushes'][0].update(blocked_auto_cursor=0,
            flushed=deepcopy(hand))
        next(e for e in events if e['t'] == 'flush')['flushed_c'] = list(range(1, len(hand)+1))
    for i, event in enumerate(events):
        event.update(s=i, act=1, floor=2)
    events[0]['floor'] = 0
    responses = [after]
    if pending_discard:
        at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
        events.insert(at, dict(t='discard', c=1, id=hand[0]['kind'].split('.', 1)[1], up=hand[0]['upgrade']))
        ev['card_departures'] = [dict(event='discard', ref=hand[0]['ref'], kind=hand[0]['kind'], upgrade=hand[0]['upgrade'])]
        ev['hand_flushes'][0]['departure_cursor'] = 1
        next(e for e in events if e['t'] == 'play_blocked')['auto_type'] = 'slydiscard'
        for row in rows:
            row.update(initial_pile='Discard', auto_type='slydiscard')
        rows[2]['result_old_pile'] = 'Discard'
        for i, event in enumerate(events):
            event.update(s=i, act=1, floor=2)
        events[0]['floor'] = 0
    if manual:
        first = deepcopy(before)
        first['replay_evidence']['blocked_auto_events'] = deepcopy(rows)
        first['replay_evidence']['played_cards'] = [dict(ref=hand[1]['ref'], kind=hand[1]['kind'], auto=False,
            play_index=0, play_count=1, cost_paid=0, stars_paid=0, result_pile='discard')]
        first['hand'] = first['hand'][2:]
        for card in first['autospire']['cards']:
            if card['ref'] in {hand[0]['ref'], hand[1]['ref']}:
                card['zone'] = 'discard'
        first['autospire']['legal_actions'] = [a for a in first['autospire']['legal_actions']
            if a['tokens'][0] != 'play_card' or a['tokens'][1] not in {hand[0]['ref'], hand[1]['ref']}]
        after['replay_evidence']['played_cards'] = deepcopy(first['replay_evidence']['played_cards'])
        ev['hand_flushes'][0].update(play_cursor=1, flushed=deepcopy(hand[2:]))
        at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
        events.insert(at, dict(t='play', c=2, id=hand[1]['kind'].split('.', 1)[1], up=hand[1]['upgrade'], cost_paid=0))
        next(e for e in events if e['t'] == 'flush')['flushed_c'] = list(range(3, len(hand)+1))
        if drawn:
            before['hand'] = before['hand'][1:]
            before['autospire']['legal_actions'] = [a for a in before['autospire']['legal_actions']
                if a['tokens'][0] != 'play_card' or a['tokens'][1] != hand[0]['ref']]
            next(c for c in before['autospire']['cards'] if c['ref'] == hand[0]['ref'])['zone'] = 'draw'
            before['replay_evidence']['drawn_cards'] = before['replay_evidence']['drawn_cards'][1:]
            for frame in (first, after):
                frame['replay_evidence']['drawn_cards'] = deepcopy(before['replay_evidence']['drawn_cards']) + [
                    dict(ref=hand[0]['ref'], kind=hand[0]['kind'], turn_start=False)]
            events = [e for e in events if not (e['t'] == 'draw' and e.get('c') == 1)]
            at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
            if fault != 'unconsumed_draw':
                events.insert(at, dict(t='draw', c=1, id=hand[0]['kind'].split('.', 1)[1], turn_start=False))
            if fault == 'foreign_draw':
                first['replay_evidence']['drawn_cards'][-1]['ref'] = 'foreign'
            elif fault == 'fake_draw':
                first['replay_evidence']['drawn_cards'] = first['replay_evidence']['drawn_cards'][:-1]
        if sly:
            for frame in (first, after):
                frame['replay_evidence']['card_departures'] = [dict(event='discard', ref=hand[0]['ref'],
                    kind=hand[0]['kind'], upgrade=hand[0]['upgrade'])]
                for row in frame['replay_evidence']['blocked_auto_events']:
                    row.update(initial_pile='Discard', auto_type='slydiscard')
                frame['replay_evidence']['blocked_auto_events'][2]['result_old_pile'] = 'Discard'
            ev['hand_flushes'][0]['departure_cursor'] = 1
            next(e for e in events if e['t'] == 'play_blocked')['auto_type'] = 'slydiscard'
            events.insert(at + 1, dict(t='discard', c=1, id=hand[0]['kind'].split('.', 1)[1], up=hand[0]['upgrade']))
        for i, event in enumerate(events):
            event.update(s=i, act=1, floor=2)
        events[0]['floor'] = 0
        if fault == 'unread_next_input':
            at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
            events[at:] = [dict(t='play', c=3, id=hand[2]['kind'].split('.', 1)[1],
                               up=hand[2]['upgrade'], cost_paid=0, s=at, act=1, floor=2)]
        elif fault == 'unread_pause':
            at = next(i for i, e in enumerate(events) if e['t'] == 'play_blocked')
            events[at:] = [dict(t='replay_pause', s=at, act=1, floor=2)]
        responses = [first, after]
    if receipt_fault is not None:
        key, value = receipt_fault
        event = next(e for e in events if e['t'] == ('discard' if sly else 'draw')
                     and e.get('c') == 1)
        event[key] = value
    if roomless:
        assert manual and not sly and not drawn
        # Both real regressions omit room and keep source floor=0 after a
        # validated combat_start, although native context has a positive floor.
        events = [event for event in events if event['t'] not in {'room', 'play_blocked'}]
        for frame in (first, after):
            frame['replay_evidence']['blocked_auto_events'] = []
        first['hand'] = [deepcopy(before['hand'][0]), *first['hand']]
        next(card for card in first['autospire']['cards'] if card['ref'] == hand[0]['ref'])['zone'] = 'hand'
        ev['hand_flushes'][0].update(blocked_auto_cursor=0, flushed=deepcopy([hand[0], *hand[2:]]))
        next(event for event in events if event['t'] == 'flush')['flushed_c'].insert(0, 1)
        for i, event in enumerate(events):
            event.update(s=i, act=1, floor=0)
        if fault == 'new_rows':
            first['replay_evidence']['blocked_auto_events'] = deepcopy(rows)
        elif fault == 'later_rows':
            ev['blocked_auto_events'] = deepcopy(rows)
        elif fault in {'before_pending', 'after_pending'}:
            frame = before if fault == 'before_pending' else first
            frame['replay_evidence']['pending_blocked_auto'] = [dict(operation_id=1, status='blocked')]
        elif fault == 'domain_changed':
            first['replay_evidence'].update(blocked_auto_combat_ref='foreign', creature_combat_ref='foreign')
        elif fault == 'pcs_changed':
            first['replay_evidence']['energy_pcs_ref'] = 'foreign'
        elif fault == 'no_anchor':
            events = [event for event in events if event['t'] != 'combat_start']
        elif fault == 'source_location':
            next(event for event in events if event['t'] == 'play')['floor'] = 1
        elif fault == 'anchor_location':
            next(event for event in events if event['t'] == 'combat_start')['floor'] = True
        elif fault == 'cap_changed':
            first['replay_evidence']['blocked_auto_history_version'] = True
        elif fault == 'cap_disappeared':
            first['replay_evidence'].pop('blocked_auto_history_version')
        elif fault == 'native_location':
            first['context']['floor'] = 3
        elif fault in {'flush_pending', 'flush_cursor', 'flush_bool_cursor'}:
            ev['hand_flushes'][0].update({
                'blocked_auto_pending': [dict(operation_id=1, status='awaiting_helper')]
            } if fault == 'flush_pending' else {'blocked_auto_cursor': True if fault == 'flush_bool_cursor' else 6})
        elif fault == 'source_bool_location':
            next(event for event in events if event['t'] == 'play')['floor'] = False
        if roomless_source_location is not None:
            key, value = roomless_source_location
            for event in events:
                event[key] = value
    commands = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return deepcopy(before)

        def submit(self, command, *, revision):
            commands.append(command)
            return deepcopy(responses[len(commands)-1])

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(events, ROOT), commands


def test_source_blocked_consumes_outer_completion_before_real_flush(monkeypatch):
    (result, _), commands = replay(monkeypatch)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]
    assert result['blocked_auto_cursor'] == 6 and len(result['recovered_blocked_auto']) == 1
    assert result['recovered_blocked_auto'][0]['input_source_sequence'] > result['recovered_blocked_auto'][0]['source_sequence']
    assert result['checks'].get('native_played_instance', 0) == 0


@pytest.mark.parametrize('fault', ['missing_source', 'missing_end_turn', 'duplicate_source', 'wrong_partition',
                                 'next_input', 'ceiling', 'pending', 'owner', 'capability'])
def test_unread_or_contradictory_transfer_cannot_commit(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result['error'] != 'validated reload boundary' and not result['success'] and not samples, result
    assert len(commands) <= 1


def test_non_model_rejection_does_not_submit_an_extra_turn(monkeypatch):
    (result, _), commands = replay(monkeypatch, fault='non_model')
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]
    assert result['recovered_blocked_auto'] == []


def test_legacy_bundle_keeps_old_source_behavior(monkeypatch):
    (result, _), commands = replay(monkeypatch, capability=False, fault='non_model')
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]


@pytest.mark.parametrize('sly', [False, True])
def test_manual_input_blocked_suffix_uses_real_input_and_removes_hand_once(monkeypatch, sly):
    (result, _), commands = replay(monkeypatch, manual=True, sly=sly)
    assert result['error'] == 'validated reload boundary', result
    assert [command[0] for command in commands] == ['play_card', 'end_turn']
    recovered = result['recovered_blocked_auto'][0]
    assert recovered['input_action'][0] == 'play_card'
    assert recovered['input_source_sequence'] < recovered['source_sequence']
    assert recovered['initial_pile'] == ('Discard' if sly else 'Hand')
    assert result['checks']['native_card_play'] == 1 and result['blocked_auto_cursor'] == 6


@pytest.mark.parametrize('fault', ['unread_next_input', 'unread_pause'])
def test_completed_but_unread_rows_block_next_actual_input_and_checkpoint(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, manual=True, fault=fault)
    assert result['error'] == 'blocked auto: unconsumed operations', result
    assert not samples and len(commands) == 1 and result['blocked_auto_cursor'] == 0


@pytest.mark.parametrize('fault', [None, 'missing_callback', 'wrong_card', 'false_result', 'marker_pending'])
def test_effect_potion_blocked_prefix_requires_real_source_consumption(monkeypatch, fault):
    # The existing effect fixture imports its own converter module.
    from tests.replay.evidence.test_effect_potion_integration import replay as effect_replay
    from tests.replay.evidence.test_potion_marker import fixture as marker_fixture
    original_convert = execution_segment._convert_segment
    source_card = deepcopy(next(c for c in marker_fixture()[0]['autospire']['cards'] if c['zone'] == 'hand'))

    def convert(events, root):
        at = next(i for i, event in enumerate(events) if event['t'] == 'potion_used')
        prior = events[at]
        if fault != 'missing_callback':
            events.insert(at, dict(t='play_blocked', c=1 if fault != 'wrong_card' else 999,
                id=source_card['kind'].split('.', 1)[1], up=source_card['upgrade'],
                reason='blocked', preventer='NORMALITY', auto_type='default', act=prior['act'], floor=prior['floor']))
        for i, event in enumerate(events):
            event['s'] = i
        return original_convert(events, root)

    monkeypatch.setattr(execution_segment, '_convert_segment', convert)

    class Patching:
        def setattr(self, target, name, client):
            assert target is execution_segment and name == 'EngineClient'

            class Client(client):
                def update(self, frame, after=False):
                    ev = frame['replay_evidence']
                    ev.update(potion_use_history_version=3, turn_end_card_history_version=4,
                        turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
                        turn_end_card_events=[], pending_turn_end_cards=[], blocked_auto_history_version=2,
                        blocked_auto_combat_ref='combat', blocked_auto_player_ref='player',
                        blocked_auto_events=[], pending_blocked_auto=[], energy_pcs_ref='pcs')
                    if not after:
                        source_card.update(next(c for c in frame['autospire']['cards'] if c['zone'] == 'hand'))
                    else:
                        _, _, evidence, _, _ = blocked_fixture()
                        rows = evidence['blocked_auto_events']
                        for row in rows:
                            row.update(card_ref=source_card['ref'], card_kind=source_card['kind'],
                                upgrade=source_card['upgrade'], act=1, floor=1, act_floor=1, round=frame['round'],
                                preventer_kind='CARD.NORMALITY')
                        if fault == 'false_result':
                            rows[-1]['result_success'] = False
                        ev['blocked_auto_events'] = rows
                        marker = ev['potion_uses'][0]
                        marker.update(turn_end_card_combat_ref='combat', turn_end_card_cursor=0,
                                      blocked_auto_combat_ref='combat', blocked_auto_cursor=6,
                                      blocked_auto_pending=[dict(operation_id=1, status='awaiting_helper')]
                                      if fault == 'marker_pending' else [])
                        frame['hand'] = frame['hand'][1:]
                        for card in frame['autospire']['cards']:
                            if card['ref'] == source_card['ref']:
                                card['zone'] = 'discard'
                    return frame

                def request(self, command):
                    return self.update(super().request(command))

                def submit(self, command, *, revision):
                    return self.update(super().submit(command, revision=revision), True)

            monkeypatch.setattr(target, name, Client)

    (result, samples), commands = effect_replay(Patching())
    assert [command[0] for command in commands] == ['use_potion']
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert result['blocked_auto_cursor'] == 6 and result['recovered_effect_potions'][0]['completed']
        assert result['recovered_blocked_auto'][0]['input_action'][0] == 'use_potion'
    else:
        assert result['error'] != 'validated reload boundary' and not samples, result


@pytest.mark.parametrize('fault', [None, 'missing_callback', 'flush_pending', 'false_result'])
def test_passive_turn_retains_thirteenth_stream_until_source_and_flush_consume_it(monkeypatch, fault):
    from tests.replay.evidence.test_potion_marker import fixture as marker_fixture
    from tests.replay.evidence.test_v6_passive_turn_end import replay as passive_replay

    original_convert = execution_segment._convert_segment
    blocked_card = deepcopy([c for c in marker_fixture()[0]['autospire']['cards'] if c['zone'] == 'hand'][1])

    def convert(events, root):
        at = next(i for i, event in enumerate(events) if event['t'] == 'end_turn')
        if fault != 'missing_callback':
            events.insert(at, dict(t='play_blocked', c=2, id=blocked_card['kind'].split('.', 1)[1],
                up=blocked_card['upgrade'], reason='blocked', preventer='RINGING_POWER', auto_type='default',
                act=1, floor=1))
        for i, event in enumerate(events):
            event['s'] = i
        return original_convert(events, root)

    monkeypatch.setattr(execution_segment, '_convert_segment', convert)

    class Patching:
        def setattr(self, target, name, client):
            assert target is execution_segment and name == 'EngineClient'

            class Client(client):
                def update(self, frame, after=False):
                    ev = frame['replay_evidence']
                    ev.update(potion_use_history_version=3, turn_end_card_history_version=4,
                        turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
                        turn_end_card_events=[], pending_turn_end_cards=[], blocked_auto_history_version=2,
                        blocked_auto_combat_ref='combat', blocked_auto_player_ref='player',
                        blocked_auto_events=[], pending_blocked_auto=[])
                    if after:
                        _, _, evidence, _, _ = blocked_fixture()
                        rows = evidence['blocked_auto_events']
                        for row in rows:
                            row.update(card_ref=blocked_card['ref'], card_kind=blocked_card['kind'],
                                upgrade=blocked_card['upgrade'], act=1, floor=1, act_floor=1, round=1)
                        if fault == 'false_result':
                            rows[-1]['result_success'] = False
                        ev['blocked_auto_events'] = rows
                        flush = ev['hand_flushes'][0]
                        flush.update(turn_end_card_cursor=0, blocked_auto_cursor=6,
                            blocked_auto_pending=[dict(operation_id=1, status='awaiting_helper')]
                            if fault == 'flush_pending' else [])
                        flush['flushed'] = [card for card in flush['flushed'] if card['ref'] != blocked_card['ref']]
                    return frame

                def request(self, command):
                    return self.update(super().request(command))

                def submit(self, command, *, revision):
                    return self.update(super().submit(command, revision=revision), True)

            monkeypatch.setattr(target, name, Client)

    (result, samples), commands = passive_replay(Patching(), loss=0)
    assert commands == [('end_turn',)]
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert result['blocked_auto_cursor'] == 6 and result['recovered_passive_turn_ends'][0]['completed']
    else:
        assert result['error'] != 'validated reload boundary' and not samples, result


@pytest.mark.parametrize('fault', [None, 'missing', 'stale', 'helper_changed'])
def test_blocked_adapter_fingerprint_invalidates_old_reuse(tmp_path, monkeypatch, fault):
    from tests.replay.evidence.test_creature_integration import (
        test_creature_helper_fingerprint_invalidates_reuse as verify_reuse,
    )
    verify_reuse(tmp_path, monkeypatch, fault, 'blocked_auto_adapter')


@pytest.mark.parametrize('fault', [None, 'unconsumed_draw', 'foreign_draw', 'fake_draw'])
def test_same_input_draw_uses_native_fifo_and_input_before_metadata(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, manual=True, drawn=True, fault=fault)
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert [command[0] for command in commands] == ['play_card', 'end_turn']
        assert result['recovered_blocked_auto'][0]['input_action'][0] == 'play_card'
    else:
        assert result['error'] != 'validated reload boundary' and not samples, result
        assert len(commands) == 1


def test_recorded_discard_before_early_input_requires_frozen_pending_departure(monkeypatch):
    (result, _), commands = replay(monkeypatch, pending_discard=True)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]
    assert result['checks']['native_card_departure'] == 1 and result['blocked_auto_cursor'] == 6


@pytest.mark.parametrize('sly', [False, True])
@pytest.mark.parametrize('key,value', [('act', 9), ('floor', 9), ('act', True), ('floor', True),
                                      ('act', 1.0), ('floor', 2.0)])
def test_draw_or_discard_receipt_cannot_inherit_or_alias_input_location(monkeypatch, sly, key, value):
    (result, samples), commands = replay(monkeypatch, manual=True, sly=sly, drawn=not sly,
                                        receipt_fault=(key, value))
    assert result['error'] != 'validated reload boundary' and not samples, result
    assert result['blocked_auto_cursor'] == 0 and result['recovered_blocked_auto'] == []
    assert len(commands) == 1


def test_roomless_floor_zero_combat_start_allows_only_empty_blocked_journal(monkeypatch):
    (result, _), commands = replay(monkeypatch, manual=True, roomless=True)
    assert result['error'] == 'validated reload boundary', result
    assert [command[0] for command in commands] == ['play_card', 'end_turn']
    assert result['checks']['native_roomless_empty_blocked_auto_input'] == 2
    assert result['blocked_auto_cursor'] == 0 and result['recovered_blocked_auto'] == []


@pytest.mark.parametrize('fault', ['new_rows', 'later_rows', 'before_pending', 'after_pending', 'domain_changed',
                                 'pcs_changed', 'no_anchor', 'source_location', 'source_bool_location',
                                 'anchor_location', 'cap_changed', 'cap_disappeared', 'native_location',
                                 'flush_pending', 'flush_cursor', 'flush_bool_cursor'])
def test_roomless_input_cannot_hide_transfers_pending_or_unbound_domain(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, manual=True, roomless=True, fault=fault)
    assert result['error'] != 'validated reload boundary' and not samples, result
    assert len(commands) <= (2 if fault in {'later_rows', 'flush_pending', 'flush_cursor', 'flush_bool_cursor'} else 1)
    assert result['blocked_auto_cursor'] == 0 and result['recovered_blocked_auto'] == []


@pytest.mark.parametrize('key,value', [('act', 999), ('act', True), ('act', 1.0),
                                      ('floor', 999), ('floor', 1), ('floor', False), ('floor', 0.0)])
def test_internally_consistent_roomless_location_must_bind_native_act_and_zero_source_floor(monkeypatch, key, value):
    (result, samples), commands = replay(monkeypatch, manual=True, roomless=True,
                                        roomless_source_location=(key, value))
    assert result['error'] == 'blocked-auto roomless source combat location invalid', result
    assert not samples and not commands
    assert result['blocked_auto_cursor'] == 0 and result['recovered_blocked_auto'] == []
