"""A checked ordinary death must retain its final combat without combat_end."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, fault=None, combat_end=False, terminal_generation=False, version=6,
           victory_generation=False, recording_exit=False, exit_cleanup=False):
    before = json.loads((ROOT / 'tests/fixtures/replay/generated-card-states.json').read_text())['frames']['before']
    before['context'].update(act=1, floor=2)
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    before['replay_evidence'] = dict(
        card_payment_version=1, hand_flush_version=1, card_departure_version=1,
        played_cards=[], generated_cards=[], selections=[], card_departures=[], hand_flushes=[],
        spawned_enemies=[], drawn_cards=[dict(ref=c['ref'], kind=c['kind'], turn_start=True) for c in hand])
    after = deepcopy(before)
    after.update(decision='game_over', victory=False)
    after.pop('round')
    after['player']['hp'] = 0
    events = [dict(t='header', character='REGENT', ascension=10, seed='death-commit', replay_version=version),
              dict(t='room', kind='combat', id='fixture', depth=1, coord='1,1'),
              dict(t='combat_start', enemies=[dict(cid=i, id=c['kind'].split('.', 1)[1],
                        hp=before['enemies'][i]['hp'], max_hp=before['enemies'][i]['max_hp'])
                        for i, c in enumerate(before['autospire']['enemies'])]),
              *[dict(t='draw', c=i, id=c['kind'].split('.', 1)[1]) for i, c in enumerate(hand)],
              dict(t='gold', gold=before['player']['gold']),
              dict(t='energy', energy=before['energy']), dict(t='turn', side='player', n=1),
              dict(t='end_turn', side='player', n=1)]
    if combat_end:
        events.append(dict(t='combat_end', result='loss'))
    end = dict(t='end', terminal_reason='death', is_game_over=True, capture_status='complete',
               hp=0, max_hp=after['player']['max_hp'],
               final_deck=[dict(id=c['kind'].split('.', 1)[1], up=c['upgrade'])
                           for c in after['autospire']['cards'] if c['zone'] == 'deck'],
               final_relics=[r['kind'].split('.', 1)[1] for r in after['autospire']['relics']])
    events.append(end)
    if recording_exit:
        after.update(decision='reward_screen')
        after.pop('victory', None)
        after['player']['hp'] = before['player']['hp']
        end.update(terminal_reason='left_run', is_game_over=False, hp=after['player']['hp'])
        events.insert(-1, dict(t='combat_end', result='victory'))
        if exit_cleanup:
            events.insert(-1, dict(t='hp', dst='player', hp=0, d=-after['player']['hp']))
            if version == 7:
                events.insert(-1, dict(t='death', tgt='player', killed_by='RUN_MANAGER', removal_prevented=False))
    if fault == 'source_departure':
        for frame in (before, after):
            frame['replay_evidence'].update(
                turn_end_card_history_version=4, turn_end_card_events=[], pending_turn_end_cards=[],
                turn_end_card_player_ref='player', turn_end_card_combat_ref='combat',
                energy_player_ref='player', energy_pcs_ref='pcs', creature_combat_ref='combat')
        after['replay_evidence']['hand_flushes'] = [dict(
            round=1, departure_cursor=0, play_cursor=0, draw_cursor=len(hand), turn_end_card_cursor=0,
            flushed=[{k: c[k] for k in ('ref', 'kind', 'upgrade')} for c in hand], retained=[])]
        for card in after['autospire']['cards']:
            if card['zone'] == 'hand':
                card.update(zone='discard', index=None)
        events.insert(-1, dict(t='flush', flushed_c=list(range(len(hand))), retained_c=[]))
        events.insert(-1, dict(t='exhaust', c=0, id=hand[0]['kind'].split('.', 1)[1]))
    if terminal_generation:
        after['replay_evidence']['generated_cards'].append(dict(ref='terminal-beckon', kind='CARD.BECKON'))
        events.insert(-1, dict(t='generate', c=999, id='BECKON'))
    if victory_generation:
        after.update(decision='reward_screen')
        after['player']['hp'] = before['player']['hp']
        after['replay_evidence']['generated_cards'].append(dict(ref='lethal-anger', kind='CARD.ANGER'))
        events.insert(-1, dict(t='generate', c=999, id='ANGER' if fault != 'generation_kind' else 'STRIKE'))
        events.insert(-1, dict(t='combat_end', result='victory'))
    if fault in {'generated_cards', 'drawn_cards', 'played_cards', 'selections', 'spawned_enemies',
                 'card_departures', 'hand_flushes'}:
        after['replay_evidence'][fault].append({'unconsumed': True})
    elif fault == 'pending_energy_sets':
        after['replay_evidence'].update(energy_history_version=1, pending_energy_sets=[{'pending': True}])
    elif fault == 'capture':
        end['capture_status'] = 'truncated'
    elif fault == 'game_over':
        end['is_game_over'] = False
    elif fault == 'victory':
        after['victory'] = True
    elif fault == 'hp':
        end['hp'] = 1
    elif fault == 'deck':
        end['final_deck'] = []
    elif fault == 'eof':
        events.pop()
    elif fault == 'after_end':
        events.append(dict(t='diagnostic'))
    for i, event in enumerate(events):
        event.update(s=i, act=1, floor=2)
    events[0]['floor'] = 0
    if terminal_generation and fault == 'generation_kind':
        events[-2]['id'] = 'STRIKE'
    elif terminal_generation and fault == 'generation_floor':
        events[-2]['floor'] = 999

    class Client:
        def __init__(self, engine): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def request(self, command): return deepcopy(before)
        def submit(self, prefix, *, revision):
            assert prefix == ('end_turn',)
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(events, ROOT)


def test_ordinary_death_commits_final_combat_without_inferred_hand_input(monkeypatch):
    result, samples = replay(monkeypatch)
    assert result['success'] and result['victory'] is False, result
    assert result['completed_combats'] == 1 and len(samples) == 1
    assert result['checks'].get('inferred_terminal_hand_damage', 0) == 0
    assert result['checks']['terminal_death_combat_committed'] == 1
    assert result['discarded_pending'] == 0
    assert result['terminal_combat_commit']['samples'] == 1


def test_explicit_combat_end_is_not_counted_twice(monkeypatch):
    result, samples = replay(monkeypatch, combat_end=True)
    assert result['success'] and result['completed_combats'] == 1 and len(samples) == 1, result
    assert 'terminal_combat_commit' not in result


def test_death_action_generation_consumes_native_receipt(monkeypatch):
    result, samples = replay(monkeypatch, terminal_generation=True)
    assert result['success'] and result['completed_combats'] == 1, result
    assert len(samples) == 1 and result['checks']['native_generated_instance'] == 1


def test_winning_action_generation_consumes_receipt_before_combat_commit(monkeypatch):
    result, samples = replay(monkeypatch, victory_generation=True)
    assert result['completed_combats'] == 1 and len(samples) == 1, result
    assert result['checks']['native_generated_instance'] == 1


def test_winning_action_generation_requires_matching_receipt(monkeypatch):
    result, samples = replay(monkeypatch, victory_generation=True, fault='generation_kind')
    assert result['completed_combats'] == 0 and not samples, result
    assert result['error'] == 'native generation order mismatch'


@pytest.mark.parametrize('fault', ['generation_kind', 'generation_floor'])
def test_terminal_generation_requires_matching_receipt_and_source_room(monkeypatch, fault):
    result, samples = replay(monkeypatch, terminal_generation=True, fault=fault)
    assert not result['success'] and not samples, result


@pytest.mark.parametrize('fault', ['generated_cards', 'drawn_cards', 'played_cards', 'selections',
                                  'spawned_enemies', 'capture', 'game_over', 'victory', 'hp', 'deck',
                                  'eof', 'after_end'])
def test_terminal_capture_or_effect_failure_does_not_export_pending_combat(monkeypatch, fault):
    result, samples = replay(monkeypatch, fault=fault)
    assert not result['success']
    assert not samples and result['completed_combats'] == 0, result
    assert result['discarded_pending'] == 1


@pytest.mark.parametrize('version', [6, 7])
@pytest.mark.parametrize('fault', ['card_departures', 'hand_flushes', 'pending_energy_sets', 'source_departure'])
def test_terminal_commit_requires_all_available_streams_idle(monkeypatch, version, fault):
    result, samples = replay(monkeypatch, version=version, fault=fault)
    assert not result['success'] and not samples, result


def test_checked_recording_exit_is_not_a_game_victory(monkeypatch):
    result, samples = replay(monkeypatch, recording_exit=True)
    assert not result['success'] and result['victory'] is None, result
    assert result['recording_end']['decision'] == 'reward_screen'
    assert result['recording_end']['sequence'] == result['last_sequence']
    assert result['completed_combats'] == 1 and samples


@pytest.mark.parametrize('fault', ['capture', 'hp', 'deck', 'after_end', 'generated_cards'])
def test_recording_exit_requires_complete_source_and_validated_final_state(monkeypatch, fault):
    result, _ = replay(monkeypatch, recording_exit=True, fault=fault)
    assert not result.get('recording_end'), result


@pytest.mark.parametrize('version', [6, 7])
def test_exit_cleanup_does_not_turn_a_checked_recording_into_a_death(monkeypatch, version):
    result, _ = replay(monkeypatch, recording_exit=True, exit_cleanup=True, version=version)
    assert result.get('recording_end'), result
    assert not result['success'] and result['victory'] is None
    assert result['checks']['recording_exit_process_teardown'] == 1
