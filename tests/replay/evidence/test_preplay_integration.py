"""A proved manual play is submitted once while its source callbacks stay in order."""

from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_creature_integration import (
    test_creature_helper_fingerprint_invalidates_reuse as verify_helper_cache,
)
from tests.replay.evidence.test_preplay import fixture

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, fault=None, version=6, repeat=True, unknown_energy=False):
    before, after, room, trace, _, _ = fixture()
    card = next(c for c in before['autospire']['cards'] if c['zone'] == 'hand')
    opening = [{'ref': e['ref'], 'kind': e['kind'], 'hp': stats['hp'], 'max_hp': stats['max_hp']}
               for e, stats in zip(before['autospire']['enemies'], before['enemies'])]
    for frame in (before, after):
        frame['replay_evidence'].update(energy_combat_ref='combat', creature_opening_cursor=0,
                                       opening_enemies=opening, spawned_enemies=[])
        frame['hand'][card['index']]['id'] = 'CARD.ANGER'
        frame['replay_evidence']['drawn_cards'][card['index']]['kind'] = 'CARD.ANGER'
    for actual in after['autospire']['cards']:
        if actual['ref'] == card['ref']:
            actual['zone'] = 'discard'
    after['hand'].pop(card['index'])
    after['energy'] = before['energy'] - 1
    after['replay_evidence']['played_cards'][0]['result_pile'] = 'discard'
    after['replay_evidence']['played_cards'][1].update(result_pile='discard', cost_paid=0)
    if unknown_energy:
        trace[-1]['cost_paid'] = 0
        after['replay_evidence']['played_cards'][0]['cost_paid'] = 0
        after['energy'] = before['energy']
    if not repeat:
        trace[-1]['play_count'] = 1
        after['replay_evidence']['played_cards'] = after['replay_evidence']['played_cards'][:1]
        after['replay_evidence']['played_cards'][0]['play_count'] = 1
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    source = [{'t': 'header', 's': 0, 'replay_version': version, 'character': 'IRONCLAD',
               'ascension': 0, 'seed': 'preplay', 'potions': [{'id': 'FIRE_POTION'}]}, room,
              {'t': 'hp', 's': 2, 'dst': 'player', 'hp': before['player']['hp']},
              {'t': 'combat_start', 's': 3, 'enemies': [{'cid': i + 1, 'id': e['kind'].split('.')[1],
                   'hp': e['hp'], 'max_hp': e['max_hp']} for i, e in enumerate(opening)]},
              *[{'t': 'draw', 's': i + 4, 'c': 10 + i, 'id': c['kind'].split('.')[1]}
                for i, c in enumerate(hand)],
              {'t': 'turn', 's': 9, 'side': 'player', 'n': before['round'],
               **({} if unknown_energy else {'energy': before['energy']})}, *trace]
    if repeat:
        source.append({**trace[-1], 's': 12, 'play_index': 1, 'cost_paid': 0})
    source.append({'t': 'replay_pause', 's': source[-1]['s'] + 1})
    for event in source:
        event.update(act=1, floor=1)
    if fault == 'no_capability':
        before['replay_evidence'].pop('card_play_creature_order_version')
    elif fault == 'unknown_target':
        trace[-1]['target_cid'] = 999
    elif fault == 'wrong_upgrade':
        trace[-1]['up'] = 1
    elif fault == 'wrong_room':
        trace[-1]['floor'] = 2
    elif fault == 'sequence_alias':
        trace[-1]['s'] = trace[0]['s']
    elif fault == 'input_before_play':
        source.insert(source.index(trace[-1]), {'t': 'potion_start', 's': 11, 'id': 'FIRE_POTION',
                                              'act': 1, 'floor': 1})
    elif fault == 'old_history':
        before['replay_evidence']['selections'] = [[]]
    elif fault == 'old_creature_event':
        before['replay_evidence']['creature_events'] = deepcopy(after['replay_evidence']['creature_events'])
        before['replay_evidence']['creature_events'][0]['power_kind'] = 'POWER.OTHER_POWER'
    elif fault == 'hand':
        before['autospire']['cards'] = [c for c in before['autospire']['cards'] if c['ref'] != card['ref']]
    elif fault == 'unresolved_paid':
        pass  # The explicit conflicting anchor is added below.
    elif fault == 'wrong_native_payment':
        after['replay_evidence']['played_cards'][0]['cost_paid'] += 1
    elif fault == 'wrong_native_cursor':
        after['replay_evidence']['played_cards'][0]['creature_cursor'] = 0
    elif fault == 'wrong_native_actor':
        after['replay_evidence']['creature_events'][0]['actor_ref'] = 'enemy'
    elif fault == 'wrong_native_round':
        after['replay_evidence']['creature_events'][0]['round'] += 1
    elif fault == 'unknown_energy_change':
        after['energy'] -= 1
    elif fault == 'pending_energy_set':
        before['replay_evidence'].update(energy_history_version=1, pending_energy_sets=['pending'])
    if unknown_energy or fault == 'unresolved_paid':
        turn_index = next(i for i, e in enumerate(source) if e['t'] == 'turn')
        source.insert(turn_index, {'t': 'energy', 's': 8, 'act': 1, 'floor': 1,
                                  'energy': before['energy'] - 1, 'd': 0})
    commands = []
    saved = {}
    original_plan = execution_artifacts.preplay_adapter.plan_legacy_preplay

    def capture(logs, index, **kwargs):
        plan = original_plan(logs, index, **kwargs)
        if plan is not None:
            saved.update(logs=logs, plan=plan)
        return plan

    monkeypatch.setattr(execution_artifacts.preplay_adapter, 'plan_legacy_preplay', capture)

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def request(self, command):
            return deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            if fault in {'mutated_play', 'post_input', 'post_boundary', 'missing_completion'}:
                index = saved['plan'].completion_index
                target = saved['logs'][index]
                if fault == 'mutated_play':
                    target['cost_paid'] += 1
                elif fault == 'post_input':
                    saved['logs'][index] = {**target, 't': 'end_turn', 'side': 'player', 'n': before['round']}
                elif fault == 'post_boundary':
                    saved['logs'][index] = {**target, 't': 'replay_resume'}
                else:
                    del saved['logs'][index:]
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize('repeat', [False, True])
def test_source_manual_hook_consumes_once_and_repeat_never_submits_again(monkeypatch, repeat):
    (result, _), commands = replay(monkeypatch, repeat=repeat)
    assert result['error'] == 'validated reload boundary', result
    assert len(commands) == 1 and commands[0][0] == 'play_card'
    assert result['checks']['native_card_play'] == (2 if repeat else 1)
    assert result['checks']['native_creature_power'] == 1
    proof = result['recovered_preplays'][0]
    assert proof['completed'] and proof['source_sequence'] == 11 and proof['early_submission_sequence'] == 10
    assert result['actions'][0]['sequence'] == 11 and result['actions'][0]['early_submission_sequence'] == 10
    assert proof['creature_start_cursor'] == 0 and proof['creature_end_cursor'] == 1


def test_zero_payment_can_translate_but_unknown_energy_still_blocks_reload(monkeypatch):
    (result, _), commands = replay(monkeypatch, unknown_energy=True)
    assert result['error'] == 'unresolved reload energy', result
    assert len(commands) == 1 and result['recovered_preplays'][0]['completed']


@pytest.mark.parametrize('fault', ['unknown_target', 'wrong_upgrade', 'wrong_room', 'sequence_alias',
    'input_before_play', 'old_history', 'old_creature_event', 'hand', 'unresolved_paid', 'pending_energy_set',
    'wrong_native_payment', 'wrong_native_cursor', 'wrong_native_actor', 'wrong_native_round',
    'mutated_play', 'post_input', 'post_boundary', 'missing_completion'])
def test_unproved_source_or_native_prefix_never_completes_preplay(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result['error'] not in {'validated reload boundary', 'missing terminal'}, result
    assert result['recovered_preplays'] == [] and samples == [] and len(commands) <= 1
    if fault in {'unknown_target', 'wrong_upgrade', 'wrong_room', 'sequence_alias', 'input_before_play',
                  'old_history', 'old_creature_event', 'hand', 'unresolved_paid', 'pending_energy_set'}:
        assert commands == []


def test_unknown_energy_must_still_prove_actual_translation(monkeypatch):
    (result, _), _ = replay(monkeypatch, unknown_energy=True, fault='unknown_energy_change')
    assert result['recovered_preplays'] == [] and result['error'] == 'unverified action changed energy'


@pytest.mark.parametrize('version,fault', [(7, None), (6, 'no_capability')])
def test_v7_and_old_native_cannot_trigger_early_input(monkeypatch, version, fault):
    (result, _), commands = replay(monkeypatch, version=version, fault=fault)
    assert commands == [] and result['recovered_preplays'] == []


@pytest.mark.parametrize('fault', [None, 'missing', 'stale', 'helper_changed'])
def test_preplay_helper_fingerprint_invalidates_cache(tmp_path, monkeypatch, fault):
    verify_helper_cache(tmp_path, monkeypatch, fault, 'preplay_adapter')
