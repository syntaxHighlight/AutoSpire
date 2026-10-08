"""Omitted effect inputs keep real prefix and suffix consumption boundaries."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from autospire.replay.execution.segment_start import CombatReplay, NewRun
from tests.replay.evidence.test_creature_integration import (
    test_creature_helper_fingerprint_invalidates_reuse as verify_helper_cache,
)
from tests.replay.evidence.test_effect_potion import fixture as effect_fixture
from tests.replay.evidence.test_potion_marker import fixture as marker_fixture

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, kind='FIRE_POTION', fault=None, suffix=None, version=6, marker_version=1):
    before, after = marker_fixture()
    if marker_version == 2:
        for frame in (before, after):
            frame['replay_evidence'].update(
                potion_use_history_version=2, turn_end_card_history_version=4,
                turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
                pending_turn_end_cards=[], turn_end_card_events=[])
        after['replay_evidence']['potion_uses'][0].update(
            turn_end_card_combat_ref='combat', turn_end_card_cursor=0)
    _, template, room, trace, _ = effect_fixture(kind)
    before['autospire']['potions'][0]['kind'] = 'POTION.' + kind
    before['autospire']['legal_actions'] = deepcopy(template['autospire']['legal_actions'])
    after['replay_evidence']['creature_events'] = deepcopy(template['replay_evidence']['creature_events'])
    marker = after['replay_evidence']['potion_uses'][0]
    marker['potion_kind'] = 'POTION.' + kind
    if kind in {'EXPLOSIVE_AMPOULE', 'POTION_OF_BINDING'}:
        marker.update(target_ref=None, target_kind=None)
    opening = []
    for local, stats in zip(before['autospire']['enemies'], before['enemies']):
        stats.update(hp=20, max_hp=20)
        opening.append({'ref': local['ref'], 'kind': local['kind'], 'hp': 20, 'max_hp': 20})
    for frame in (before, after):
        frame['replay_evidence'].update(energy_combat_ref='combat', creature_opening_cursor=0,
            opening_enemies=deepcopy(opening), spawned_enemies=[], pending_energy_sets=[],
            player_hp_history_version=1)
        frame['player'].update(hp=45, max_hp=75)
    after['enemies'] = deepcopy(before['enemies'])
    if trace[0]['t'] == 'hit':
        after['enemies'][0]['hp'] = 17
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    source = [{'t': 'header', 's': 0, 'replay_version': version, 'character': 'IRONCLAD', 'ascension': 0,
               'seed': 'effect', 'potions': [{'id': kind}]}, room,
              {'t': 'hp', 's': 2, 'dst': 'player', 'hp': 45},
              {'t': 'combat_start', 's': 3, 'enemies': [{'cid': i + 1,
               'id': entry['kind'].split('.')[1], 'hp': 20, 'max_hp': 20} for i, entry in enumerate(opening)]},
              *[{'t': 'draw', 's': i + 4, 'c': i + 1, 'id': c['kind'].split('.')[1]}
                for i, c in enumerate(hand)],
              {'t': 'turn', 's': 9, 'side': 'player', 'n': before['round']}, *trace]
    responses = [after]
    if suffix == 'draw':
        card = next(c for c in after['autospire']['cards'] if c['zone'] == 'draw')
        card.update(zone='hand', index=len(hand))
        after['hand'].append({**after['hand'][0], 'index': len(hand), 'id': card['kind']})
        after['replay_evidence']['drawn_cards'].append({'ref': card['ref'], 'kind': card['kind'], 'turn_start': False})
        source.insert(-1, {'t': 'draw', 's': 11, 'c': 99, 'id': card['kind'].split('.')[1], 'turn_start': False})
        trace[-1]['s'] = 12
        marker['draw_cursor'] += 1
    elif suffix == 'consecutive':
        second = {**before['autospire']['potions'][0], 'kind': 'POTION.WEAK_POTION', 'ref': 'weak', 'index': 1}
        before['autospire']['potions'].append(second)
        source[0]['potions'].append({'id': 'WEAK_POTION'})
        after['autospire']['potions'] = [{**second, 'index': 0}]
        target = before['autospire']['enemies'][0]
        after['autospire']['legal_actions'] = [{'tokens': ['use_potion', 'weak', target['ref']],
            'command': {'cmd': 'action', 'action': 'use_potion', 'args': {'potion_index': 0, 'target_index': 0}}}]
        final = deepcopy(after)
        final['autospire']['potions'] = []
        final['replay_evidence']['creature_events'].append({**template['replay_evidence']['creature_events'][0],
            'event': 'power', 'cursor': 1, 'power_ref': 'weak-power', 'power_kind': 'POWER.WEAK_POWER', 'n': 3,
            'delta': '3', 'amount_after': '3'})
        final['replay_evidence']['potion_uses'].append({**marker, 'cursor': 1, 'potion_ref': 'weak',
            'potion_kind': 'POTION.WEAK_POTION', 'creature_cursor': 2})
        source.extend([{'t': 'power', 's': 12, 'src': 'player', 'tgt': target['kind'].split('.')[1],
                        'tgt_cid': 1, 'id': 'WEAK_POWER', 'n': 3},
                       {'t': 'potion_used', 's': 13, 'id': 'WEAK_POTION'}])
        responses.append(final)
    elif suffix == 'power':
        native = {**after['replay_evidence']['creature_events'][0], 'event': 'power', 'cursor': 1,
            'power_ref': 'reactive', 'power_kind': 'POWER.STRENGTH_POWER', 'n': 1,
            'delta': '1', 'amount_after': '1'}
        after['replay_evidence']['creature_events'].append(native)
        source.append({'t': 'power', 's': 12, 'src': 'player', 'tgt': trace[0].get('dst', trace[0].get('tgt')),
                       'tgt_cid': 1, 'id': 'STRENGTH_POWER', 'n': 1})
    elif suffix == 'heal':
        after.update(decision='reward_screen')
        after['player']['hp'] = 51
        after['enemies'] = []
        after['autospire']['enemies'] = []
        after['replay_evidence']['player_hp_changes'] = [{'cursor': 0, 'before': 45, 'after': 51,
            'delta': 6, 'player_ref': 'player', 'player_kind': 'CHARACTER.IRONCLAD', 'round': before['round'],
            'act': 1, 'floor': 1, 'room_type': before['context']['room_type'], 'room_kind': 'ENCOUNTER.fixture'}]
        source.extend([{'t': 'combat_end', 's': 12, 'result': 'win'},
                       {'t': 'hp', 's': 13, 'src': 'heal', 'd': 6, 'hp': 51},
                       {'t': 'hp', 's': 14, 'd': 6, 'hp': 51}])
    source.append({'t': 'replay_pause', 's': source[-1]['s'] + 1})
    for event in source:
        event.update(act=1, floor=1)
    if fault == 'wrong_damage':
        after['replay_evidence']['creature_events'][0]['unblocked_damage'] += 1
    elif fault == 'wrong_actor':
        after['replay_evidence']['creature_events'][0].update(actor_ref='foreign', actor_is_player=False,
                                                                  actor_kind='MONSTER.OTHER')
    elif fault == 'late_marker':
        marker['creature_cursor'] = len(after['replay_evidence']['creature_events'])
    elif fault == 'early_marker':
        marker['creature_cursor'] = 0
    elif fault in {'energy', 'damage', 'gold'}:
        history = {'energy': 'energy_changes', 'damage': 'player_damage_received', 'gold': 'gold_changes'}[fault]
        after['replay_evidence'][history].append({'unproved': True})
    elif fault == 'pending_energy':
        after['replay_evidence']['pending_energy_sets'] = ['pending']
    elif fault == 'old_history':
        before['replay_evidence']['played_cards'].append({'ref': 'unconsumed'})
    elif fault == 'max_hp':
        after['player']['max_hp'] += 1
    elif fault == 'implicit_spawn_overrun':
        after['replay_evidence']['creature_events'].append({
            **after['replay_evidence']['creature_events'][0], 'event': 'spawn', 'cursor': 1,
            'stage': 'after_creature_added_postfix', 'target_ref': 'new-enemy', 'target_slot': 1,
            'hp': 10, 'max_hp': 10})
    elif fault == 'prefix_block':
        source.insert(source.index(trace[-1]), {'t': 'block', 's': 11, 'n': 999, 'act': 1, 'floor': 1})
        trace[-1]['s'] = 12
    elif fault == 'inventory':
        after['autospire']['potions'] = deepcopy(before['autospire']['potions'])
    elif fault == 'missing_marker':
        after['replay_evidence']['potion_uses'] = []
    elif fault == 'source_player_hp':
        source.insert(source.index(trace[-1]), {'t': 'hp', 's': 11, 'hp': 999, 'dst': 'player', 'act': 1, 'floor': 1})
        trace[-1]['s'] = 12
    elif fault == 'duplicate_used':
        source.insert(-1, {**trace[-1], 's': trace[-1]['s'] + 1})
    elif fault == 'missing_suffix':
        source = [e for e in source if e.get('s') != 12]
    elif fault == 'half_heal':
        source = [e for e in source if e.get('s') != 14]
    elif fault == 'forged_heal':
        source[-3].update(d=999, hp=1044)
        source[-2].update(d=999)
    elif fault == 'suffix_input':
        source.insert(source.index(trace[-1]) + 1, {'t': 'end_turn', 's': 12, 'n': 1,
                                                  'side': 'player', 'act': 1, 'floor': 1})
    elif fault == 'wrong_room':
        trace[-1]['floor'] = 2
    elif fault == 'seq_alias':
        trace[-1]['s'] = trace[0]['s']
    elif fault == 'old_capability':
        for frame in (before, after):
            frame['replay_evidence'].pop('potion_use_history_version')
    elif fault == 'bool_capability':
        for frame in (before, after):
            frame['replay_evidence']['potion_use_history_version'] = True
    elif fault == 'missing_turn_end_cursor':
        marker.pop('turn_end_card_cursor')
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
            return deepcopy(responses[len(commands) - 1])

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize('kind', ['FIRE_POTION', 'EXPLOSIVE_AMPOULE', 'WEAK_POTION',
                                  'VULNERABLE_POTION', 'POISON_POTION', 'POTION_OF_BINDING'])
def test_native_once_with_every_source_callback_consumed(monkeypatch, kind):
    (result, _), commands = replay(monkeypatch, kind=kind)
    assert result['error'] == 'validated reload boundary', result
    assert len(commands) == 1 and commands[0][0] == 'use_potion'
    assert result['recovered_effect_potions'][0]['completed'] is True
    assert result['creature_evidence'][0]['cursor'] == 1


@pytest.mark.parametrize('kind', ['FIRE_POTION', 'POISON_POTION', 'WEAK_POTION'])
def test_v2_marker_reaches_legacy_effect_consumer(monkeypatch, kind):
    (result, _), commands = replay(monkeypatch, kind=kind, marker_version=2)
    assert result['error'] == 'validated reload boundary', result
    assert len(commands) == 1 and commands[0][0] == 'use_potion'
    assert result['recovered_effect_potions'][0]['completed']


@pytest.mark.parametrize('fault', ['bool_capability', 'missing_turn_end_cursor'])
def test_v2_entry_does_not_bypass_marker_validation(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, marker_version=2, fault=fault)
    assert result['error'] != 'validated reload boundary' and not samples, result
    assert not result['recovered_effect_potions']
    assert len(commands) == (0 if fault == 'bool_capability' else 1)


@pytest.mark.parametrize('suffix', ['power', 'heal', 'draw'])
def test_native_suffix_remains_until_actual_source_consumption(monkeypatch, suffix):
    (result, _), commands = replay(monkeypatch, suffix=suffix)
    assert result['error'] == 'validated reload boundary', result
    assert len(commands) == 1 and result['recovered_effect_potions'][0]['completed']
    if suffix == 'heal':
        assert result['checks']['native_turn_end_player_hp_write'] == 1
        assert result['checks']['native_turn_end_heal_callback'] == 1


@pytest.mark.parametrize('fault', ['wrong_damage', 'wrong_actor', 'early_marker', 'energy', 'damage', 'gold',
    'pending_energy', 'old_history', 'inventory', 'missing_marker', 'source_player_hp', 'duplicate_used',
    'wrong_room', 'seq_alias', 'max_hp', 'implicit_spawn_overrun', 'prefix_block'])
def test_contradictions_never_reach_acceptance(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result['error'] != 'validated reload boundary', result
    assert samples == [] and len(commands) <= 1


@pytest.mark.parametrize('suffix,fault', [('power', 'late_marker'), ('power', 'missing_suffix'),
    ('power', 'suffix_input'), ('heal', 'half_heal'), ('heal', 'forged_heal')])
def test_suffix_and_marker_cannot_be_skipped(monkeypatch, suffix, fault):
    (result, samples), commands = replay(monkeypatch, suffix=suffix, fault=fault)
    assert result['error'] != 'validated reload boundary', result
    assert samples == [] and len(commands) <= 1


@pytest.mark.parametrize('version,fault', [(7, None), (6, 'old_capability')])
def test_unavailable_capability_preserves_old_path(monkeypatch, version, fault):
    (_, _), commands = replay(monkeypatch, version=version, fault=fault)
    assert commands == []


@pytest.mark.parametrize('fault', [None, 'missing', 'stale', 'helper_changed'])
def test_effect_adapter_fingerprint_invalidates_cache(tmp_path, monkeypatch, fault):
    verify_helper_cache(tmp_path, monkeypatch, fault, 'effect_potion_adapter')


def test_completed_first_window_releases_before_next_different_potion(monkeypatch):
    (result, _), commands = replay(monkeypatch, suffix='consecutive')
    assert result['error'] == 'validated reload boundary', result
    assert [command[1] for command in commands] == ['potion', 'weak']
    assert len(result['recovered_effect_potions']) == 2
    assert [row['sequence'] for row in result['actions']] == [11, 13]
    assert [row['early_submission_sequence'] for row in result['actions']] == [10, 12]


def draw_replay(monkeypatch, *, kind='SWIFT_POTION', fault=None, leading_shuffle=False, checkpoint=False):
    from tests.replay.evidence.test_effect_potion import draw_fixture
    before, after, room, trace, _ = draw_fixture(kind, shuffle=kind == 'SNECKO_OIL')
    if leading_shuffle:
        trace.insert(0, dict(t='shuffle', act=1, floor=1))
    if checkpoint:
        for frame in (before, after):
            ev = frame['replay_evidence']
            ev['energy_history_version'] = 1
            reset = deepcopy(ev['energy_changes'][0])
            reset.update(cursor=0, operation='reset_energy', requested=None, before=0, after=0, delta=0)
            ev['energy_changes'].insert(0, reset)
            for i, row in enumerate(ev['energy_changes']):
                row['cursor'] = i
        after['replay_evidence']['potion_uses'][0]['energy_cursor'] += 1
    opening = [dict(ref=local['ref'], kind=local['kind'], hp=20, max_hp=20)
               for local in before['autospire']['enemies']]
    for frame in (before, after):
        frame['replay_evidence'].update(creature_opening_cursor=0, opening_enemies=deepcopy(opening),
            spawned_enemies=[], player_hp_history_version=1)
        frame['player'].update(hp=45, max_hp=75)
        for enemy in frame['enemies']:
            enemy.update(hp=20, max_hp=20)
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    source = [dict(t='header', replay_version=6, character='IRONCLAD', ascension=0, seed='draw-effect',
                   potions=[dict(id=kind)]), room, dict(t='hp', dst='player', hp=45),
        dict(t='combat_start', enemies=[dict(cid=i + 1, id=row['kind'].split('.', 1)[1], hp=20, max_hp=20)
                                      for i, row in enumerate(opening)]),
        *[dict(t='draw', c=i + 1, id=c['kind'].split('.', 1)[1]) for i, c in enumerate(hand)],
        dict(t='turn', side='player', n=before['round']), *trace, dict(t='replay_pause')]
    for i, row in enumerate(source):
        row.update(s=i, act=1, floor=1)
    marker = after['replay_evidence']['potion_uses'][0]
    if fault == 'missing_draw':
        after['replay_evidence']['drawn_cards'].pop()
        marker['draw_cursor'] -= 1
    elif fault == 'source_order':
        trace[0]['id'] = 'OTHER'
    elif fault == 'early_used':
        source.remove(trace[-1])
        source.insert(source.index(trace[0]) + 1, trace[-1])
        for i, row in enumerate(source):
            row['s'] = i
    elif fault == 'late_marker':
        after['replay_evidence']['drawn_cards'].append(deepcopy(after['replay_evidence']['drawn_cards'][-1]))
        marker['draw_cursor'] += 1
    elif fault == 'extra_draw_suffix':
        after['replay_evidence']['drawn_cards'].append(deepcopy(after['replay_evidence']['drawn_cards'][-1]))
    elif fault == 'float_source':
        trace[0]['c'] = 100.0
    elif fault == 'wrong_room':
        trace[-1]['floor'] = 2
    elif fault == 'foreign_round':
        marker['history_round'] = before['round'] + 1
    elif fault == 'duplicate_instance':
        before['autospire']['potions'].append({**before['autospire']['potions'][0], 'ref': 'other', 'index': 1})
        source[0]['potions'].append(dict(id=kind))
    elif fault == 'explicit_start':
        source.insert(source.index(trace[0]), dict(t='potion_start', id=kind, act=1, floor=1, s=9))
        for i, row in enumerate(source):
            row['s'] = i
    elif fault == 'selection':
        source.insert(source.index(trace[0]) + 1, dict(t='decision', s=10, decision_type='card_select'))
    elif fault == 'extra_energy':
        after['replay_evidence']['energy_changes'].extend([dict(hidden=1), dict(hidden=-1)])
    elif fault == 'extra_gold':
        after['replay_evidence']['gold_changes'].extend([dict(hidden=1), dict(hidden=-1)])
    elif fault == 'extra_hp':
        after['replay_evidence']['player_hp_changes'].extend([dict(hidden=1), dict(hidden=-1)])
    elif fault == 'extra_play':
        after['replay_evidence']['played_cards'].append(dict(unconsumed=True))
        marker['play_cursor'] += 1
    elif fault == 'extra_generated':
        after['replay_evidence']['generated_cards'].append(dict(unconsumed=True))
        marker['generated_cursor'] += 1
    elif fault == 'pending_blocked':
        marker['blocked_auto_pending'] = [dict(operation_id=1, status='awaiting_helper')]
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
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    session = None
    if checkpoint:
        from types import SimpleNamespace

        from autospire.replay.recovery.checkpoint_execution import CheckpointExecution
        from tests.replay.recovery.test_checkpoint_execution import real_plan
        plan = real_plan()
        session = CheckpointExecution(plan, build_sha256='test', target=plan.restart, recover=True)
        session.plan = SimpleNamespace(row=lambda i: deepcopy(source[i]),
                                   source_rows_json=tuple(json.dumps(row) for row in source))
        session.lineage_at_entry = lambda index: None
        session.prove_startup = lambda state: None
        session.prove_opening = lambda *args, **kwargs: None
    return execution_segment._convert_segment(source, ROOT, start=CombatReplay(session) if session is not None else NewRun()), commands


@pytest.mark.parametrize('kind', ['SWIFT_POTION', 'CLARITY', 'SNECKO_OIL', 'CURE_ALL'])
def test_draw_effect_command_is_submitted_once_and_normal_fifo_reaches_full_v3_marker(monkeypatch, kind):
    (result, _), commands = draw_replay(monkeypatch, kind=kind)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('use_potion', 'potion')]
    proof = result['recovered_effect_potions'][0]
    assert proof['completed'] and 'blocked_auto_cursor' in proof['marker_cursors']
    assert result['checks']['native_drawn_instance'] == 6
    assert result['actions'][0]['sequence'] == proof['completion_sequence']
    assert result['actions'][0]['early_submission_sequence'] == proof['source_sequence']


@pytest.mark.parametrize('fault', ['missing_draw', 'source_order', 'early_used', 'late_marker', 'extra_draw_suffix',
    'float_source', 'wrong_room', 'foreign_round', 'duplicate_instance', 'selection', 'extra_energy',
    'extra_gold', 'extra_hp', 'extra_play', 'extra_generated', 'pending_blocked'])
def test_draw_effect_window_cannot_skip_source_or_other_native_streams(monkeypatch, fault):
    (result, samples), commands = draw_replay(monkeypatch, fault=fault)
    assert result['error'] != 'validated reload boundary' and not samples, result
    assert not result['recovered_effect_potions'] and len(commands) <= 1


@pytest.mark.parametrize('kind', ['SWIFT_POTION', 'CLARITY', 'SNECKO_OIL', 'CURE_ALL'])
@pytest.mark.parametrize('leading_shuffle', [False, True])
def test_checkpoint_draw_potion_uses_same_input_proof_and_normal_fifos(monkeypatch, kind, leading_shuffle):
    (result, _), commands = draw_replay(monkeypatch, kind=kind, checkpoint=True, leading_shuffle=leading_shuffle)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('use_potion', 'potion')]
    proof = result['recovered_effect_potions'][0]
    assert proof['completed'] and proof['trace'][0]['t'] == ('shuffle' if leading_shuffle else 'draw')
    if kind == 'CURE_ALL':
        assert proof['energy_input']['origin'] == 'native_input_proved'
        assert proof['energy_input']['end_cursor'] == proof['energy_input']['start_cursor'] + 1
        assert result['checks']['native_input_proved_potion_energy'] == 1


def test_explicit_start_keeps_original_once_only_path_without_draw_inference(monkeypatch):
    (result, _), commands = draw_replay(monkeypatch, fault='explicit_start')
    assert len(commands) == 1 and commands[0] == ('use_potion', 'potion'), result
    assert not result['recovered_effect_potions']
