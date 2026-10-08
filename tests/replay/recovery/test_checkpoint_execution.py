"""Owned checkpoint controls execute; resumed opening still uses ordinary FIFOs."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

import autospire.replay.evidence.v6_hp as hp_adapter
import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.converter as converter
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.segment as execution_segment
from autospire.replay.execution.segment_start import CombatReplay, NewRun
from autospire.replay.recovery.checkpoint_execution import CheckpointExecution, ResourceConsumption
from autospire.replay.recovery.checkpoint_plan import build_combat_restart_plan

ROOT = Path(__file__).parents[3]
FIXTURE = ROOT / 'tests/fixtures/replay/checkpoint-execution-opening.json'


def evidence(state):
    ev = state['replay_evidence']
    # Explicit empty native journal mock; original captured bytes stay unchanged.
    assert ev['turn_end_card_events'] == [] and ev['pending_turn_end_cards'] == []
    ev['turn_end_card_history_version'] = 4
    ev.update(blocked_auto_history_version=2, blocked_auto_combat_ref=ev['creature_combat_ref'],
        blocked_auto_player_ref=ev['energy_player_ref'], blocked_auto_events=[], pending_blocked_auto=[],
        potion_use_history_version=3)
    # This fixture explicitly supplies empty operation histories for its seeded prefix.
    ev.update(player_heal_history_version=1, player_max_hp_history_version=1)
    ev.setdefault('player_heals', [])
    ev.setdefault('player_max_hp_changes', [])
    return ev


def fixture():
    """Captured openings with a synthetic already-seeded prefix/action suffix."""
    frames = json.loads(FIXTURE.read_text())
    before, restored = frames['original'], frames['restored']
    for state in (before, restored):
        evidence(state)['player_hp_changes'] = []
        state['replay_evidence']['selections'] = []
    initial = deepcopy(before)
    initial.update(decision='map_select', enemies=[])
    initial.pop('round')
    initial['context'].update(floor=1, room_type='Map')
    initial['autospire'].update(enemies=[], cards=[c for c in before['autospire']['cards'] if c['zone'] == 'deck'],
        map=[dict(ref='map:0:1:3',kind='Monster',col=3,row=1,visited=False,current=False,children=[])],
        legal_actions=[dict(tokens=['select_map_node', 'map:0:1:3'], command=dict(cmd='action', action='select_map_node',
            args=dict(col=3, row=1)))])
    ev = initial['replay_evidence']
    for history in ('creature_events', 'energy_changes', 'drawn_cards'):
        ev[history] = []
    ev.update(creature_combat_ref=None, energy_combat_ref=None, energy_pcs_ref=None,
        turn_end_card_combat_ref=None, blocked_auto_combat_ref=None, checkpoint=None, opening_rng=None)
    after = deepcopy(before)
    after['round'] = 2
    after['player']['hp'] -= 1
    ev = after['replay_evidence']
    player, combat = ev['energy_player_ref'], ev['creature_combat_ref']
    enemy = after['autospire']['enemies'][0]
    domain = dict(combat_ref=combat, player_ref=player, act=1, floor=2, round=1)
    move = dict(event='move', cursor=0, **domain, actor_ref=enemy['ref'], actor_kind=enemy['kind'],
        actor_is_player=False, state_id='OIL_SPRAY_MOVE', intents=['attack', 'debuff'])
    hit = dict(event='hit', cursor=1, **domain, actor_ref=enemy['ref'], actor_kind=enemy['kind'],
        actor_is_player=False, target_ref=player, receiver_ref=player, target_kind='CHARACTER.REGENT',
        target_is_player=True, target_is_enemy=False, unblocked_damage=1, blocked_damage=5,
        was_target_killed=False, card_kind=None)
    power = dict(event='power', cursor=2, **domain, actor_ref=enemy['ref'], actor_kind=enemy['kind'],
        actor_is_player=False, target_ref=player, target_kind='CHARACTER.REGENT', target_is_player=True,
        target_is_enemy=False, power_kind='POWER.WEAK_POWER', n=1)
    ev['creature_events'] = [move, hit, power, dict(power, cursor=3, n=2)]
    hp = dict(cursor=0, player_ref=player, player_kind='CHARACTER.REGENT', before=44, after=43, delta=-1,
              act=1, floor=2, act_floor=2, round=1, room_type='Monster', room_kind='ENCOUNTER.SLUDGE_SPINNER_WEAK')
    ev['player_hp_changes'] = [hp]
    ev['player_damage_received'] = [dict(cursor=0, player_ref=player, player_kind='CHARACTER.REGENT',
        receiver_ref=player, receiver_kind='CHARACTER.REGENT', dealer_ref=enemy['ref'], dealer_kind=enemy['kind'],
        dealer_slot=None, card_ref=None, card_kind=None, card_upgrade=None, card_owner_ref=None,
        unblocked_damage=1, blocked_damage=5, overkill_damage=0, was_target_killed=False,
        was_fully_blocked=False, was_block_broken=True, hp_cursor=1, props='Move', act=1, floor=2, act_floor=2,
        round=1, room_type='Monster', room_kind='ENCOUNTER.SLUDGE_SPINNER_WEAK')]
    hand = [c for c in before['autospire']['cards'] if c['zone'] == 'hand']
    ev['hand_flushes'] = [dict(round=1, flushed=deepcopy(hand), retained=[], departure_cursor=0, play_cursor=0,
        draw_cursor=len(hand), turn_end_card_cursor=0, blocked_auto_cursor=0, blocked_auto_pending=[])]
    for card in after['autospire']['cards']:
        if card['zone'] == 'hand':
            card['zone'] = 'discard'
    ev['drawn_cards'] += [dict(ref='unrecorded-next-turn', kind='CARD.STRIKE_REGENT', turn_start=True)]
    ev['energy_changes'] += [dict(row, cursor=len(ev['energy_changes']) + i, round=2)
                             for i, row in enumerate(deepcopy(before['replay_evidence']['energy_changes']))]

    original_rows = [json.loads(line) for line in gzip.decompress(
        (ROOT / 'tests/fixtures/replay/checkpoint-plan/202e9a0b3143ef1f.jsonl.gz').read_bytes()).splitlines()]
    header = deepcopy(original_rows[0])
    header.update(starting_deck=deepcopy(original_rows[41]['final_deck']),
                  starting_relics=deepcopy(original_rows[42]['starting_relics']))
    events = [header, dict(t='hp', hp=44, act=1, floor=0),
        dict(t='map', act=1, floor=0, nodes=[dict(coord='3,1', kind='monster')]),
        deepcopy(original_rows[15]),
        *deepcopy(original_rows[19:27]), dict(t='end_turn', side='player', n=1, act=1, floor=2),
        *deepcopy(original_rows[36:48]), *deepcopy(original_rows[48:54])]
    first = next(row for row in events if row['t'] == 'resume')
    # Resumed STRIKE independently kills the enemy through the normal callback
    # and combat_end path. This suffix tests execution, not native card balance.
    draws = [r for r in events[events.index(first):] if r['t'] == 'draw']
    strike = next(r for r in draws if r['id'] == 'STRIKE_REGENT')
    events.extend([dict(t='play', c=strike['c'], id=strike['id'], up=0, target='SLUDGE_SPINNER', target_cid=original_rows[47]['enemies'][0]['cid'],
        cost_paid=1, stars_paid=0, auto=False, play_index=0, play_count=1, act=1, floor=2),
        dict(t='hit', src='player', dst='SLUDGE_SPINNER', dst_cid=original_rows[47]['enemies'][0]['cid'],
            dmg=restored['enemies'][0]['hp'], blocked=0, killed=True, card='STRIKE_REGENT', act=1, floor=2),
        dict(t='combat_end', result='win', act=1, floor=2),
        dict(t='decision', decision_id=99, decision_type='card_reward', options=[], n_presented=0,n_selectable=0,act=1,floor=2),
        dict(t='replay_pause', act=1, floor=2)])
    for i, event in enumerate(events):
        event['s'] = i

    won = deepcopy(restored)
    won['decision'] = 'reward_screen'
    won.pop('round')
    ev = won['replay_evidence']
    target = restored['autospire']['enemies'][0]
    chosen = next(c for c in restored['autospire']['cards'] if c['zone'] == 'hand' and c['kind'] == 'CARD.STRIKE_REGENT')
    ev['played_cards'] = [dict(ref=chosen['ref'], kind=chosen['kind'], target=target['ref'], auto=False, play_index=0, play_count=1,
                              cost_paid=1, stars_paid=0, result_pile='discard')]
    ev['creature_events'] = [dict(event='hit', cursor=0, combat_ref=ev['creature_combat_ref'],
        player_ref=ev['energy_player_ref'], act=1, floor=2, round=1, actor_ref=ev['energy_player_ref'],
        actor_kind='CHARACTER.REGENT', actor_is_player=True, target_ref=target['ref'], target_kind=target['kind'],
        target_is_player=False, target_is_enemy=True, receiver_ref=target['ref'], unblocked_damage=restored['enemies'][0]['hp'],
        blocked_damage=0, was_target_killed=True, card_kind=chosen['kind'])]
    ev['energy_changes'].append(dict(ev['energy_changes'][-1], cursor=2, operation='lose_energy', before=3,
                                    after=2, delta=-1, requested='1'))
    won['energy'] = 2
    won['enemies'] = []
    won['autospire'].update(enemies=[], rewards=[], legal_actions=[])
    next(c for c in won['autospire']['cards'] if c['ref'] == chosen['ref'])['zone'] = 'discard'
    return events, initial, before, after, restored, won


def run(monkeypatch, *, fault=None, include_noncombat=False):
    events, initial, before, after, restored, won = fixture()
    if fault in {'bad_hit', 'bad_power', 'bad_end_hp'}:
        kind, field, value = {'bad_hit': ('hit', 'dmg', 2), 'bad_power': ('power', 'n', 9),
                              'bad_end_hp': ('end', 'hp', 42)}[fault]
        next(row for row in events if row['t'] == kind)[field] = value
    elif fault == 'missing_resumed_draw':
        resume = next(i for i, row in enumerate(events) if row['t'] == 'resume')
        at = next(i for i in range(resume, len(events)) if events[i]['t'] == 'draw')
        events.pop(at)
        for i, row in enumerate(events):
            row['s'] = i
    elif fault == 'startup_history':
        initial['replay_evidence']['player_hp_changes'] = [dict(cursor=0, before=44, after=44, delta=0,
            player_ref=initial['replay_evidence']['energy_player_ref'], player_kind='CHARACTER.REGENT')]
    elif fault == 'pending_blocked':
        after['replay_evidence']['pending_blocked_auto'] = [dict(operation_id=1, status='blocked')]
    elif fault == 'wrong_restore_epoch':
        restored['replay_evidence']['restored_checkpoint']['epoch'] = 99
    elif fault == 'reused_domain':
        restored['replay_evidence']['energy_player_ref'] = before['replay_evidence']['energy_player_ref']
    elif fault == 'wrong_capture_action':
        before['replay_evidence']['checkpoint']['capture_action_ordinal'] = 2
    elif fault == 'changed_saved_rng':
        before['replay_evidence']['checkpoint']['saved_projection']['rng']['rngs']['shuffle']['counter'] += 1
    elif fault == 'restore_error':
        pass
    elif fault == 'extra_energy':
        row = deepcopy(before['replay_evidence']['energy_changes'][-1])
        before['replay_evidence']['energy_changes'].extend([
            dict(row, cursor=2, operation='gain_energy', before=3, after=4, delta=1, requested='1'),
            dict(row, cursor=3, operation='lose_energy', before=4, after=3, delta=-1, requested='1')])
    elif fault == 'changed_restore_capability':
        restored['replay_evidence']['blocked_auto_history_version'] = 1
    elif fault == 'pending_restored_task':
        restored['replay_evidence']['pending_creature_death_transitions'] = ['unfinished']
    elif fault == 'foreign_end_card':
        next(row for row in events if row['t'] == 'end')['final_deck'][0]['c'] = 99999
    elif fault == 'extra_potion_marker':
        after['replay_evidence']['potion_uses'].append({'unconsumed': True})
    elif fault == 'extra_gold_write':
        after['replay_evidence']['gold_changes'].append({'unconsumed': True})
    elif fault == 'malformed_residual_energy':
        after['replay_evidence']['energy_changes'][-1]['delta'] = True
    elif fault == 'unread_blocked_stream':
        after['replay_evidence']['blocked_auto_events'].append({'unconsumed': True})
    elif fault == 'resumed_unread_energy':
        row = won['replay_evidence']['energy_changes'][-1]
        won['replay_evidence']['energy_changes'].extend([
            dict(row,cursor=3,operation='gain_energy',before=2,after=3,delta=1,requested='1'),
            dict(row,cursor=4,operation='lose_energy',before=3,after=2,delta=-1,requested='1')])
    elif fault == 'resumed_unread_hp':
        row = after['replay_evidence']['player_hp_changes'][0]
        player = won['replay_evidence']['energy_player_ref']
        won['replay_evidence']['player_hp_changes'] = [
            dict(row,cursor=0,player_ref=player,before=44,after=43,delta=-1),
            dict(row,cursor=1,player_ref=player,before=43,after=44,delta=1)]
    traces = []

    class Client:
        def __init__(self, *args, **kwargs):
            assert kwargs == {'allow_replay_checkpoints': True}
            self.current = None
            self.trace = []
            traces.append(self.trace)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.trace.append('close')

        def request(self, command):
            assert command['cmd'] == 'start_run' and command['replay_checkpoints'] is True
            self.trace.append('start')
            self.current = deepcopy(initial)
            return self.current

        def submit(self, command, *, revision):
            self.trace.append(command[0])
            self.current = deepcopy(before if command[0] == 'select_map_node' else after if command[0] == 'end_turn' else won)
            return self.current

        def restore_replay_checkpoint(self, checkpoint_id, *, expected_epoch):
            assert checkpoint_id == self.current['replay_evidence']['checkpoint']['id']
            assert expected_epoch == 1
            self.trace.append('restore')
            if fault == 'restore_error':
                raise RuntimeError('actual restore transport error')
            self.current = deepcopy(restored)
            return self.current

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    monkeypatch.setattr(execution_artifacts, 'engine_fingerprint', lambda engine: {'sts2.dll': before['replay_evidence']['checkpoint']['build_sha256']})
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in events)
    return converter.convert(events, ROOT, checkpoint_raw=raw, include_noncombat=include_noncombat), traces


def test_actual_restore_uses_fresh_own_client_and_normal_resumed_consumers(monkeypatch):
    (result, samples), traces = run(monkeypatch)
    assert result['error'] == 'validated reload boundary', result
    assert result['completed_combats'] == 1 and len(samples) == 1
    assert traces == [['start', 'select_map_node', 'end_turn', 'close'],
                      ['start', 'select_map_node', 'restore', 'play_card', 'close']]
    assert [a['action'] for a in result['actions']] == ['select_map_node', 'play_card']
    assert result['checkpoint_execution']['executed_reloads']
    assert len(result['checkpoint_execution']['controls']) == 1
    assert result['checks']['native_drawn_instance'] == 10


def test_noncombat_prefix_waits_for_restored_combat_then_commits_once(monkeypatch):
    (result, samples), traces = run(monkeypatch, include_noncombat=True)
    assert result['error'] == 'validated reload boundary', result
    assert result['completed_combats'] == 1 and len(samples) == 2
    assert result['noncombat_samples'] == 1 and result['discarded_noncombat'] == 0
    assert [sample['sequence'] for sample in samples] == sorted({sample['sequence'] for sample in samples})
    sample = next(sample for sample in samples if sample.get('sample_scope') == 'noncombat')
    assert sample['action'][0] == 'select_map_node'
    assert sample['validation_scope'] == 'following_checked_combat'
    assert sample['validated_at_sequence'] > sample['sequence']
    assert sum('select_map_node' in trace for trace in traces) == 2
    assert sum(action['action'] == 'select_map_node' for action in result['actions']) == 1


def test_noncombat_prefix_stays_provisional_when_restore_fails(monkeypatch):
    (result, samples), _ = run(monkeypatch, include_noncombat=True, fault='restore_error')
    assert result['error'] == 'actual restore transport error'
    assert not samples and result['noncombat_samples'] == 0 and result['discarded_noncombat'] == 1


@pytest.mark.parametrize('fault', ['bad_hit', 'bad_power', 'bad_end_hp', 'missing_resumed_draw', 'startup_history',
                                 'pending_blocked', 'wrong_restore_epoch', 'reused_domain', 'wrong_capture_action',
                                 'changed_saved_rng', 'restore_error', 'extra_energy',
                                 'changed_restore_capability', 'pending_restored_task', 'foreign_end_card',
                                 'extra_potion_marker', 'extra_gold_write', 'malformed_residual_energy',
                                 'unread_blocked_stream', 'resumed_unread_energy', 'resumed_unread_hp'])
def test_contradiction_or_unproved_epoch_never_exports_recovered_samples(monkeypatch, fault):
    (result, samples), traces = run(monkeypatch, fault=fault)
    assert result['error'] != 'validated reload boundary' and not samples, result
    if fault in {'bad_hit', 'bad_power'}:
        assert result['last_sequence'] < next(i for i, row in enumerate(fixture()[0]) if row['t'] == 'end')
        assert all('restore' not in trace for trace in traces)


def test_foreign_or_fabricated_entry_proof_cannot_call_client():
    events = [json.loads(line) for line in gzip.decompress(
        (ROOT / 'tests/fixtures/replay/checkpoint-plan/202e9a0b3143ef1f.jsonl.gz').read_bytes()).splitlines()]
    branches, _ = execution_restart_planning.replay_restarts(events[:55])
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in events)
    plan = build_combat_restart_plan(raw, expected_source_sha256=hashlib.sha256(raw).hexdigest(), resume_index=43,
        restart_metadata=branches[0][1], checkpoint_card_mapper=execution_restart_planning.checkpoint_card_mapping)
    session = CheckpointExecution(plan, build_sha256='0' * 64, target=plan.restart, recover=True)
    with pytest.raises(ValueError, match='fabricated EntryProof'):
        session.restore({}, None, {})
    foreign = replace(plan.restart, original_first_input_index=0)
    with pytest.raises(ValueError, match='foreign lineage'):
        CheckpointExecution(plan, build_sha256='0' * 64, target=foreign, recover=True)


def test_resource_cursor_rejects_unexplained_fresh_history():
    _, initial, *_ = fixture()
    initial['replay_evidence']['player_hp_changes'] = [dict(cursor=0, player_ref=initial['replay_evidence']['energy_player_ref'],
        player_kind='CHARACTER.REGENT', before=44, after=44, delta=0,act=1,floor=1,act_floor=1,round=None)]
    with pytest.raises(ValueError, match='fresh resource history origin'):
        ResourceConsumption(initial, player_kind='CHARACTER.REGENT')


def real_plan(name='202e9a0b3143ef1f', target=43):
    raw = gzip.decompress((ROOT / f'tests/fixtures/replay/checkpoint-plan/{name}.jsonl.gz').read_bytes())
    rows = [json.loads(line) for line in raw.splitlines()]
    first = next(i for i in range(target + 1, len(rows)) if rows[i]['t'] == 'play')
    branches, _ = execution_restart_planning.replay_restarts(rows[:first + 1])
    metadata = [value for _, value in branches]
    chosen = next(i for i, value in enumerate(metadata) if value['resume_sequence'] == target)
    return build_combat_restart_plan(raw, expected_source_sha256=hashlib.sha256(raw).hexdigest(),
        resume_index=target, restart_metadata=metadata[chosen], earlier_restart_metadata=metadata[:chosen],
        checkpoint_card_mapper=execution_restart_planning.checkpoint_card_mapping)


def startup_session():
    frames = json.loads((ROOT / 'tests/fixtures/replay/checkpoint-execution-startup.json').read_text())
    state = frames['requests'][0]['response']
    plan = real_plan()
    session = CheckpointExecution(plan, build_sha256='0' * 64, target=plan.restart, recover=False)
    class Client:
        current = state
    session.client = Client()
    return session, state, frames


def test_first_start_neow_reset_and_source_heal_are_separate_proofs():
    session, state, frames = startup_session()
    proof = session.prove_startup(state)
    resource = ResourceConsumption(state, player_kind='CHARACTER.REGENT', startup=proof)
    assert resource.hp == 0 and resource.cursors['hp_cursor'] == 1
    with pytest.raises(ValueError, match='unconsumed resource'):
        resource.idle(state)
    source = hp_adapter.normalize_legacy_hp(frames['source_prefix'])[3]
    resource.consume(source, state, enemies={})
    assert resource.hp == 60 and resource.cursors['hp_cursor'] == 2 and resource.heal_callback is None
    resource.idle(state)
    completed = frames['requests'][2]['response']
    resource.consume(hp_adapter.normalize_legacy_hp(frames['source_prefix'])[13], completed, enemies={})
    assert resource.hp == 44 and resource.cursors['hp_cursor'] == 3
    resource.idle(completed)


@pytest.mark.parametrize('fault', ['extra_initial_write', 'foreign_player', 'bool_position', 'changed_delta',
                                  'later_response', 'non_unique_start', 'changed_loss'])
def test_startup_proof_does_not_swallow_unknown_or_later_writes(fault):
    session, state, frames = startup_session()
    if fault == 'extra_initial_write':
        state['replay_evidence']['player_hp_changes'].append(dict(state['replay_evidence']['player_hp_changes'][-1], cursor=2))
    elif fault == 'foreign_player':
        state['replay_evidence']['player_hp_changes'][0]['player_ref'] = 'foreign'
    elif fault == 'bool_position':
        state['replay_evidence']['player_hp_changes'][0]['floor'] = True
    elif fault == 'changed_delta':
        state['replay_evidence']['player_hp_changes'][1]['delta'] = 59
    elif fault == 'later_response':
        state = frames['requests'][2]['response']
        session.client.current = state
    elif fault == 'non_unique_start':
        session.actions.append({})
    if fault != 'changed_loss':
        with pytest.raises(ValueError, match='checkpoint execution|native player healing'):
            session.prove_startup(state)
        return
    proof = session.prove_startup(state)
    resource = ResourceConsumption(state, player_kind='CHARACTER.REGENT', startup=proof)
    source = hp_adapter.normalize_legacy_hp(frames['source_prefix'])
    resource.consume(source[3], state, enemies={})
    bad = dict(source[13], d=-15, hp=45)
    with pytest.raises(ValueError, match='source HP write mismatch'):
        resource.consume(bad, frames['requests'][2]['response'], enemies={})
    assert resource.cursors['hp_cursor'] == 2 and resource.hp == 60


def test_00f_earlier_ordinary_reload_cannot_be_canonically_deleted():
    plan = real_plan('00f1d9a252b1a7f6', target=650)
    assert plan.earlier_reloads[0].resume_index == 345
    assert plan.earlier_reloads[0].interrupted_end_turn_index is None
    session = CheckpointExecution(plan, build_sha256='0' * 64, target=plan.restart, recover=True)
    assert session.should_restore(plan.earlier_reloads[0])
    with pytest.raises(ValueError, match='earlier native load not executed'):
        session.prove_entry(plan.restart, plan.restart.original_first_input_index, {}, {}, resources={})


def test_model_projection_uses_physical_identity_not_guid_sorting():
    import re

    from autospire.replay.recovery.checkpoint_execution import sample_projection
    _, _, before, *_ = fixture()
    sample = dict(sequence=27, observation={k:v for k,v in before.items() if k != 'replay_evidence'}, action=['end_turn'])
    refs = sorted(set(re.findall(r'"([0-9a-f]{32})"', json.dumps(sample))))
    mapping = {ref: f'{len(refs)-i:032x}' for i,ref in enumerate(refs)}
    def renamed(value):
        if type(value) is str:
            return mapping.get(value, value)
        if type(value) is list:
            return [renamed(v) for v in value]
        if type(value) is dict:
            return {mapping.get(k,k):renamed(v) for k,v in value.items()}
        return value
    other = renamed(sample)
    cards = other['observation']['autospire']['cards']
    draw = iter(sorted((c for c in cards if c['zone']=='draw'),key=lambda c:c['ref']))
    other['observation']['autospire']['cards'] = [next(draw) if c['zone']=='draw' else c for c in cards]
    expected = sample_projection([sample],ascension=10)
    assert sample_projection([other],ascension=10) == expected
    changed = deepcopy(other)
    changed['observation']['autospire']['state']['player']['gold'] += 1
    assert sample_projection([changed],ascension=10) != expected
    changed = deepcopy(other)
    changed['action'] = next(a['tokens'] for a in changed['observation']['autospire']['legal_actions']
                             if a['tokens'][0] == 'play_card')
    assert sample_projection([changed],ascension=10) != expected
    changed = deepcopy(other)
    card = next(c for c in changed['observation']['autospire']['cards'] if c['zone']=='draw')
    card['upgrade'] += 1
    assert sample_projection([changed],ascension=10) != expected


def test_complete_action_mask_and_pet_identity_are_audited():
    from autospire.replay.recovery.checkpoint_execution import sample_projection
    _, _, before, *_ = fixture()
    observation = {k:v for k,v in before.items() if k!='replay_evidence'}
    observation['autospire']['pets'] = [dict(ref='pet-original',kind='MONSTER.OSTY',hp=1,max_hp=1,block=0)]
    sample = dict(sequence=27,observation=observation,action=['end_turn'])
    expected = sample_projection([sample],ascension=10)
    changed = deepcopy(sample)
    changed['observation']['autospire']['pets'][0]['ref'] = 'pet-fresh'
    assert sample_projection([changed],ascension=10) == expected
    changed['observation']['autospire']['pets'][0]['hp'] = 2
    assert sample_projection([changed],ascension=10) != expected
    changed = deepcopy(sample)
    actions = changed['observation']['autospire']['legal_actions']
    actions.remove(next(action for action in actions if action['tokens'][0]=='play_card'))
    assert sample_projection([changed],ascension=10) != expected


@pytest.mark.parametrize('requested', [31,999])
def test_generic_heal_requires_actual_unclamped_request(requested):
    _, _, before, after, *_ = fixture()
    resource = ResourceConsumption(before,player_kind='CHARACTER.REGENT')
    resource.consume(dict(t='turn',n=1,side='player',act=1,floor=2),before,enemies={})
    row = deepcopy(after['replay_evidence']['player_hp_changes'][0])
    healed = deepcopy(before)
    healed['player']['hp'] = 75
    healed['replay_evidence']['player_hp_changes'] = [dict(row,before=44,after=75,delta=31)]
    source = dict(t='hp',s=10,src='heal',dst='player',d=requested,hp=44+requested,act=1,floor=2)
    if requested == 999:
        with pytest.raises(ValueError,match='unproved source healing request'):
            resource.consume(source,healed,enemies={})
        assert resource.hp == 44 and resource.cursors['hp_cursor'] == 0
    else:
        resource.consume(source,healed,enemies={})
        assert resource.hp == 75 and resource.cursors['hp_cursor'] == 1
        resource.consume(dict(source,s=11,hp=75,src=None),healed,enemies={})
        resource.idle(healed)


@pytest.mark.parametrize('fault', ['second_heal_request','foreign_location','bool_delta','foreign_player_cid'])
def test_heal_callback_is_not_another_request_or_foreign_position(fault):
    _, _, before, after, *_ = fixture()
    resource = ResourceConsumption(before,player_kind='CHARACTER.REGENT')
    row = deepcopy(after['replay_evidence']['player_hp_changes'][0])
    healed = deepcopy(before)
    healed['player']['hp'] = 75
    healed['replay_evidence']['player_hp_changes'] = [dict(row,before=44,after=75,delta=31)]
    resource.consume(dict(t='hp',s=10,src='heal',dst='player',d=31,hp=75,act=1,floor=2),healed,enemies={})
    callback = dict(t='hp',s=11,dst='player',d=31,hp=75,act=1,floor=2)
    if fault=='second_heal_request':
        callback['src']='heal'
    elif fault=='foreign_location':
        callback['floor']=999
    elif fault=='bool_delta':
        callback['d']=True
    else:
        callback['dst_cid']=999
    with pytest.raises(ValueError,match='healing callback mismatch|source HP type/identity'):
        resource.consume(callback,healed,enemies={})
    assert resource.heal_callback is not None and resource.cursors['hp_cursor']==1


@pytest.mark.parametrize('fault', [None,'wrong_request','foreign_pcs','wrong_round','bool_location','wrong_balance','wrong_max'])
def test_nonzero_reset_receipt_is_a_barrier_followed_by_actual_assignment(fault):
    _, _, before, *_ = fixture()
    start = deepcopy(before)
    start['replay_evidence']['energy_changes'] = []
    resource = ResourceConsumption(start,player_kind='CHARACTER.REGENT')
    state = deepcopy(start)
    state['round']=3
    row = before['replay_evidence']['energy_changes'][-1]
    rows = [dict(row,cursor=0,operation='lose_energy',before=3,after=1,delta=-2,requested='2',round=2),
            dict(row,cursor=1,operation='reset_energy',before=1,after=1,delta=0,requested=None,round=3),
            dict(row,cursor=2,operation='assignment',before=1,after=3,delta=2,requested='3',round=3)]
    state['replay_evidence']['energy_changes']=rows
    payment = deepcopy(state)
    payment['round']=2
    payment['energy']=1
    payment['replay_evidence']['energy_changes']=deepcopy(rows[:1])
    resource.consume(dict(t='play',id='DEFEND_REGENT',c=1,cost_paid=2,act=1,floor=2),payment,enemies={})
    if fault=='wrong_request':
        rows[2]['requested']='999'
    elif fault=='foreign_pcs':
        rows[1]['pcs_ref']='foreign'
    elif fault=='wrong_round':
        rows[2]['round']=2
    elif fault=='bool_location':
        rows[1]['act']=True
    elif fault=='wrong_balance':
        rows[1].update(before=2,after=2)
        rows[2].update(before=2,delta=1)
    elif fault=='wrong_max':
        state['max_energy']=4
    if fault is not None:
        with pytest.raises(ValueError,match='checkpoint execution|native player healing'):
            resource.consume(dict(t='turn',n=3,side='player',act=1,floor=2),state,enemies={})
        assert resource.cursors['energy_cursor']==1
    else:
        resource.consume(dict(t='turn',n=3,side='player',act=1,floor=2),state,enemies={})
        assert resource.cursors['energy_cursor']==3
        resource.idle(state)


def synthetic_heal_receipt(before, after, row, *, requested, maximum=None):
    """Explicit synthetic operation, not evidence inferred from a legacy snapshot.

    The test author supplies the actual native request and setter result for the
    isolated command; recorded old frames did not capture these capabilities.
    """
    for frame in (before, after):
        ev = frame['replay_evidence']
        ev.update(player_heal_history_version=1, player_max_hp_history_version=1)
        ev.setdefault('player_heals', [])
        ev.setdefault('player_max_hp_changes', [])
    old, new = before['replay_evidence'], after['replay_evidence']
    receipt = dict(cursor=len(old['player_heals']), operation='heal_internal', status='completed',
        requested=requested, before=before['player']['hp'], after=after['player']['hp'],
        max_hp=maximum if maximum is not None else before['player']['max_hp'],
        hp_cursor=len(old['player_hp_changes']),
        write_cursor=row['cursor'] if row is not None else None,
        max_hp_cursor=len(new['player_max_hp_changes']), entered_setter=True,
        **{k: row[k] for k in ('player_ref', 'player_kind', 'act', 'floor', 'act_floor',
                              'room_type', 'room_kind', 'round')} if row is not None else {})
    if row is None:
        receipt.update(player_ref=old['energy_player_ref'], player_kind='CHARACTER.REGENT',
            act=before['context']['act'], floor=7, act_floor=before['context']['floor'],
            room_type='RestSite', room_kind=None, round=None)
    new['player_heals'] = [*deepcopy(old['player_heals']), receipt]
    return receipt


def rest_resource(*, full=False):
    _, _, frame, after, *_ = fixture()
    before = deepcopy(frame)
    before.update(decision='rest_site')
    before.pop('round')
    before['context'].update(floor=7,room_type='RestSite')
    before['player']['hp']=75 if full else 29
    ev=before['replay_evidence']
    ev.update(energy_changes=[],energy_combat_ref=None,energy_pcs_ref=None)
    before['autospire']['choices']=[dict(ref='actual-heal',kind='HEAL',action='choose_option',context='rest_site',
        argument='option_index',index=0,enabled=True,price=None,card=None,stats={'heal':'22.5'})]
    done=deepcopy(before)
    done['decision']='map_select'
    done['player']['hp']=75 if full else 51
    row=deepcopy(after['replay_evidence']['player_hp_changes'][0])
    row.update(before=before['player']['hp'],after=done['player']['hp'],delta=done['player']['hp']-before['player']['hp'],
        floor=7,act_floor=7,room_type='RestSite',room_kind=None,round=None)
    done['replay_evidence']['player_hp_changes']=[] if full else [row]
    synthetic_heal_receipt(before, done, None if full else row, requested='22.5')
    resource=ResourceConsumption(before,player_kind='CHARACTER.REGENT')
    source=dict(t='hp',s=358,src='heal',dst='player',d=22,hp=before['player']['hp']+22,act=1,floor=7)
    record=dict(index=358,sequence=358,action=('choose_option','actual-heal'),before=before,after=done)
    return resource,source,record,done


@pytest.mark.parametrize('full',[False,True])
def test_actual_noncombat_rest_request_needs_no_combat_hp_callback(full):
    resource,source,record,done=rest_resource(full=full)
    resource.bind_input(record)
    resource.consume(source,done,enemies={})
    assert resource.heal_callback is None and resource.cursors['hp_cursor']==int(not full)
    assert resource.hp == (75 if full else 51)
    resource.idle(done)


def test_full_hp_rest_receipt_cannot_be_reused_without_advancing_hp_history():
    resource, source, record, done = rest_resource(full=True)
    resource.bind_input(record)
    resource.consume(source, done, enemies={})
    assert resource.cursors['hp_cursor'] == 0
    with pytest.raises(ValueError, match='reused rest Heal request'):
        resource.consume(source, done, enemies={})


@pytest.mark.parametrize('fault',['excess_request','false_full_hp','source_swap','room_swap','extra_hp_write',
    'active_combat','wrong_choice','missing_input','source_float_location'])
def test_rest_no_callback_exemption_requires_complete_actual_request_proof(fault):
    resource,source,record,done=rest_resource(full=fault=='false_full_hp')
    if fault=='excess_request':
        source.update(d=999,hp=1028)
    elif fault=='false_full_hp':
        source['hp']=75
    elif fault=='source_swap':
        record['sequence']=record['index']=359
    elif fault=='room_swap':
        record['before']['context']['floor']=6
    elif fault=='extra_hp_write':
        old=done['replay_evidence']['player_hp_changes'][0]
        done['replay_evidence']['player_hp_changes'].append(dict(old,cursor=1,before=51,after=51,delta=0))
    elif fault=='active_combat':
        record['before']['replay_evidence']['energy_combat_ref']='active'
    elif fault=='wrong_choice':
        record['action']=('choose_option','wrong')
    elif fault=='source_float_location':
        source['floor']=7.0
    if fault!='missing_input':
        resource.bind_input(record)
    with pytest.raises(ValueError,match='checkpoint execution|native player healing'):
        resource.consume(source,done,enemies={})
    assert resource.cursors['hp_cursor']==0


@pytest.mark.parametrize('full,act2', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('fault', [None, 'proposal', 'source_act', 'source_floor', 'native_act_floor'])
def test_converter_rest_keeps_original_proposal_and_separate_cumulative_floor(monkeypatch, full, act2, fault):
    from types import SimpleNamespace
    resource, heal, record, done = rest_resource(full=full)
    before = record['before']
    if act2:
        heal.update(act=2, floor=19)
        for frame in (before, done):
            frame['context'].update(act=2, floor=2)
        for row in done['replay_evidence']['player_hp_changes'] + done['replay_evidence']['player_heals']:
            row.update(act=2, floor=19, act_floor=2)
    for frame in (before, done):
        frame['autospire']['potions'] = []
        frame['player']['potions'] = []
        ev = frame['replay_evidence']
        ev['creature_combat_ref'] = None
        for key in ('drawn_cards', 'creature_events', 'selections'):
            ev[key] = []
        frame['autospire']['legal_actions'] = [dict(tokens=['choose_option', 'actual-heal'],
            command=dict(cmd='action', action='choose_option', args=dict(option_index=0)))]
        # The isolated Rest caller has no active or retained combat journals.
        for key in list(ev):
            if key.startswith(('turn_end_card', 'blocked_auto', 'pending_turn_end', 'pending_blocked')):
                ev.pop(key)
    events = [dict(t='header', character='REGENT', replay_version=6, seed='rest', ascension=10),
        dict(t='room', kind='restsite', id='REST_SITE', act=heal['act'], floor=heal['floor']),
        heal, dict(t='rest', option='heal', act=heal['act'], floor=heal['floor']),
        dict(t='replay_pause', act=heal['act'], floor=heal['floor'])]
    for i, event in enumerate(events):
        event['s'] = i
    if fault == 'proposal':
        heal.update(d=999, hp=before['player']['hp'] + 999)
    elif fault == 'source_act':
        for event in events[1:]:
            event['act'] = 999
    elif fault == 'source_floor':
        for event in events[1:]:
            event['floor'] = 999
    elif fault == 'native_act_floor':
        done['replay_evidence']['player_heals'][0]['act_floor'] = 999
    plan = real_plan()
    session = CheckpointExecution(plan, build_sha256='test', target=plan.restart, recover=True)
    # This integration probe isolates the existing real converter Rest caller;
    # checkpoint entry/restore are independently covered by the full lineage.
    session.plan = SimpleNamespace(row=lambda i: deepcopy(events[i]),
                                   source_rows_json=tuple(json.dumps(row) for row in events))
    session.lineage_at_entry = lambda index: None
    session.prove_startup = lambda state: None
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

        def submit(self, command, **kwargs):
            commands.append(command)
            return deepcopy(done)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    result, samples = execution_segment._convert_segment(events, ROOT, start=CombatReplay(session) if session is not None else NewRun())
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert commands == [('choose_option', 'actual-heal')]
        assert session.resources.hp == (75 if full else 51)
        assert session.resources.cursors['hp_cursor'] == int(not full) and session.resources.heal_callback is None
        assert result['normalized_rest'][0]['source_hp'] == before['player']['hp'] + 22
    else:
        assert result['error'] != 'validated reload boundary' and not samples, result
        assert session.resources.cursors['hp_cursor'] == 0


@pytest.mark.parametrize('fault', [None, 'wrong_input', 'wrong_snapshot', 'wrong_request', 'other_potion', 'repeated'])
def test_checkpoint_cure_all_energy_input_is_bound_to_its_own_actual_command(fault):
    from autospire.replay.evidence.effect_potion import prove_effect_potion_energy
    from autospire.replay.evidence.potion_marker import validate_native_potion_use
    from tests.replay.evidence.test_effect_potion import real_cure_all
    before, after, plan = real_cure_all()
    marker = validate_native_potion_use(before, after, potion_ref=plan.potion_ref,
        potion_kind=plan.potion_kind, target_ref=plan.target_ref)
    proof = prove_effect_potion_energy(plan, before, after, marker)
    # A consumed prefix is supplied by the real converter before_action guard;
    # this probe only isolates the supplemental one-input FIFO consumer.
    initial = deepcopy(before)
    for history in ('energy_changes', 'player_hp_changes', 'player_damage_received'):
        initial['replay_evidence'][history] = []
    resource = ResourceConsumption(initial, player_kind='CHARACTER.IRONCLAD')
    resource.observe(before)
    resource.cursors.update(energy_cursor=62, hp_cursor=len(before['replay_evidence']['player_hp_changes']),
                            player_damage_cursor=len(before['replay_evidence']['player_damage_received']))
    record = dict(index=plan.completion_index, sequence=plan.trace[-1]['s'], action=plan.command,
                  before=before, after=after)
    if fault == 'wrong_input':
        record['index'] += 1
    elif fault == 'wrong_snapshot':
        record['before'] = deepcopy(before)
        record['before']['player']['gold'] += 1
    elif fault == 'wrong_request':
        proof = replace(proof, requested=999)
    elif fault == 'other_potion':
        proof = replace(proof, potion_kind='POTION.SWIFT_POTION')
    resource.bind_input(record)
    if fault in (None, 'repeated'):
        resource.consume_potion_energy_input(proof, after)
        assert resource.cursors['energy_cursor'] == 63
        if fault == 'repeated':
            with pytest.raises(ValueError, match='reused'):
                resource.consume_potion_energy_input(proof, after)
    else:
        with pytest.raises(ValueError, match='checkpoint execution|native player healing'):
            resource.consume_potion_energy_input(proof, after)
        assert resource.cursors['energy_cursor'] == 62


def byrdonis_resource(*, full=False, act2=False):
    captured = json.loads((ROOT / 'tests/fixtures/replay/checkpoint-execution-byrdonis-event.json').read_text())
    before, after = captured['before'], captured['after']
    outcome, heal = captured['source_window'][2:]
    if full:
        before['player']['hp'] = before['player']['max_hp']
        after['player']['hp'] = after['player']['max_hp']
        heal['hp'] = after['player']['hp']
        after['replay_evidence']['player_hp_changes'][-1].update(
            before=before['player']['hp'], after=after['player']['hp'])
    if act2:
        outcome.update(act=2, floor=19)
        heal.update(act=2, floor=19)
        for frame in (before, after):
            frame['context'].update(act=2, floor=2)
        after['replay_evidence']['player_hp_changes'][-1].update(act=2, floor=19, act_floor=2)
    for frame in (before, after):
        evidence(frame)
    row = after['replay_evidence']['player_hp_changes'][-1]
    after['replay_evidence']['player_max_hp_changes'] = [dict(
        cursor=0, before=66, after=73, delta=7, hp_cursor=2,
        **{k: row[k] for k in ('player_ref', 'player_kind', 'act', 'floor', 'act_floor',
                              'room_type', 'room_kind', 'round')})]
    synthetic_heal_receipt(before, after, row, requested='7', maximum=73)
    initial = deepcopy(before)
    for name in ('player_hp_changes', 'player_damage_received', 'energy_changes'):
        initial['replay_evidence'][name] = []
    resource = ResourceConsumption(initial, player_kind='CHARACTER.NECROBINDER')
    resource.observe(before)
    # This probe supplies the actual already-consumed prefix captured at126;
    # it does not exercise source initialization or authorize seeking in prod.
    resource.cursors.update(captured['resource_prefix']['cursors'])
    record = dict(index=125, sequence=125, action=tuple(captured['input']['action']),
                  before=before, after=after)
    source = dict(heal, dst='player', replay_hp_origin='v6_player_only_hp_hook')
    return resource, source, record, outcome, heal, after


@pytest.mark.parametrize('full,act2', [(False, False), (True, False), (False, True), (True, True)])
def test_byrdonis_owned_event_max_hp_gain_and_single_heal(full, act2):
    resource, source, record, outcome, heal, after = byrdonis_resource(full=full, act2=act2)
    resource.bind_input(record, source=outcome, following=heal)
    resource.consume(source, after, enemies={})
    assert (resource.hp, resource.maximum, resource.cursors['hp_cursor']) == (source['hp'], 73, 3)
    assert resource.heal_callback is None
    resource.idle(after)
    with pytest.raises(ValueError, match='checkpoint execution|native player healing'):
        resource.consume(source, after, enemies={})


def test_event_heal_maximum_cap_is_proved_by_actual_native_writes():
    resource, source, record, outcome, heal, after = byrdonis_resource()
    before = record['before']
    before['player']['max_hp'] = resource.maximum = 999999998
    after['player'].update(max_hp=999999999, hp=53)
    row = after['replay_evidence']['player_hp_changes'][-1]
    row.update(after=53, delta=1)
    after['replay_evidence']['player_max_hp_changes'][0].update(before=999999998, after=999999999, delta=1)
    after['replay_evidence']['player_heals'][0].update(requested='1', after=53, max_hp=999999999)
    source.update(d=1, hp=53)
    heal.update(d=1, hp=53)
    resource.bind_input(record, source=outcome, following=heal)
    resource.consume(source, after, enemies={})
    assert resource.maximum == 999999999 and resource.hp == 53


def test_native_event_receipts_do_not_depend_on_byrdonis_name_or_display_amount():
    resource, source, record, outcome, heal, after = byrdonis_resource()
    option = 'OTHER_EVENT.pages.INITIAL.options.GROW'
    choice = next(c for c in record['before']['autospire']['choices'] if c['ref'] == record['action'][1])
    choice.update(kind=option, context='EVENT.OTHER_EVENT:OTHER_EVENT.pages.INITIAL.description', stats={'maxhp': '999'})
    outcome['option_id'] = option
    for history in ('player_hp_changes', 'player_heals', 'player_max_hp_changes'):
        after['replay_evidence'][history][-1]['room_kind'] = 'EVENT.OTHER_EVENT'
    resource.bind_input(record, source=outcome, following=heal)
    resource.consume(source, after, enemies={})
    assert resource.maximum == 73 and resource.hp == 59


@pytest.mark.parametrize('fault', ['missing_plan_row', 'source_request', 'source_and_native_request',
    'wrong_input', 'wrong_choice', 'duplicate_choice', 'disabled_choice', 'wrong_event', 'extra_hp',
    'changed_prefix', 'wrong_player', 'wrong_pcs', 'active_combat', 'round', 'wrong_room',
    'wrong_maximum', 'capped_maximum',
    'source_bool_location', 'source_float_location', 'native_float_location', 'cap_bool'])
def test_byrdonis_event_request_rejects_unproved_changes_atomically(fault):
    resource, source, record, outcome, heal, after = byrdonis_resource()
    before = record['before']
    selected = next(c for c in before['autospire']['choices'] if c['ref'] == record['action'][1])
    row = after['replay_evidence']['player_hp_changes'][-1]
    if fault == 'missing_plan_row':
        outcome = None
    elif fault in {'source_request', 'source_and_native_request'}:
        source.update(d=999, hp=1051)
        if fault == 'source_and_native_request':
            row.update(after=1051, delta=999)
            after['player'].update(hp=1051, max_hp=1065)
            selected['stats']['maxhp'] = '999'
    elif fault == 'wrong_input':
        record['index'] += 1
    elif fault == 'wrong_choice':
        record['action'] = ('choose_option', 'unbound')
    elif fault == 'duplicate_choice':
        before['autospire']['choices'].append(deepcopy(selected))
    elif fault == 'disabled_choice':
        selected['enabled'] = False
    elif fault == 'wrong_event':
        selected['context'] = 'EVENT.OTHER'
    elif fault == 'extra_hp':
        after['replay_evidence']['player_hp_changes'].append(dict(row, cursor=3, before=59, after=59, delta=0))
    elif fault == 'changed_prefix':
        after['replay_evidence']['player_hp_changes'][0]['delta'] = -65
    elif fault == 'wrong_player':
        row['player_ref'] = 'foreign'
    elif fault == 'wrong_pcs':
        after['replay_evidence']['energy_pcs_ref'] = 'foreign'
    elif fault == 'active_combat':
        before['replay_evidence']['energy_combat_ref'] = 'active'
    elif fault == 'round':
        row['round'] = 1
    elif fault == 'wrong_room':
        row['room_kind'] = 'EVENT.OTHER'
    elif fault == 'wrong_maximum':
        after['player']['max_hp'] += 1
    elif fault == 'capped_maximum':
        resource.maximum = before['player']['max_hp'] = 999999998
        after['player']['max_hp'] = 999999999
    elif fault in {'float_request', 'bool_request', 'nan_request'}:
        selected['stats']['maxhp'] = {'float_request': 7.0, 'bool_request': True, 'nan_request': 'NaN'}[fault]
    elif fault == 'source_bool_location':
        source['act'] = True
    elif fault == 'source_float_location':
        source['floor'] = 3.0
    elif fault == 'native_float_location':
        before['context']['floor'] = 3.0
    elif fault == 'cap_bool':
        before['replay_evidence']['player_hp_history_version'] = True
    resource.bind_input(record, source=outcome, following=heal)
    position = resource.hp, resource.maximum, dict(resource.cursors)
    with pytest.raises(ValueError, match='checkpoint execution|native player healing'):
        resource.consume(source, after, enemies={})
    assert (resource.hp, resource.maximum, resource.cursors) == position


def test_executor_binds_byrdonis_actual_input_to_immutable_source_plan():
    resource, source, record, _, _, after = byrdonis_resource()
    plan = real_plan('00f1d9a252b1a7f6', target=650)
    session = CheckpointExecution(plan, build_sha256='test', target=plan.restart, recover=True)
    session.resources = resource
    session.record_input(125, 125, record['action'], record['before'], after)
    assert json.loads(resource.actual_input.source_json) == plan.row(125)
    assert json.loads(resource.actual_input.following_json) == plan.row(126)
    resource.consume(source, after, enemies={})
    assert resource.maximum == 73


@pytest.mark.parametrize('full,act2', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('fault', [None, 'proposal', 'joint_request', 'source_floor', 'extra_energy'])
def test_converter_byrdonis_actual_event_uses_owned_source_certificate(monkeypatch, full, act2, fault):
    from types import SimpleNamespace

    from autospire.replay.recovery.checkpoint_execution import HISTORIES
    _, source, record, outcome, heal, after = byrdonis_resource(full=full, act2=act2)
    before = record['before']
    captured = json.loads((ROOT / 'tests/fixtures/replay/checkpoint-execution-byrdonis-event.json').read_text())
    room, offer = captured['source_window'][:2]
    for event in (room, offer):
        event.update(act=heal['act'], floor=heal['floor'])
    row = deepcopy(after['replay_evidence']['player_hp_changes'][-1])
    for frame in (before, after):
        frame['autospire']['potions'] = []
        frame['player']['potions'] = []
        frame['autospire']['legal_actions'] = [action for action in frame['autospire']['legal_actions']
            if action['tokens'][0] not in {'use_potion', 'discard_potion'}]
        ev = frame['replay_evidence']
        for history in HISTORIES.values():
            ev[history] = []
        ev.update(creature_combat_ref=None, opening_rng=None, checkpoint=None,
                  turn_end_card_combat_ref=None, blocked_auto_combat_ref=None)
    row['cursor'] = 0
    after['replay_evidence']['player_hp_changes'] = [row]
    after['replay_evidence']['player_max_hp_changes'][0]['hp_cursor'] = 0
    after['replay_evidence']['player_heals'][0].update(hp_cursor=0, write_cursor=0)
    events = [dict(t='header', character='NECROBINDER', replay_version=6, seed='event', ascension=10),
              room, offer, outcome, heal, dict(t='replay_pause', act=heal['act'], floor=heal['floor'])]
    for i, event in enumerate(events):
        event['s'] = i
    if fault in {'proposal', 'joint_request'}:
        heal.update(d=999, hp=before['player']['hp'] + 999)
        if fault == 'joint_request':
            row.update(after=heal['hp'], delta=999)
            after['player'].update(hp=heal['hp'], max_hp=before['player']['max_hp'] + 999)
    elif fault == 'source_floor':
        for event in events[1:]:
            event['floor'] = 999
    elif fault == 'extra_energy':
        template = deepcopy(captured['after']['replay_evidence']['energy_changes'][-1])
        after['replay_evidence']['energy_changes'] = [
            dict(template, cursor=0, operation='gain_energy', requested='1', before=1, after=2, delta=1),
            dict(template, cursor=1, operation='lose_energy', requested='1', before=2, after=1, delta=-1)]
    plan = real_plan()
    session = CheckpointExecution(plan, build_sha256='test', target=plan.restart, recover=True)
    # Only the real EAT caller is isolated; capture/restore lineage tests above
    # retain the immutable real plan and execute its actual control boundaries.
    session.plan = SimpleNamespace(row=lambda i: deepcopy(events[i]),
                                   source_rows_json=tuple(json.dumps(row) for row in events))
    session.lineage_at_entry = lambda index: None
    session.prove_startup = lambda state: None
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

        def submit(self, command, **kwargs):
            commands.append(command)
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    result, samples = execution_segment._convert_segment(events, ROOT, start=CombatReplay(session) if session is not None else NewRun())
    assert commands == [record['action']], result
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert (session.resources.hp, session.resources.maximum) == (source['hp'], 73)
        assert session.resources.cursors['hp_cursor'] == 1 and session.resources.heal_callback is None
        assert json.loads(session.resources.actual_input.source_json) == events[3]
        assert json.loads(session.resources.actual_input.following_json) == events[4]
    else:
        assert result['error'] != 'validated reload boundary' and not samples, result
        if fault != 'extra_energy':
            assert session.resources.cursors['hp_cursor'] == 0 and session.resources.maximum == 66


def test_draw_duplicate_projection_preserves_selector_identity_without_guid_order():
    from autospire.replay.recovery.checkpoint_execution import sample_projection
    _, _, before, *_ = fixture()
    raw = deepcopy({k: v for k, v in before.items() if k != 'replay_evidence'})
    cards = raw['autospire']['cards']
    template = deepcopy(next(c for c in cards if c['zone'] == 'draw'))
    duplicates = [{**template, 'ref': 'draw-copy-a'}, {**template, 'ref': 'draw-copy-b'}]
    raw['autospire']['cards'] = [c for c in cards if c['zone'] != 'draw'] + duplicates
    raw['decision'] = raw['autospire']['state']['decision'] = 'card_select'
    raw['autospire']['legal_actions'] = []
    raw['autospire']['prompt'] = dict(kind='card_select', source='CARD.SEEK', min_select=1, max_select=1,
        candidates=[dict(ref=c['ref'], index=i) for i, c in enumerate(duplicates)])
    sample = dict(sequence=27, observation=raw, action=['select_cards', 'draw-copy-b', 'finish'])
    expected = sample_projection([sample], ascension=10)
    permuted = deepcopy(sample)
    permuted['observation']['autospire']['cards'][-2:] = list(reversed(duplicates))
    assert sample_projection([permuted], ascension=10) == expected
    changed = deepcopy(permuted)
    changed['action'][1] = 'draw-copy-a'
    assert sample_projection([changed], ascension=10) != expected
    changed = deepcopy(permuted)
    changed['observation']['autospire']['prompt']['candidates'][1]['index'] = 2
    assert sample_projection([changed], ascension=10) != expected
