"""Recorder OnSkipped receipts map to the native reward-set operation."""

from types import SimpleNamespace

import pytest

from replay.compilation.actions import SourceActions
from replay.compilation.alignment import SourceAlignment
from replay.compilation.budget import Budget
from replay.compilation.candidates import CompilationError


def session(*, individual=False):
    logs = [dict(t='decision', decision_id=i, decision_type='card_reward', options=[
        dict(option_id=name, option_kind='card', option_index=0)]) for i, name in ((1, 'A'), (2, 'B'))]
    logs += [dict(t='outcome', decision_id=2, decision_type='card_reward', outcome='skip'),
             dict(t='outcome', decision_id=0, outcome='skip')]
    logs = [dict(row, act=1, floor=4) for row in logs]
    rewards = [dict(ref=name, kind='card', enabled=True, index=i) for i, name in enumerate(('A', 'B'))]
    legal = [dict(tokens=['leave_rewards'], parameters=[],
                  command=dict(cmd='action', action='leave_rewards', args={}))]
    if individual:
        legal += [dict(tokens=['skip_reward', r['ref']],
            parameters=[dict(role='reward', ref=r['ref'])], command=dict(
            cmd='action', action='skip_reward', args=dict(reward_index=r['index']))) for r in rewards]
    frame = dict(decision='reward_screen', autospire=dict(schema='autospire-observation-v1',
                 action_ir_schema='autospire-action-ir-v1',
                 revision='test', cards=[], potions=[], enemies=[], rewards=rewards, legal_actions=legal),
                 replay_evidence=dict(reward_offers=[dict(ref=n, cards=[dict(kind='CARD.'+n, upgrade=0)])
                                                     for n in ('A', 'B')]))
    calls = []
    result = SimpleNamespace(logs=logs, executor=SimpleNamespace(frame=frame),
        alignment=SourceAlignment(logs), consumed=set(), at=dict(index=2), plan={}, budget=Budget(), choices=[], binding_choices={},
        action=lambda name, **args: calls.append((name, args)))
    return result, calls


def test_native_reward_set_skips_all_cards_once_without_assigning_orphan_identity():
    state, calls = session()
    SourceActions(state).skip_rewards(2)
    assert calls == [('leave_rewards', {})]
    assert state.consumed == {2, 3}


def test_ordinary_rewards_preserve_individual_skipping():
    state, calls = session(individual=True)
    SourceActions(state).skip_rewards(2)
    assert calls == [('skip_reward', dict(reward_index=0))]
    assert state.consumed == {2}


def mixed_rewards(*, individual=False):
    state, calls = session(individual=individual)
    state.logs[2:2] = [dict(t='decision', decision_id=3, decision_type='relic_reward', options=[
        dict(option_id='TUNGSTEN_ROD', option_kind='relic', option_index=0)]),
        dict(t='outcome', decision_id=3, decision_type='relic_reward', outcome='skip')]
    state.logs = [dict(row, act=1, floor=4) for row in state.logs]
    state.alignment = SourceAlignment(state.logs)
    state.executor.frame['autospire']['rewards'].append(dict(
        ref='relic', index=2, kind='relic', model_id='RELIC.TUNGSTEN_ROD', enabled=True))
    if individual:
        state.executor.frame['autospire']['legal_actions'].append(dict(
            tokens=['skip_reward', 'relic'], parameters=[dict(role='reward', ref='relic')],
            command=dict(cmd='action', action='skip_reward',
                                                       args=dict(reward_index=2))))
    return state, calls


def test_native_set_matches_relic_and_card_skips_before_leaving_once():
    state, calls = mixed_rewards()
    SourceActions(state).skip_rewards(3)
    assert calls == [('leave_rewards', {})]
    assert state.consumed == {3, 4, 5}


def test_ordinary_relic_skip_preserves_other_rewards():
    state, calls = mixed_rewards(individual=True)
    SourceActions(state).skip_rewards(3)
    assert calls == [('skip_reward', dict(reward_index=2))]
    assert state.consumed == {3}


@pytest.mark.parametrize('individual', [True])
def test_relic_skip_cannot_discard_a_different_native_relic(individual):
    state, calls = mixed_rewards(individual=individual)
    state.logs[2]['options'][0]['option_id'] = 'OTHER'
    with pytest.raises(CompilationError):
        SourceActions(state).skip_rewards(3)
    assert not calls
    assert not state.consumed


@pytest.mark.parametrize('conflict', ['missing_receipt', 'another_room', 'wrong_offer'])
def test_whole_set_skip_does_not_validate_unused_offers(conflict):
    state, calls = session()
    if conflict == 'missing_receipt':
        state.logs.pop()
    elif conflict == 'another_room':
        state.logs[-1]['floor'] += 1
    else:
        state.logs[1]['options'][0]['option_id'] = 'WRONG'
    SourceActions(state).skip_rewards(2)
    assert calls == [('leave_rewards', {})]
