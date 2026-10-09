"""Parent reward choices must respect all known acquisition metadata."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay.execution.rewards import RewardsExecution
from autospire.replay.recovery.input_search import SearchAttempt, activate


def reward_run(offers):
    fixture = Path(__file__).parents[2] / 'fixtures/protocol/card-rewards.json'
    state = deepcopy(json.loads(fixture.read_text())['steps'][0]['before'])
    template = next(reward for reward in state['autospire']['rewards'] if reward['kind'] == 'card')
    rewards = [dict(template, ref=f'reward-{index}', index=index) for index in range(2)]
    state['autospire']['rewards'] = rewards
    state['autospire']['legal_actions'] = [dict(
        tokens=['take_reward', reward['ref']],
        command=dict(cmd='action', action='take_reward', args={'reward_index': reward['index']}),
    ) for reward in rewards]
    state['replay_evidence'] = {} if offers is None else {'reward_offers': [
        dict(ref=reward['ref'], cards=cards) for reward, cards in zip(rewards, offers)
    ]}
    row = dict(t='acquire', s=0, id='BASH', up=1, option_index=0, source='reward')

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    return SimpleNamespace(
        state=state, e=row, logs=[row], index=0, seq=0, check=check, checks=Counter(),
        reward_offer_history=[], current_room=None, selection_offers={},
        consumed_reward_instances=set(), reward_instance_epoch=0,
        bind_event_card_reward=lambda *args: False,
    )


@pytest.mark.parametrize('wrong', [
    [dict(kind='CARD.STRIKE', upgrade=1)],
    [dict(kind='CARD.BASH', upgrade=0)],
    [dict(kind='CARD.STRIKE', upgrade=1), dict(kind='CARD.BASH', upgrade=1)],
])
def test_parent_reward_is_filtered_by_acquired_kind_upgrade_and_position(wrong):
    run = reward_run([wrong, [dict(kind='CARD.BASH', upgrade=1)]])
    attempt = SearchAttempt()
    with activate(attempt):
        command = next(RewardsExecution.input_card_reward(run))
    assert command.prefix == ('take_reward', 'reward-1')
    assert attempt.request is None


def test_multiple_parent_rewards_without_offer_evidence_are_not_searchable():
    run = reward_run(None)
    attempt = SearchAttempt()
    with activate(attempt), pytest.raises(ValueError, match='lacks native offer identity'):
        next(RewardsExecution.input_card_reward(run))
    assert attempt.request is None


def test_unique_parent_reward_without_offer_evidence_preserves_direct_replay():
    run = reward_run(None)
    run.state['autospire']['legal_actions'].pop()
    assert next(RewardsExecution.input_card_reward(run)).prefix == ('take_reward', 'reward-0')


def test_explicit_reward_position_does_not_override_acquisition_metadata():
    run = reward_run([
        [dict(kind='CARD.BASH', upgrade=0)], [dict(kind='CARD.BASH', upgrade=1)],
    ])
    run.e['reward_index'] = 0
    attempt = SearchAttempt()
    with activate(attempt), pytest.raises(ValueError, match='card reward offer mismatch'):
        next(RewardsExecution.input_card_reward(run))
    assert attempt.request is None
