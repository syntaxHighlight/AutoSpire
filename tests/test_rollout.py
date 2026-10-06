import copy
import json
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.observation import ObservationAdapter
from autospire.policy import PolicyConfig, PolicyModel
from autospire.rl_policy import ActorCritic
from autospire.rollout import CHARACTERS, GameSession, ProgressReward, RolloutCollector
from autospire.tensors import Vocabulary


def game_states():
    root = Path(__file__).parent / 'fixtures'
    before = json.loads((root / 'protocol/map.json').read_text())['before']
    terminal = json.loads((root / 'protocol/terminal.json').read_text())['state']
    return before, terminal


class FixtureEngine:
    def __init__(self, *, steps=2, fail_at=None):
        self.steps = steps
        self.fail_at = fail_at
        self.count = 0
        self.current = None
        self.closed = False

    def request(self, command):
        assert command['cmd'] == 'start_run'
        assert command['ascension'] == 0
        assert command['character'] in CHARACTERS
        self.current = copy.deepcopy(game_states()[0])
        self.current['context'].update(act=1, floor=0)
        return self.current

    def submit(self, prefix, *, revision):
        ActionSpace.from_response(self.current).command(prefix, revision=revision)
        self.count += 1
        if self.count == self.fail_at:
            raise RuntimeError('fixture engine crashed')
        self.current = copy.deepcopy(game_states()[self.count == self.steps])
        self.current['context'].update(act=1, floor=self.count)
        return self.current

    def close(self):
        self.closed = True


def game_actor():
    observations = [ObservationAdapter(game_build='24724944', ascension=0).encode(s)
                    for s in game_states()]
    return ActorCritic(PolicyModel(PolicyConfig(
        vocabulary=Vocabulary.from_observations(observations),
        dimension=16, encoder_layers=1, heads=2,
    )))


def test_progress_rewards_cross_acts_repeats_cap_and_terminal():
    def state(act, floor, victory=None):
        return {'context': {'act': act, 'floor': floor},
                'decision': 'map_select' if victory is None else 'game_over', 'victory': victory}
    reward = ProgressReward(0.01)
    reward.begin(state(1, 0))
    assert reward.advance(state(1, 10)) == pytest.approx(0.1)
    assert reward.advance(state(1, 10)) == 0
    assert reward.advance(state(2, 0)) == 0
    assert reward.advance(state(2, 5)) == pytest.approx(0.05)
    assert reward.advance(state(2, 20)) == pytest.approx(0.05)
    assert reward.advance(state(3, 1, True)) == 1
    assert reward.awarded == 0.2
    with pytest.raises(ValueError, match='terminated'):
        reward.advance(state(3, 1, True))


def test_collector_counts_complete_actions_and_keeps_game_across_rounds():
    actor = game_actor()
    engines = []
    def factory():
        engine = FixtureEngine()
        engines.append(engine)
        return engine
    session = GameSession(factory)
    collector = RolloutCollector(session, seed=42)
    first = collector.collect(actor, 1)
    assert len(first) == 1 and not first[0].terminated
    assert not collector.episodes
    second = collector.collect(actor, 10)
    assert len(second) == 10 and second[0].terminated
    assert second[0].next_value == 0
    assert [r.character for r in collector.episodes] == list(CHARACTERS)
    assert collector.next_episode == 6
    assert all(e.closed for e in engines[:-1])
    session.close()
