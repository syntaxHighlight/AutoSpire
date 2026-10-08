import copy
import json
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.rollout import (
    CHARACTERS,
    EpisodeActionLimit,
    GameSession,
    ParallelCollector,
    ProgressReward,
    RolloutCollector,
)


def game_states():
    root = Path(__file__).parents[2] / 'fixtures'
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


@pytest.mark.parametrize('steps,truncated', [(100, True), (1, False)])
def test_session_finishes_budget_or_terminal_preserves_diagnostic_and_resets(steps, truncated):
    engines = []
    def factory():
        engine = FixtureEngine(steps=steps)
        engines.append(engine)
        return engine
    session = GameSession(factory, max_actions=1)
    session.start('Ironclad', 'first')
    assert session.active and session.finish(truncate_at_limit=True) is None
    session.step(game_actor())
    if truncated:
        assert session.finish() is None  # Training still rejects an unfinished game.
        with pytest.raises(EpisodeActionLimit):
            session.prepare()
    result = session.finish(truncate_at_limit=True)
    assert result.truncated is truncated
    assert engines[0].closed and not session.active
    assert session.diagnostic()['last_response'] is not None
    assert session.result() == result == session.finish(truncate_at_limit=True)
    assert session.progress_snapshot()['truncated'] is truncated
    session.start('Silent', 'second')
    assert session.active and session.actions == []
    assert session.progress_snapshot()['truncated'] is False
    session.close()


def test_truncated_crystal_result_is_detached_and_keeps_partial_progress():
    from tests.game.test_crystal_autoplay import grid
    from tests.training.rl.test_rest_guard import SequenceEngine

    initial, _ = game_states()
    initial['context'].update(act=1, floor=0)
    first_grid, second_grid = grid(3), grid(2)
    first_grid['context'].update(act=1, floor=1)
    second_grid['context'].update(act=1, floor=2)
    session = GameSession(lambda: SequenceEngine([initial, first_grid, second_grid]),
                          max_actions=2, crystal_controller='visible-v1')
    session.start('Defect', 'partial')
    with pytest.raises(EpisodeActionLimit):
        session.step(game_actor())
    result = session.finish(truncate_at_limit=True)
    assert result.floors == result.floor == 2
    assert result.reward == pytest.approx(0.01)
    assert result.crystal_sessions == result.crystal_actions == 1
    session.crystal_runs[0]['choices'].clear()
    assert len(result.crystal_runs[0]['choices']) == 2
    result.crystal_runs[0]['choices'].clear()
    assert len(session.result().crystal_runs[0]['choices']) == 2


def test_live_collector_snapshots_are_detached_and_do_not_change_sampling():
    actor = game_actor()
    rng = torch.get_rng_state()
    snapshots = []
    collectors = [ParallelCollector(FixtureEngine, num_envs=2, seed=7) for _ in range(2)]
    try:
        without = collectors[0].collect(actor, 5)
        torch.set_rng_state(rng)
        with_monitor = collectors[1].collect(actor, 5, progress_callback=snapshots.append)
        assert [(r.action, r.value, r.next_value) for r in without] == [
            (r.action, r.value, r.next_value) for r in with_monitor]
        assert [row['actions'] for row in snapshots] == [0, 2, 4, 4, 5]
        assert all(row['total_actions'] == 5 for row in snapshots)
        assert snapshots[-1]['completed_games'] == 2
        assert snapshots[1]['sessions'][0]['actions'] == 1
        assert snapshots[-1]['sessions'][0]['actions'] == 1
        assert snapshots[1]['sessions'][0]['seed'] != snapshots[-1]['sessions'][0]['seed']
        snapshots[-1]['sessions'][0]['seed'] = 'mutated'
        snapshots[-1]['episodes'][0]['floors'] = -1
        assert collectors[1].sessions[0].seed != 'mutated'
        assert collectors[1].episodes[0].floors == 2
        assert all('crystal_runs' not in episode for row in snapshots
                   for episode in row['episodes'])
    finally:
        for collector in collectors:
            collector.close()
