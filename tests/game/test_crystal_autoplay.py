import copy
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from autospire.game.crystal_controller import is_crystal_decision
from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError
from autospire.training.rl.rollout import (
    EpisodeActionLimit,
    EpisodeResult,
    GameSession,
    ParallelCollector,
)
from tests.training.rl.test_crystal_controller import grid_state
from tests.training.rl.test_rest_guard import SequenceEngine
from tests.training.rl.test_rollout import game_actor, game_states


def grid(remaining=3):
    # Preserve a real visible inventory, but deliberately offer 242 choices unknown
    # to the old policy vocabulary. A policy encode here would overflow its inputs.
    base = copy.deepcopy(game_states()[0])
    hidden = {(x, y) for y in range(11) for x in range(11)
              if y >= 3 - remaining}
    source = grid_state(remaining=remaining, hidden=hidden)
    base['decision'] = 'event_choice'
    base['context']['room_type'] = 'Event'
    base['autospire']['choices'] = source['autospire']['choices']
    base['autospire']['legal_actions'] = source['autospire']['legal_actions']
    base['autospire']['revision'] = str(remaining)
    return base


def make_session(sequence, **kwargs):
    engine = SequenceEngine(sequence)
    session = GameSession(lambda: engine, crystal_controller='visible-v1', **kwargs)
    original_encode = session.adapter.encode

    def encode(state):
        assert not is_crystal_decision(state), 'grid reached model encoding'
        return original_encode(state)

    session.adapter.encode = encode
    return session, engine


def apply_first(session):
    observation, space = session.prepare()
    action = next(iter(space.commands))
    return session.apply(observation, space, action, -0.1, 0.2)


def test_controller_actions_are_one_policy_transition_and_old_model_tail_is_valid():
    initial, terminal = game_states()
    engine = SequenceEngine([initial, grid(3), grid(2), grid(1), initial, terminal])
    collector = ParallelCollector(lambda: engine, num_envs=1, seed=42,
                                  crystal_controller='visible-v1')
    try:
        rows = collector.collect(game_actor(), 1)
        assert len(rows) == 1 and not rows[0].terminated
        assert rows[0].truncated  # Bootstrap of ordinary next map state succeeded.
        session = collector.sessions[0]
        assert len(session.actions) == 4
        assert collector.action_counts() == (4, 4)
        assert session.crystal_sessions == 1 and session.crystal_actions == 3
        run = session.crystal_runs[0]
        assert run['complete'] and run['grid_complete']
        assert [c['observed_new_cells'] for c in run['choices']] == [11, 11, None]
        assert all(c['received'] for c in run['choices'])
        assert run['native_result']['measurement'] == 'net_visible_inventory_delta'
        assert run['native_result']['gold_delta'] == 0
    finally:
        collector.close()


def test_grid_at_start_is_drained_before_first_encode_and_counts_all_actions():
    initial, _ = game_states()
    session, engine = make_session([grid(3), grid(2), grid(1), initial])
    session.start('Defect', 'fixture')
    assert engine.submitted == 3 and session.crystal_actions == 3
    assert not is_crystal_decision(session.state)
    session.prepare()
    assert engine.submitted == 3


def test_rewards_stay_with_model_and_summary_tracks_held_inventory_only():
    initial, terminal = game_states()
    reward = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-rewards.json').read_text())[
        'steps'][0]['before']
    reward = copy.deepcopy(reward)
    reward['context'] = copy.deepcopy(grid()['context'])
    # Offered card rewards must not be counted as acquired cards.
    reward['player'] = copy.deepcopy(initial['player'])
    reward['autospire']['cards'] = copy.deepcopy(initial['autospire']['cards'])
    reward['autospire']['relics'] = copy.deepcopy(initial['autospire']['relics'])
    reward['autospire']['potions'] = []
    reward['autospire']['legal_actions'] = [a for a in reward['autospire']['legal_actions']
                                           if a['tokens'][0] in
                                           {'take_reward', 'skip_reward', 'leave_rewards'}]
    after = copy.deepcopy(reward)
    after['player']['gold'] += 30
    after['autospire']['cards'].append({**initial['autospire']['cards'][0],
                                     'ref': 'new-card', 'kind': 'CARD.NEW', 'upgrade': 1})
    # Map completes collection and retains those real held inventory changes.
    final = copy.deepcopy(initial)
    final['player'] = copy.deepcopy(after['player'])
    final['autospire']['cards'] = copy.deepcopy(after['autospire']['cards'])
    session, engine = make_session([initial, grid(3), grid(2), grid(1), reward, after,
                                   final, terminal])
    session.start('Defect', 'fixture')
    apply_first(session)
    assert session.state['decision'] == 'reward_screen'
    assert engine.submitted == 4
    summary = session.crystal_runs[0]['native_result']
    assert summary['cards_added'] == 0 and not session.crystal_runs[0]['complete']
    apply_first(session)
    assert engine.submitted == 5
    summary = session.crystal_runs[0]['native_result']
    assert summary['gold_delta'] == 30 and summary['cards_added'] == 1
    assert summary['cards_delta'] == [{'kind': 'CARD.NEW', 'upgrade': 1, 'delta': 1}]
    apply_first(session)
    assert session.crystal_runs[0]['complete']
    assert summary == session.crystal_runs[0]['native_result']
    apply_first(session)
    result = session.result()
    assert result.crystal_actions == 3 and result.crystal_sessions == 1
    session.crystal_runs[0]['choices'].clear()
    assert len(result.crystal_runs[0]['choices']) == 3  # Result is a stable snapshot.


@pytest.mark.parametrize('sequence,match', [
    ([grid(3), grid(3)], 'did not decrement'),
    ([grid(3), grid(1)], 'did not decrement'),
    ([grid(3), game_states()[0]], 'before budget exhausted'),
    ([grid(1), grid(1)], 'failed to exit'),
])
def test_bad_engine_budget_or_exit_is_bounded_and_diagnostic_retained(sequence, match):
    initial, _ = game_states()
    session, engine = make_session([initial, *sequence])
    session.start('Defect', 'fixture')
    with pytest.raises(ProtocolError, match=match):
        apply_first(session)
    assert engine.submitted == 2
    assert len(session.diagnostic()['crystal_runs'][0]['choices']) == 1


def test_underlying_action_limit_is_enforced_and_does_not_submit_over_budget():
    initial, _ = game_states()
    session, engine = make_session([initial, grid(3), grid(2), grid(1), initial], max_actions=2)
    session.start('Defect', 'fixture')
    with pytest.raises(EpisodeActionLimit, match='action limit'):
        apply_first(session)
    assert len(session.actions) == engine.submitted == 2
    assert session.crystal_actions == 1
    trace = session.diagnostic()['crystal_runs'][0]['choices']
    assert len(trace) == 2 and trace[-1]['received'] is False
    assert session.crystal_runs[0]['complete'] is False
    assert session.crystal_runs[0]['grid_complete'] is False
    assert session.submitted_actions == session.received_actions == 2


def test_engine_error_remains_visible_and_partial_trace_survives():
    initial, _ = game_states()
    session, engine = make_session([initial, grid(3)])
    original_submit = engine.submit

    def fail_on_grid(action, *, revision):
        if is_crystal_decision(engine.current):
            raise RuntimeError('native failed')
        return original_submit(action, revision=revision)

    engine.submit = fail_on_grid
    session.start('Defect', 'fixture')
    with pytest.raises(RuntimeError, match='native failed'):
        apply_first(session)
    assert session.submitted_actions == 2 and session.received_actions == 1
    assert session.last_action[0] == 'choose_option'
    assert session.diagnostic()['crystal_runs'][0]['choices'][0]['received'] is False


def test_old_results_are_readable_new_logs_serializable_and_reset_per_episode():
    old = {'character': 'Defect', 'seed': 'old', 'victory': False, 'floors': 1,
           'act': 1, 'floor': 1, 'actions': 2, 'reward': 0.005}
    result = EpisodeResult(**old)
    assert result.crystal_sessions == 0 and result.crystal_runs == []
    assert EpisodeResult(**json.loads(json.dumps(asdict(result)))) == result
    initial, _ = game_states()
    session, _ = make_session([initial, grid(3), grid(2), grid(1), initial, initial])
    session.start('Defect', 'one')
    apply_first(session)
    json.dumps(session.diagnostic())
    session.start('Defect', 'two')
    assert session.crystal_sessions == session.crystal_actions == 0
    assert session.crystal_runs == [] and session.actions == []


def test_controller_parameter_validated_and_disabled_keeps_original_behavior():
    with pytest.raises(ValueError, match='crystal controller'):
        GameSession(lambda: None, crystal_controller='unknown')
    initial, _ = game_states()
    engine = SequenceEngine([initial, initial])
    session = GameSession(lambda: engine)
    session.start('Defect', 'fixture')
    apply_first(session)
    assert session.crystal_sessions == session.crystal_actions == 0
    assert len(session.actions) == 1


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')
@pytest.mark.parametrize('branch,budget', [('UNCOVER_FUTURE', 3), ('PAYMENT_PLAN', 6)])
def test_native_session_drains_grid_and_leaves_rewards_to_model(branch, budget):
    session = GameSession(lambda: EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']),
                                               allow_debug=True),
                          crystal_controller='visible-v1')
    original_encode = session.adapter.encode
    encoded_decisions = []

    def encode(state):
        assert not is_crystal_decision(state)
        observation = original_encode(state)
        assert len(observation.entities) < 512
        encoded_decisions.append(state['decision'])
        return observation

    session.adapter.encode = encode
    try:
        session.start('Defect', 'crystal-cards')
        session.client.request({'cmd': 'set_player', 'gold': 1000})
        session.state = session.client.request({'cmd': 'enter_room', 'type': 'event',
                                               'event': 'CRYSTAL_SPHERE'})
        observation, space = session.prepare()
        option = next(c for c in session.state['autospire']['choices']
                      if c['kind'].endswith('.' + branch))
        row = session.apply(observation, space, ('choose_option', option['ref']), 0, 0)
        assert not row.terminated and session.crystal_actions == budget
        assert len(session.actions) == budget + 1
        assert session.state['decision'] in {'reward_screen', 'event_choice'}
        # Explicit model-side selections; the controller never submits these.
        for _ in range(40):
            if session.state['decision'] == 'map_select':
                break
            observation, space = session.prepare()
            preferred = ('select_card_reward', 'take_reward', 'leave_rewards',
                         'choose_option', 'leave_room')
            action = next(a for name in preferred for a in space.commands if a[0] == name)
            session.apply(observation, space, action, 0, 0)
        assert session.state['decision'] == 'map_select'
        assert session.crystal_runs[0]['complete']
        assert session.crystal_actions == budget and session.crystal_sessions == 1
        assert 'card_reward' in encoded_decisions or 'reward_screen' in encoded_decisions
    finally:
        session.close()
