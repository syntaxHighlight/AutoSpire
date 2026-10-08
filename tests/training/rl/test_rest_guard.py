import copy
import json
import os
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter
from autospire.game.wire import ProtocolError
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.rollout import GameSession, ParallelCollector


def states():
    root = Path(__file__).parents[2] / 'fixtures'
    step = json.loads((root / 'protocol/noncombat.json').read_text())['steps'][1]
    rest, selection = copy.deepcopy(step['before']), copy.deepcopy(step['after'])
    selection['autospire']['prompt']['cancelable'] = True
    terminal = json.loads((root / 'protocol/terminal.json').read_text())['state']
    return rest, selection, terminal


def new_references(state):
    references = {}

    def visit(value):
        if isinstance(value, dict):
            if 'ref' in value:
                references[value['ref']] = 'new-' + value['ref']
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    def replace(value):
        if isinstance(value, dict):
            return {key: replace(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child) for child in value]
        return references.get(value, value) if isinstance(value, str) else value

    visit(state)
    result = replace(state)
    result['autospire']['revision'] = 'new-revision'
    return result


class SequenceEngine:
    def __init__(self, sequence):
        self.sequence = copy.deepcopy(sequence)
        self.current = None
        self.submitted = 0

    def request(self, command):
        self.current = self.sequence.pop(0)
        return self.current

    def submit(self, action, *, revision):
        ActionSpace.from_response(self.current).command(action, revision=revision)
        self.submitted += 1
        self.current = self.sequence.pop(0)
        return self.current

    def close(self):
        pass


def choose(session, kind):
    observation, space = session.prepare()
    if kind == 'cancel':
        action = ('select_cards', 'finish')
    else:
        choice = next(c for c in session.state['autospire']['choices'] if c['kind'] == kind)
        action = ('choose_option', choice['ref'])
    return session.apply(observation, space, action, 0, 0)


def session_for(sequence, **kwargs):
    engine = SequenceEngine(sequence)
    session = GameSession(lambda: engine, rest_site_guard=True, **kwargs)
    session.start('Ironclad', 'fixture')
    return session, engine


def test_cancel_smith_blocks_reentry_despite_new_references_without_mutating_state():
    rest, selection, terminal = states()
    returned = new_references(rest)
    session, engine = session_for([rest, selection, returned, terminal])
    choose(session, 'SMITH')
    assert session.prepare()[1].selection.cancelable
    choose(session, 'cancel')
    raw = copy.deepcopy(session.state)
    observation, space = session.prepare()
    assert len(space.commands) == 1
    assert session.smith_cancellations == 1
    assert session.smith_reentry_blocks == 0  # Count executed decisions, not repeated reads.
    assert session.prepare()[1] == space
    smith = next(c for c in raw['autospire']['choices'] if c['kind'] == 'SMITH')
    with pytest.raises(ProtocolError, match='illegal action prefix'):
        session.apply(observation, space, ('choose_option', smith['ref']), 0, 0)
    assert engine.submitted == 2
    assert session.state == raw
    row = choose(session, 'HEAL')
    assert row.space == space
    result = session.result()
    assert result.smith_cancellations == 1
    assert result.smith_reentry_blocks == 1


@pytest.mark.parametrize('change', ['hp', 'deck', 'floor', 'choice'])
def test_material_state_change_restores_smith(change):
    rest, selection, _ = states()
    session, _ = session_for([rest, selection, rest])
    choose(session, 'SMITH')
    choose(session, 'cancel')
    assert len(session.prepare()[1].commands) == 1
    if change == 'hp':
        session.state['player']['hp'] -= 1
    elif change == 'deck':
        session.state['autospire']['cards'][0]['upgrade'] += 1
    elif change == 'floor':
        session.state['context']['floor'] += 1
    else:
        session.state['autospire']['choices'][0]['stats']['heal'] = '25'
    assert len(session.prepare()[1].commands) == 2


def test_changed_state_after_cancel_is_not_blocked():
    rest, selection, _ = states()
    changed = copy.deepcopy(rest)
    changed['player']['hp'] -= 1
    session, _ = session_for([rest, selection, changed])
    choose(session, 'SMITH')
    choose(session, 'cancel')
    assert session.smith_cancellations == 1
    assert len(session.prepare()[1].commands) == 2


def test_unrelated_cancel_and_successful_upgrade_do_not_block():
    rest, selection, terminal = states()
    session, _ = session_for([selection, rest])
    choose(session, 'cancel')
    assert len(session.prepare()[1].commands) == 2
    assert session.smith_cancellations == 0
    session, _ = session_for([rest, selection, terminal])
    choose(session, 'SMITH')
    observation, space = session.prepare()
    card = next(iter(space.selection.candidates))
    session.apply(observation, space, ('select_cards', card, 'finish'), 0, 0)
    assert session.result().smith_cancellations == 0


def test_no_alternative_fails_explicitly_and_disabled_guard_preserves_actions():
    rest, selection, _ = states()
    rest['autospire']['choices'] = [c for c in rest['autospire']['choices']
                                   if c['kind'] == 'SMITH']
    rest['autospire']['legal_actions'] = [a for a in rest['autospire']['legal_actions']
                                         if a['command']['args']['option_index'] == 1]
    session, _ = session_for([rest, selection, rest])
    choose(session, 'SMITH')
    choose(session, 'cancel')
    with pytest.raises(ProtocolError, match='no alternative'):
        session.prepare()
    session.rest_site_guard = False
    assert len(session.prepare()[1].commands) == 1


def test_transition_preserves_filtered_probability_for_ppo():
    rest, selection, terminal = states()
    session, _ = session_for([rest, selection, rest, terminal])
    choose(session, 'SMITH')
    choose(session, 'cancel')
    observation, filtered = session.prepare()
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    vocabulary = Vocabulary.from_observations([adapter.encode(s) for s in states()])
    torch.set_num_threads(2)
    actor = ActorCritic(PolicyModel(PolicyConfig(
        vocabulary=vocabulary, dimension=16, encoder_layers=1, decoder_layers=1, heads=2,
    )))
    action, sampled, value = actor.sample(observation, filtered)
    original = ActionSpace.from_response(session.state)
    row = session.apply(observation, filtered, action, sampled, value)
    logp, _, _ = actor.evaluate_actions([row.observation], [row.space], [row.action])
    raw_logp, _, _ = actor.evaluate_actions([row.observation], [original], [row.action])
    assert sampled == pytest.approx(0)
    assert logp.item() == pytest.approx(sampled)
    assert raw_logp.item() < 0


def test_disabled_guard_counts_cancellations_without_blocking_reentry():
    rest, selection, terminal = states()
    engine = SequenceEngine([rest, selection, rest, selection, rest, terminal])
    session = GameSession(lambda: engine, rest_site_guard=False)
    session.start('Ironclad', 'unguarded')
    for _ in range(2):
        choose(session, 'SMITH')
        choose(session, 'cancel')
        assert len(session.prepare()[1].commands) == 2
    choose(session, 'HEAL')
    assert session.result().smith_cancellations == 2
    assert session.result().smith_reentry_blocks == 0
    assert session.diagnostic()['smith_cancellations'] == 2


def test_guard_resets_on_new_game_and_parallel_collector_passes_setting():
    rest, selection, terminal = states()
    session, _ = session_for([rest, selection, rest])
    choose(session, 'SMITH')
    choose(session, 'cancel')
    session.factory = lambda: SequenceEngine([rest])
    session.start('Silent', 'next')
    assert len(session.prepare()[1].commands) == 2
    assert session.smith_cancellations == 0
    collector = ParallelCollector(lambda: SequenceEngine([rest, terminal]), num_envs=2, seed=1,
                                  rest_site_guard=True)
    assert all(s.rest_site_guard for s in collector.sessions)
    collector.close()


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')
def test_real_engine_cancel_then_rest_is_guarded():
    engine = EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True)
    session = GameSession(lambda: engine, rest_site_guard=True)
    try:
        session.start('Ironclad', 'smith-guard')
        engine.request({'cmd': 'set_player', 'hp': 20, 'deck': ['STRIKE_IRONCLAD']})
        session.state = engine.request({'cmd': 'enter_room', 'type': 'rest'})
        choose(session, 'SMITH')
        choose(session, 'cancel')
        observation, space = session.prepare()
        assert len(space.commands) == 1
        choose(session, 'HEAL')
        assert session.state['player']['hp'] == 44
        assert session.smith_cancellations == session.smith_reentry_blocks == 1
    finally:
        session.close()
