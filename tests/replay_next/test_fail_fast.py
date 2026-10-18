"""Execution faults cannot become source candidate searches or abandoned suffixes."""
import json
import queue
from types import SimpleNamespace

import pytest

from autospire.game.engine import ActionRejected, EngineClient, EngineError
from autospire.replay_next.candidates import BindingError, InvariantError, resolve_candidates
from autospire.replay_next.compilation.actions import SourceActions
from autospire.replay_next.scheduling import Fault, run_attempt


@pytest.mark.parametrize('details', [dict(error_kind='fault'), dict(stack_trace='original native stack')])
def test_native_fault_cannot_be_reclassified_by_rejection_flag(details):
    client = EngineClient.__new__(EngineClient)
    client.timeout = 1
    client._messages = queue.Queue()
    response = dict(type='error', message='native failure', replay_rejection=True, **details)
    client._messages.put(json.dumps(response))
    with pytest.raises(EngineError) as raised:
        client._receive()
    assert not isinstance(raised.value, ActionRejected)
    assert raised.value.response == response
    if 'stack_trace' in details:
        assert details['stack_trace'] in str(raised.value)
    compiler = SimpleNamespace(executor=SimpleNamespace(close=lambda: None), resume_index=0,
                               abandoned_resume=lambda error: None)
    def fail(index):
        raise raised.value
    compiler.run = fail
    assert isinstance(run_attempt(lambda: compiler).outcome, Fault)


@pytest.mark.parametrize('present,enabled,expected', [(True, False, set()), (False, True, {'potion'})])
def test_potion_capacity_is_not_an_initialization_conflict(present, enabled, expected):
    reward = dict(kind='potion', model_id='POTION.FIRE_POTION' if present else 'POTION.BLOCK_POTION',
                  enabled=enabled, index=0)
    session = SimpleNamespace(executor=SimpleNamespace(frame={'autospire': {'rewards': [reward]}}),
                              at={'index': 1}, plan={}, binding_choices={})
    with pytest.raises(BindingError) as raised:
        SourceActions(session).take_reward('potion', 'FIRE_POTION')
    assert raised.value.initialization_domains == expected


def test_duplicate_native_candidate_identity_is_an_invariant_fault():
    with pytest.raises(InvariantError):
        resolve_candidates([{'index': 0}, {'index': 0}], frame={}, at={'index': 1}, label='play', plan={})


def test_present_but_disabled_card_reward_does_not_search_initialization():
    frame = dict(autospire=dict(rewards=[dict(kind='card', enabled=False, ref='reward')]),
                 replay_evidence=dict(reward_offers=[dict(ref='reward', cards=[dict(kind='CARD.STRIKE', upgrade=0)])]))
    session = SimpleNamespace(executor=SimpleNamespace(frame=frame), at={'index': 1}, plan={},
                              binding_choices={}, alignment=SimpleNamespace(preparation=SimpleNamespace(
                                  reward_offer=lambda index: None)))
    with pytest.raises(BindingError) as raised:
        SourceActions(session).card_reward(1, {'id': 'STRIKE'})
    assert raised.value.initialization_domains == set()
