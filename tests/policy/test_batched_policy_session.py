"""Public online batches preserve independent decisions, histories and draws."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from game.observation import ProtocolError
from policy.gdn2_trace import GDN2TraceBackbone
from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_crystal_policy import crystal_step, model_for
from tests.policy.test_policy_session import _policy, _step


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_batch_sampling_keeps_output_order_probability_and_history(
    precision: str, backend: str, device: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    mapped, choice = _step('map'), _step('card-selection')
    source = _policy([mapped, choice])
    model = SceneTracePolicy(replace(source.policy_config, trace_backend=backend)).to(device).eval()
    model.inference_precision = precision
    sessions = [PolicySession(model, seed=19), PolicySession(model, seed=23)]
    actions, log_probabilities = PolicySession.act_batch(
        sessions, [mapped.observation, choice.observation], [mapped.space, choice.space], sample=True)
    assert len(actions) == len(log_probabilities) == 2
    for action, space in zip(actions, (mapped.space, choice.space), strict=True):
        space.command(action, revision=space.revision)
    assert all(torch.isfinite(log_probabilities))
    assert all(session.history_length > 0 for session in sessions)
    assert isinstance(model.trace, GDN2TraceBackbone) is (backend == 'gdn2')

    for observation, space, action, observed in zip(
        (mapped.observation, choice.observation), (mapped.space, choice.space),
        actions, log_probabilities, strict=True,
    ):
        step = mapped if observation is mapped.observation else choice
        with torch.autocast(device, dtype=torch.bfloat16, enabled=precision == 'bf16'):
            memory = model.encode([[step]])
            recomputed = model.log_prob(memory, [action])[0]
        atol, rtol = ((0.04, 0.04) if precision == 'bf16' else (2e-5, 2e-4))
        torch.testing.assert_close(observed, recomputed, atol=atol, rtol=rtol)


def test_batch_reordering_does_not_reassign_session_random_streams() -> None:
    mapped, choice = _step('map'), _step('card-selection')
    model = _policy([mapped, choice])
    first = [PolicySession(model, seed=31), PolicySession(model, seed=47)]
    second = [PolicySession(model, seed=31), PolicySession(model, seed=47)]
    left, _ = PolicySession.act_batch(first, [mapped.observation, choice.observation],
                                      [mapped.space, choice.space], sample=True)
    right, _ = PolicySession.act_batch(second[::-1], [choice.observation, mapped.observation],
                                       [choice.space, mapped.space], sample=True)
    assert left == right[::-1]
    assert all(torch.equal(a.generator.get_state(), b.generator.get_state())
               for a, b in zip(first, second, strict=True))


def test_online_batch_accepts_different_committed_history_lengths() -> None:
    mapped, choice = _step('map'), _step('card-selection')
    model = _policy([mapped, choice])
    sessions = [PolicySession(model), PolicySession(model)]
    sessions[0].act(mapped.observation, mapped.space)
    before = [session.history_length for session in sessions]
    actions, _ = PolicySession.act_batch(sessions, [choice.observation, mapped.observation],
                                        [choice.space, mapped.space])
    assert len(actions) == 2
    assert sessions[0].history_length > before[0]
    assert sessions[1].history_length > before[1]


@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
def test_failed_batch_restores_every_cache_and_random_stream(error: type[BaseException]) -> None:
    mapped, choice = _step('map'), _step('card-selection')
    model = _policy([mapped, choice])
    sessions = [PolicySession(model, seed=17), PolicySession(model, seed=29)]
    random_states = [session.generator.get_state() for session in sessions]
    with patch.object(SceneTracePolicy, '_action_components_many', side_effect=error('fault')):
        with pytest.raises(error, match='fault'):
            PolicySession.act_batch(sessions, [mapped.observation, choice.observation],
                                    [mapped.space, choice.space], sample=True)
    assert [session.history_length for session in sessions] == [0, 0]
    assert all(session._cache is None and session._weight_signature is None
               for session in sessions)
    assert all(torch.equal(session.generator.get_state(), state)
               for session, state in zip(sessions, random_states, strict=True))


def test_forced_and_terminal_batch_rows_do_not_advance_random_state() -> None:
    choice, terminal = _step('card-selection'), _step('terminal')
    model = _policy([choice, terminal])
    forced = replace(choice.space, selection=None, commands={('end_turn',):
                     {'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    sessions = [PolicySession(model, seed=37), PolicySession(model, seed=41)]
    before = [session.generator.get_state() for session in sessions]
    actions, log_probabilities = PolicySession.act_batch(
        sessions, [choice.observation, terminal.observation], [forced, terminal.space], sample=True)
    assert actions == [('end_turn',), ()]
    assert log_probabilities.tolist() == [0.0, 0.0]
    assert all(torch.equal(session.generator.get_state(), state)
               for session, state in zip(sessions, before, strict=True))
    assert sessions[1]._terminal and sessions[1].history_length == 0


def test_crystal_rows_can_be_batched_and_recomputed() -> None:
    first, second = crystal_step(width=3, height=2), crystal_step(width=2, height=2)
    model = model_for(first)
    first = replace(first, space=replace(first.space, commands={
        key: value for key, value in first.space.commands.items() if key[0] == 'choose_option'}))
    second = replace(second, space=replace(second.space, commands={
        key: value for key, value in second.space.commands.items() if key[0] == 'choose_option'}))
    sessions = [PolicySession(model, seed=5), PolicySession(model, seed=7)]
    actions, log_probabilities = PolicySession.act_batch(
        sessions, [first.observation, second.observation], [first.space, second.space], sample=True)
    for action, space in zip(actions, [first.space, second.space], strict=True):
        assert action[0] == 'choose_option'
        space.command(action, revision=space.revision)
    for step, action, probability in zip((first, second), actions, log_probabilities, strict=True):
        memory = model.encode([[step]])
        torch.testing.assert_close(probability, model.log_prob(memory, [action])[0],
                                   atol=2e-5, rtol=2e-4)


def test_batch_validation_rejects_duplicate_session_without_mutation() -> None:
    mapped = _step('map')
    model = _policy([mapped])
    session = PolicySession(model)
    with pytest.raises(ProtocolError, match='once'):
        PolicySession.act_batch([session, session], [mapped.observation] * 2,
                                [mapped.space] * 2)
    assert session.history_length == 0


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_batch_uses_compiled_inference_targets_on_mps(precision: str) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    mapped, choice = _step('map'), _step('card-selection')
    model = _policy([mapped, choice]).to('mps').eval()
    model.inference_precision = precision
    model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    actions, log_probs = PolicySession.act_batch(
        [PolicySession(model, seed=13), PolicySession(model, seed=17)],
        [mapped.observation, choice.observation], [mapped.space, choice.space], sample=True)
    assert len(actions) == len(log_probs) == 2
    assert model.scene._compiled_inference is not None
    assert model.action_encoder._compiled_inference_stack is not None
    assert model.action_head._inference_score is not None
    assert torch.isfinite(log_probs).all()
