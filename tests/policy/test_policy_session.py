"""Online games preserve generated history without repeating Scene encoding."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError
from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy, TraceStep


def _step(name: str) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    state = raw['state'] if name == 'terminal' else raw['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(state)
    return TraceStep(observation, ActionSpace.from_response(state))


def _policy(steps: list[TraceStep]) -> SceneTracePolicy:
    torch.set_num_threads(2)
    torch.manual_seed(83)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation for step in steps]),
        dimension=16, heads=2, trace_heads=4, summary_tokens=2,
        scene_layers=2, trace_layers=2, scene_loops=2, trace_loops=2,
    )).eval()


def test_interleaved_sessions_match_full_generated_histories_and_encode_once() -> None:
    mapped, choice, terminal = (_step(name) for name in ('map', 'card-selection', 'terminal'))
    model = _policy([mapped, choice, terminal])
    sessions = [PolicySession(model), PolicySession(model)]
    histories: list[list[TraceStep]] = [[], []]
    for i, step in [(0, mapped), (1, choice), (0, choice), (1, mapped), (0, mapped), (1, choice)]:
        with torch.no_grad():
            memory = model.encode([[*histories[i], step]])
            expected = model.act(memory, [step.space], use_cache=False)[0]
        other_length = sessions[1 - i].history_length
        with patch.object(model.scene, 'forward_arrays', wraps=model.scene.forward_arrays) as encode:
            actual = sessions[i].act(step.observation, step.space)
        assert encode.call_count == 1
        assert actual == expected
        assert sessions[1 - i].history_length == other_length
        histories[i].append(replace(step, action=actual))
        inputs, _ = model._sequence_row(memory, 0, ())
        assert sessions[i].history_length == len(inputs) + 1
    assert sessions[0].act(terminal.observation, terminal.space) == ()
    with pytest.raises(ProtocolError, match='terminal policy session'):
        sessions[0].act(choice.observation, choice.space)


def test_failed_decision_rolls_back_map_and_action_history() -> None:
    choice, mapped = _step('card-selection'), _step('map')
    model = _policy([choice, mapped])
    session = PolicySession(model)
    action = session.act(choice.observation, choice.space)
    committed = session.history_length
    # Fail after appending some of the new decision, not merely at validation.
    original = model._action_input

    def fail(*args: object, **kwargs: object) -> Tensor:
        raise RuntimeError('decode failed')

    with patch.object(model, '_action_input', side_effect=fail):
        with pytest.raises(RuntimeError, match='decode failed'):
            session.act(mapped.observation, mapped.space)
    assert session.history_length == committed
    with torch.no_grad():
        memory = model.encode([[replace(choice, action=action), mapped]])
        expected = model.act(memory, [mapped.space], use_cache=False)[0]
    assert model._action_input == original
    assert session.act(mapped.observation, mapped.space) == expected
    # Weight changes invalidate every pre-existing session cache.
    with torch.no_grad():
        model.trace.norm.weight.add_(1)
    with pytest.raises(ProtocolError, match='stale Trace cache'):
        session.act(choice.observation, choice.space)


def test_session_rejects_training_mode() -> None:
    step = _step('card-selection')
    model = _policy([step]).train()
    with pytest.raises(ProtocolError, match='requires eval mode'):
        PolicySession(model).act(step.observation, step.space)


def test_session_trace_limit_includes_final_token_and_rolls_back_scene() -> None:
    step = _step('card-selection')
    space = ActionSpace('forced', {
        ('end_turn',): {'cmd': 'action', 'action': 'end_turn', 'args': {}},
    })
    config = _policy([step]).policy_config
    exact = PolicySession(SceneTracePolicy(replace(config, max_trace_tokens=2)).eval())
    assert exact.act(step.observation, space) == ('end_turn',)
    assert exact.history_length == 2
    limited = PolicySession(SceneTracePolicy(replace(config, max_trace_tokens=1)).eval())
    for _ in range(2):
        with pytest.raises(ProtocolError, match='trace resource limit'):
            limited.act(step.observation, space)
        assert limited.history_length == 0
        assert limited._map_version is None
