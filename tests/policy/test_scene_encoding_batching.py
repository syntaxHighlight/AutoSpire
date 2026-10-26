"""Batching invariants for teacher-action encoding."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.complete_action import CompleteAction
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceMemory, TraceStep, _Query


def _step() -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] /
                      'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def _model(step: TraceStep) -> SceneTracePolicy:
    torch.manual_seed(17)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2, scene_loops=1,
        trace_loops=1, trace_heads=2,
    ))


def _legacy_rowwise_sequence(model: SceneTracePolicy, memory: TraceMemory
                             ) -> tuple[Tensor, list[_Query]]:
    rows: list[Tensor] = []
    queries = []
    for batch in range(len(memory.trajectories)):
        components: list[Tensor] = []
        roles = []
        action_steps = []
        for timestep, step in enumerate(memory.trajectories[batch]):
            if step.space.terminal:
                continue
            assert step.action is not None
            complete = CompleteAction.from_tokens(step.action, step.space.structure)
            tokens = (complete.operation, *(item.reference for item in complete.references))
            components.append(torch.stack([
                model._action_input(memory, memory.scene_indices[batch][timestep], token, index)
                for index, token in enumerate(tokens)
            ]))
            roles.append(('operation', *(item.role for item in complete.references)))
            action_steps.append(timestep)
        encoded = model.action_encoder(components, roles) if components else memory.summaries.new_empty(
            (0, model.policy_config.trace_dimension))
        completed = dict(zip(action_steps, encoded.unbind(0), strict=True))
        row, requests = model._sequence_row(memory, batch, None, completed)
        rows.append(row)
        queries.extend(requests)
    inputs = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    padding = torch.arange(inputs.shape[1])[None] >= torch.tensor([len(row) for row in rows])[:, None]
    return model.trace(inputs, padding), queries


def _grads(model: SceneTracePolicy, value: Tensor) -> tuple[Tensor | None, ...]:
    return torch.autograd.grad(value.square().sum(), tuple(model.parameters()),
                               allow_unused=True, retain_graph=True)


def test_gdn2_policy_packs_directly_without_dense_input_padding() -> None:
    step = _step()
    model = SceneTracePolicy(replace(
        _model(step).policy_config, trace_backend='gdn2', gdn2_heads=2,
        gdn2_key_dimension=4, gdn2_value_dimension=4, gdn2_chunk_size=4))
    memory = model.encode([[step], [step, step, step]])
    with patch('policy.scene_trace._pad_rows', side_effect=AssertionError('dense Trace input')):
        actual, queries = model._sequence(memory, None)
    expected, expected_queries = _legacy_rowwise_sequence(model, memory)
    assert queries == expected_queries
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual_grads = _grads(model, actual)
    expected_grads = _grads(model, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        if actual_grad is None or expected_grad is None:
            assert actual_grad is expected_grad
        else:
            torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize('bf16', [False, True])
def test_sequence_batches_action_object_projection_and_encoder_across_trajectories(bf16: bool) -> None:
    step = _step()
    model = _model(step)
    memory = model.encode([[step, step], [step, step]])
    action_projection_calls: list[tuple[int, ...]] = []
    action_encoder_calls: list[tuple[int, ...]] = []
    projection_hook = model.action_head.objects.register_forward_hook(
        lambda _module, arguments, _output: action_projection_calls.append(tuple(arguments[0].shape)))
    encoder_hook = model.action_encoder.register_forward_hook(
        lambda _module, arguments, _output: action_encoder_calls.append(tuple(arguments[0][0].shape)))
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=bf16):
        actual, actual_queries = model._sequence(memory, None)
    projection_hook.remove()
    encoder_hook.remove()

    assert len(action_projection_calls) == 1
    assert len(action_encoder_calls) == 1
    expected_objects = sum(len(CompleteAction.from_tokens(step.action or (), step.space.structure).references)
                           for _ in range(2))
    assert action_projection_calls[0][0] == expected_objects

    with torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=bf16):
        expected, expected_queries = _legacy_rowwise_sequence(model, memory)
    assert actual_queries == expected_queries
    tolerance = 2e-2 if bf16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    actual_gradients = _grads(model, actual)
    expected_gradients = _grads(model, expected)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        assert (actual_gradient is None) == (expected_gradient is None)
        if actual_gradient is not None and expected_gradient is not None:
            gradient_tolerance = 5e-2 if bf16 else 2e-5
            torch.testing.assert_close(actual_gradient, expected_gradient,
                                       atol=gradient_tolerance, rtol=gradient_tolerance)
