"""Cached decoding must match full prefixes and keep teacher history isolated."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace, CardSelection
from autospire.game.observation import Entity, ObservationAdapter, ProtocolError, Relation, integer
from autospire.policy.contracts import SYMBOLS, ActionScores
from autospire.policy.scene_trace import (
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _Query,
)
from autospire.policy.trace_backbone import TraceCache


def _step(name: str = 'card-selection') -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    state = raw['state'] if name == 'terminal' else raw['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(state)
    return TraceStep(observation, ActionSpace.from_response(state),
                     None if name == 'terminal' else tuple(raw['action']))


def _attached(step: TraceStep) -> TraceStep:
    power = Entity('cache-power', 'power',
                   {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                   {'amount': integer(1)})
    attribute = Entity('cache-attribute', 'attribute', {'kind': 'strength', 'source': 'instance'},
                       {'amount': integer(2)})
    observation = replace(
        step.observation, entities=(*step.observation.entities, power, attribute),
        relations=(*step.observation.relations, Relation(power.ref, 'effect_of', 'player'),
                   Relation(attribute.ref, 'attribute_of', power.ref)),
    )
    space = ActionSpace('nested', {}, CardSelection({power.ref: 0, attribute.ref: 1}, 0, 1))
    return TraceStep(observation, space, ('select_cards', attribute.ref, 'finish'))


def _forced(step: TraceStep) -> TraceStep:
    assert step.space.selection is not None
    ref = next(iter(step.space.selection.candidates))
    space = ActionSpace('forced', {}, CardSelection({ref: 0}, 1, 1))
    return replace(step, space=space, action=('select_cards', ref, 'finish'))


def _policy(trajectories: Sequence[Sequence[TraceStep]], *, loops: int = 1,
            max_trace_tokens: int = 512, max_action_tokens: int = 32) -> SceneTracePolicy:
    torch.manual_seed(31)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([s.observation for t in trajectories for s in t]),
        dimension=16, heads=2, scene_layers=1, trace_layers=2, summary_tokens=2,
        trace_loops=loops, max_trace_tokens=max_trace_tokens,
        max_action_tokens=max_action_tokens,
    )).eval()


def _record_scores(monkeypatch: pytest.MonkeyPatch, model: SceneTracePolicy
                   ) -> list[ActionScores]:
    records: list[ActionScores] = []
    original = model._scores

    def record(memory: TraceMemory, hidden: Tensor, requests: list[_Query]) -> ActionScores:
        scores = original(memory, hidden, requests)
        records.append(ActionScores(scores.logits.detach().clone(), scores.tokens))
        return scores

    monkeypatch.setattr(model, '_scores', record)
    return records


def _assert_scores(actual: Sequence[ActionScores], expected: Sequence[ActionScores]) -> None:
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert a.tokens == b.tokens
        torch.testing.assert_close(a.logits, b.logits, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('loops', [1, 3])
def test_act_matches_every_prefix_logit_for_isolated_trajectories(
    monkeypatch: pytest.MonkeyPatch, loops: int,
) -> None:
    step, mapped = _step(), _step('map')
    trajectories = ((step, mapped, _attached(step)), (mapped, step), (_forced(step),))
    model = _policy(trajectories, loops=loops)
    with torch.no_grad():
        memory = model.encode(trajectories)
    records = _record_scores(monkeypatch, model)
    spaces = [t[-1].space for t in trajectories]
    expected = model.act(memory, spaces, use_cache=False)
    expected_scores = list(records)
    records.clear()
    actual = model.act(memory, spaces)
    assert actual == expected
    _assert_scores(records, expected_scores)
    for action, space in zip(actual, spaces, strict=True):
        space.command(action, revision=space.revision)


@pytest.mark.parametrize('loops', [1, 3])
def test_trajectory_reuses_teacher_history_after_wrong_prediction(
    monkeypatch: pytest.MonkeyPatch, loops: int,
) -> None:
    step = _step()
    trajectories = ((step, _attached(step), step, _step('terminal')), (step, step))
    model = _policy(trajectories, loops=loops)
    with torch.no_grad():
        # Predict an immediate finish although the demonstration selects a card.
        model.symbol_head.bias[SYMBOLS.index('finish')] = 100
        memory = model.encode(trajectories)
    records = _record_scores(monkeypatch, model)
    for trajectory in range(len(trajectories)):
        expected = model.act_trajectory(memory, trajectory, use_cache=False)
        assert expected[0] != trajectories[trajectory][0].action
        expected_scores = list(records)
        records.clear()
        actual = model.act_trajectory(memory, trajectory)
        assert actual == expected
        assert len(actual) == len(trajectories[trajectory])
        _assert_scores(records, expected_scores)
        records.clear()
    assert model.act_trajectory(memory)[-1] == ()


def test_maps_append_only_on_static_changes_and_match_full_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapped = _step('map')
    dynamic = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1), 'current': integer(1)})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    topology = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, categories={**e.categories, 'kind': 'changed-visible-map-kind'})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    # An observation without a map does not forget the last public map version.
    absent = _step()
    map_refs = {e.ref for e in absent.observation.entities if e.entity_type == 'map_node'}
    absent = replace(absent, observation=replace(
        absent.observation,
        entities=tuple(e for e in absent.observation.entities if e.ref not in map_refs),
        relations=tuple(r for r in absent.observation.relations
                        if r.source not in map_refs and r.target not in map_refs),
    ))
    trajectory = (mapped, dynamic, absent, mapped, topology)
    model = _policy([trajectory], loops=3)
    with torch.no_grad():
        memory = model.encode([trajectory])
    records = _record_scores(monkeypatch, model)
    expected = model.act_trajectory(memory, use_cache=False)
    expected_scores = list(records)
    records.clear()
    chunks: list[int] = []
    original = model._scene_inputs

    def record(memory: TraceMemory, scene: int, step: TraceStep,
               version: str | None) -> tuple[Tensor, str | None]:
        inputs, updated = original(memory, scene, step, version)
        chunks.append(len(inputs))
        return inputs, updated

    monkeypatch.setattr(model, '_scene_inputs', record)
    assert model.act_trajectory(memory) == expected
    _assert_scores(records, expected_scores)
    nodes = len(memory.maps[0])
    assert chunks == [nodes + 2, 2, 2, 2, nodes + 2]


def test_future_scene_and_action_cannot_change_earlier_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _step()
    attached = _attached(step)
    model = _policy([(step, step), (attached, attached)])
    records = _record_scores(monkeypatch, model)
    with torch.no_grad():
        memory = model.encode([(step, step)])
        changed = model.encode([(step, attached), (attached, attached)])
    first = model.act_trajectory(memory)
    initial_scores = list(records[:len(first[0])])
    records.clear()
    second = model.act_trajectory(changed)
    assert first[0] == second[0]
    _assert_scores(records[:len(second[0])], initial_scores)


def test_incremental_calls_append_new_tokens_without_recomputing_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _forced(_step())
    trajectories = ((step,) * 4, (step,) * 2)
    model = _policy(trajectories, loops=3)
    with torch.no_grad():
        memory = model.encode(trajectories)
    chunks: list[tuple[TraceCache, int, int]] = []
    original = model.trace.incremental
    full_chunks: list[int] = []
    original_forward = model.trace.forward

    def record(inputs: Tensor, cache: TraceCache) -> Tensor:
        chunks.append((cache, cache.length, inputs.shape[1]))
        return original(inputs, cache)

    def record_forward(inputs: Tensor, padding: Tensor) -> Tensor:
        full_chunks.append(inputs.shape[1])
        return original_forward(inputs, padding)

    monkeypatch.setattr(model.trace, 'incremental', record)
    monkeypatch.setattr(model.trace, 'forward', record_forward)
    expected = model.act(memory, [step.space, step.space], use_cache=False)
    assert model.act(memory, [step.space, step.space]) == expected
    nodes = len(memory.maps[0])
    # Prefill only once per trajectory, then exactly one newly selected token.
    assert [(length, count) for _, length, count in chunks] == [
        (0, nodes + 17), (nodes + 17, 1), (nodes + 18, 1), (nodes + 19, 1),
        (0, nodes + 7), (nodes + 7, 1), (nodes + 8, 1), (nodes + 9, 1),
    ]
    assert chunks[0][0] is not chunks[4][0]
    assert sum(count for _, _, count in chunks) < sum(full_chunks)
    chunks.clear()
    full_chunks.clear()
    assert model.act_trajectory(memory, use_cache=False) == [step.action] * 4
    assert model.act_trajectory(memory) == [step.action] * 4
    assert [count for _, _, count in chunks] == [nodes + 2, 1, 1, 1, 3] + [2, 1, 1, 1, 3] * 3
    assert [length for _, length, count in chunks if count == 2] == [nodes + 5, nodes + 10,
                                                                  nodes + 15]
    assert chunks[-1][0].length == nodes + 20
    assert sum(count for _, _, count in chunks) == nodes + 32
    assert sum(count for _, _, count in chunks) < sum(full_chunks)


@pytest.mark.parametrize('use_cache', [False, True])
def test_complete_action_checks_final_token_trace_and_action_limits(use_cache: bool) -> None:
    step = _forced(_step())
    trajectory = [(step,)]
    nodes = sum(e.entity_type == 'map_node' for e in step.observation.entities)
    exact = _policy(trajectory, max_trace_tokens=nodes + 5, max_action_tokens=3)
    with torch.no_grad():
        memory = exact.encode(trajectory)
    assert exact.act(memory, [step.space], use_cache=use_cache) == [step.action]
    assert exact.act_trajectory(memory, use_cache=use_cache) == [step.action]
    limited = _policy(trajectory, max_trace_tokens=nodes + 4, max_action_tokens=3)
    with torch.no_grad():
        memory = limited.encode(trajectory)
    with pytest.raises(ProtocolError, match='trace resource limit'):
        limited.act(memory, [step.space], use_cache=use_cache)
    with pytest.raises(ProtocolError, match='trace resource limit'):
        limited.act_trajectory(memory, use_cache=use_cache)
    short_action = _policy(trajectory, max_action_tokens=2)
    with torch.no_grad():
        memory = short_action.encode(trajectory)
    with pytest.raises(ProtocolError, match='action decoding resource limit'):
        short_action.act(memory, [step.space], use_cache=use_cache)


@pytest.mark.parametrize('use_cache', [False, True])
def test_trajectory_checks_final_teacher_action_even_when_prediction_is_shorter(
    use_cache: bool,
) -> None:
    step = _step()
    nodes = sum(e.entity_type == 'map_node' for e in step.observation.entities)
    model = _policy([(step,)], max_trace_tokens=nodes + 4)
    with torch.no_grad():
        model.symbol_head.bias[SYMBOLS.index('finish')] = 100
        memory = model.encode([(step,)])
    assert model.act(memory, [step.space], use_cache=use_cache) == [('select_cards', 'finish')]
    with pytest.raises(ProtocolError, match='trace resource limit'):
        model.act_trajectory(memory, use_cache=use_cache)


@pytest.mark.parametrize('use_cache', [False, True])
def test_terminal_and_unlabelled_last_scene(use_cache: bool) -> None:
    step = replace(_forced(_step()), action=None)
    terminal = _step('terminal')
    model = _policy([(step,), (terminal,)])
    with torch.no_grad():
        memory = model.encode([(step,), (terminal,)])
    assert model.act(memory, [step.space, terminal.space], use_cache=use_cache)[1] == ()
    assert model.act_trajectory(memory, 1, use_cache=use_cache) == [()]
    assert model.act_trajectory(memory, use_cache=use_cache) == model.act(
        memory.prefix(0, 1), [step.space], use_cache=use_cache)


def test_training_mode_uses_full_prefixes_and_calls_never_reuse_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _forced(_step())
    model = _policy([(step, step)])
    with torch.no_grad():
        memory = model.encode([(step, step)])
    expected = model.act(memory, [step.space], use_cache=False)
    model.train()

    def forbidden() -> TraceCache:
        raise AssertionError('training mode must not create a cache')

    with monkeypatch.context() as patch:
        patch.setattr(model.trace, 'new_cache', forbidden)
        assert model.act(memory, [step.space]) == expected
        assert model.act_trajectory(memory) == [step.action, step.action]
    model.eval()
    model.act_trajectory(memory)
    with torch.no_grad():
        next(model.trace.parameters()).add_(0.01)
    assert model.act_trajectory(memory) == model.act_trajectory(memory, use_cache=False)


def test_inference_rejects_mismatched_spaces_and_trajectory_indices() -> None:
    step = _step()
    model = _policy([(step,)])
    with torch.no_grad():
        memory = model.encode([(step,)])
    with pytest.raises(ProtocolError, match='batch size'):
        model.act(memory, [])
    with pytest.raises(ProtocolError, match='does not match'):
        model.act(memory, [replace(step.space, revision='other')])
    for index in (-1, 1):
        with pytest.raises(ProtocolError, match='trajectory index'):
            model.act_trajectory(memory, index)
