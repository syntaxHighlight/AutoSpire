"""Cached decoding must match full prefixes and keep teacher history isolated."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ObservationAdapter, ProtocolError, Relation, integer
from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy, TraceStep
from policy.trace_backbone import TraceCache, TraceState
from training.trainer import evaluate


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
    # Attachments enrich their subjects; legal selection stays on real cards.
    return replace(step, observation=observation)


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


@pytest.mark.parametrize('loops', [1, 3])
def test_act_matches_every_prefix_logit_for_isolated_trajectories(
    monkeypatch: pytest.MonkeyPatch, loops: int,
) -> None:
    step, mapped = _step(), _step('map')
    trajectories = ((step, mapped, _attached(step)), (mapped, step), (_forced(step),))
    model = _policy(trajectories, loops=loops)
    with torch.no_grad():
        memory = model.encode(trajectories)
    spaces = [t[-1].space for t in trajectories]
    expected = model.act(memory, spaces, use_cache=False)
    actual = model.act(memory, spaces)
    assert actual == expected
    torch.manual_seed(117)
    expected_sample, expected_probability = model.sample(memory, spaces, use_cache=False)
    torch.manual_seed(117)
    actual_sample, actual_probability = model.sample(memory, spaces)
    assert actual_sample == expected_sample
    torch.testing.assert_close(actual_probability, expected_probability, atol=2e-5, rtol=2e-5)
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
        # Equal scores choose a different legal sequence than the demonstration.
        model.action_head.score_query.weight.zero_()
        memory = model.encode(trajectories)
    for trajectory in range(len(trajectories)):
        expected = model.act_trajectory(memory, trajectory, use_cache=False)
        assert expected[0] != trajectories[trajectory][0].action
        actual = model.act_trajectory(memory, trajectory)
        assert actual == expected
        assert len(actual) == len(trajectories[trajectory])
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
    expected = model.act_trajectory(memory, use_cache=False)
    assert model.act_trajectory(memory) == expected
    session = PolicySession(model)
    history: list[TraceStep] = []
    for index, step in enumerate(trajectory):
        with torch.no_grad():
            current = model.encode([[*history, step]])
            generated = model.act(current, [step.space], use_cache=False)[0]
        assert session.act(step.observation, step.space) == generated
        history.append(replace(step, action=generated))
        assert session.history_length == 2 * (index + 1)


def test_future_scene_and_action_cannot_change_earlier_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _step()
    attached = _attached(step)
    model = _policy([(step, step), (attached, attached)])
    with torch.no_grad():
        memory = model.encode([(step, step)])
        changed = model.encode([(step, attached), (attached, attached)])
    first = model.act_trajectory(memory)
    second = model.act_trajectory(changed)
    assert first[0] == second[0]
    baseline = model.supervise(memory)
    future = model.supervise(changed)
    rows = [i for i, (batch, step, _) in enumerate(baseline.choices) if batch == step == 0]
    for row in rows:
        torch.testing.assert_close(baseline.scores.logits[row], future.scores.logits[row])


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
    batches: list[list[tuple[TraceState, int, int]]] = []
    original_batch = model.trace.incremental_batch
    full_chunks: list[int] = []
    original_forward = model.trace.forward

    def record(inputs: Tensor, cache: TraceCache) -> Tensor:
        chunks.append((cache, cache.length, inputs.shape[1]))
        return original(inputs, cache)

    def record_batch(inputs: Sequence[Tensor], caches: Sequence[TraceState]) -> list[Tensor]:
        batches.append([(cache, cache.length, row.shape[1])
                        for row, cache in zip(inputs, caches, strict=True)])
        return original_batch(inputs, caches)

    def record_forward(inputs: Tensor, padding: Tensor) -> Tensor:
        full_chunks.append(inputs.shape[1])
        return original_forward(inputs, padding)

    monkeypatch.setattr(model.trace, 'incremental', record)
    monkeypatch.setattr(model.trace, 'incremental_batch', record_batch)
    monkeypatch.setattr(model.trace, 'forward', record_forward)
    expected = model.act(memory, [step.space, step.space], use_cache=False)
    assert model.act(memory, [step.space, step.space]) == expected
    # One batched prefill, then one batched complete-Action append. No
    # individual incremental calls or recomputation of completed history.
    lengths = [2 * len(row) - 1 for row in trajectories]
    assert [[(length, count) for _, length, count in batch] for batch in batches] == [
        [(0, length) for length in lengths], [(length, 1) for length in lengths]]
    assert batches[0][0][0] is not batches[0][1][0]
    assert not chunks
    assert full_chunks == [max(lengths)]
    chunks.clear()
    full_chunks.clear()
    assert model.act_trajectory(memory, use_cache=False) == [step.action] * 4
    assert model.act_trajectory(memory) == [step.action] * 4
    assert [count for _, _, count in chunks] == [1, 1, 1] * 4
    assert [length for _, length, _ in chunks] == [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7]
    assert chunks[-1][0].length == 8
    assert sum(count for _, _, count in chunks) == 12
    assert sum(count for _, _, count in chunks) < sum(full_chunks)


@pytest.mark.parametrize('use_cache', [False, True])
def test_complete_action_checks_final_token_trace_and_action_limits(use_cache: bool) -> None:
    step = _forced(_step())
    trajectory = [(step,)]
    exact = _policy(trajectory, max_trace_tokens=2, max_action_tokens=3)
    with torch.no_grad():
        memory = exact.encode(trajectory)
    assert exact.act(memory, [step.space], use_cache=use_cache) == [step.action]
    assert exact.act_trajectory(memory, use_cache=use_cache) == [step.action]
    limited = _policy(trajectory, max_trace_tokens=1, max_action_tokens=3)
    with torch.no_grad():
        memory = limited.encode(trajectory)
    with pytest.raises(ProtocolError, match='trace resource limit'):
        limited.act(memory, [step.space], use_cache=use_cache)
    with pytest.raises(ProtocolError, match='trace resource limit'):
        limited.act_trajectory(memory, use_cache=use_cache)
    short_action = _policy(trajectory, max_action_tokens=2)
    with torch.no_grad():
        memory = short_action.encode(trajectory)
    # No finite role/position table imposes a selected-object cap.
    assert short_action.act(memory, [step.space], use_cache=use_cache) == [step.action]


@pytest.mark.parametrize('use_cache', [False, True])
def test_trajectory_checks_final_teacher_action_even_when_prediction_is_shorter(
    use_cache: bool,
) -> None:
    step = _step()
    model = _policy([(step,)], max_trace_tokens=2)
    with torch.no_grad():
        model.action_head.score_query.weight.zero_()
        memory = model.encode([(step,)])
    action = model.act(memory, [step.space], use_cache=use_cache)[0]
    step.space.command(action, revision=step.space.revision)
    assert model.act_trajectory(memory, use_cache=use_cache) == [action]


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


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_validation_and_trajectory_cache_match_under_autocast(device: str, precision: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    trajectory = (_step('map'), _step(), _attached(_step()), _step('terminal'))
    model = _policy([trajectory], loops=2).to(device)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16,
                                        enabled=precision == 'bf16'):
        memory = model.encode([trajectory])
        expected = model.act_trajectory(memory, use_cache=False)
        assert model.act_trajectory(memory) == expected
    actual = evaluate(model, [trajectory], precision=precision)
    reference = evaluate(model, [trajectory], precision=precision, use_cache=False)
    assert actual == reference
