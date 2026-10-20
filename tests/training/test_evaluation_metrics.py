"""Evaluation metrics against the original scalar reduction at its public seam."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import pytest
import torch

from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from training.trainer import evaluate


class EvaluationMetrics(TypedDict):
    loss: float
    effective_actions: int
    by_scene: dict[str, dict[str, float | int]]


def metric_examples() -> tuple[TraceStep, ...]:
    root = Path(__file__).parents[1] / 'fixtures/protocol'
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    samples = [json.loads((root / name).read_text())
               for name in ('card-selection.json', 'card-bundles.json', 'map.json')]
    steps = [TraceStep(adapter.encode(sample['before']),
                       ActionSpace.from_response(sample['before']), tuple(sample['action']))
             for sample in samples]
    forced = replace(steps[0], space=ActionSpace('forced', {('end_turn',):
                     {'cmd': 'action', 'action': 'end_turn', 'args': {}}}), action=('end_turn',))
    raw = json.loads((root / 'terminal.json').read_text())['state']
    terminal = TraceStep(adapter.encode(raw), ActionSpace.from_response(raw))
    return (*steps, forced, terminal)


def metric_policy(steps: tuple[TraceStep, ...]) -> SceneTracePolicy:
    torch.set_num_threads(2)
    torch.manual_seed(79)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation for step in steps]),
        dimension=16, heads=2, scene_layers=1, trace_layers=1, summary_tokens=2,
        max_trace_tokens=1024,
    )).eval()


@torch.no_grad()
def scalar_evaluation(model: SceneTracePolicy, trajectories: list[tuple[TraceStep, ...]], *,
                      use_cache: bool = True) -> EvaluationMetrics:
    """Preserve the pre-batching definition as an independent differential oracle."""
    by_scene: dict[str, dict[str, float | int]] = defaultdict(
        lambda: dict(actions=0, correct=0, choices=0, correct_choices=0, loss_sum=0.0,
                     effective_actions=0))
    total, count = 0.0, 0
    for trajectory in trajectories:
        memory = model.encode([trajectory])
        result = model.supervise(memory)
        total += float(result.loss_sum)
        count += result.action_count
        per_action: dict[int, float] = defaultdict(float)
        for row, (_, t, _) in enumerate(result.choices):
            if len(result.scores.tokens[row]) > 1:
                kind = SceneInputAdapter().encode(trajectory[t].observation).scene_type
                metrics = by_scene[kind]
                metrics['choices'] += 1
                metrics['correct_choices'] += int(
                    result.scores.logits[row].argmax() == result.targets[row])
                per_action[t] += float(
                    -result.scores.logits[row].log_softmax(0)[result.targets[row]])
        decoded_actions = model.act_trajectory(memory, use_cache=use_cache)
        for t, step in enumerate(trajectory):
            if step.space.terminal:
                continue
            kind = SceneInputAdapter().encode(step.observation).scene_type
            metrics = by_scene[kind]
            metrics['actions'] += 1
            metrics['loss_sum'] += per_action.get(t, 0)
            metrics['effective_actions'] += int(t in per_action)
            decoded = decoded_actions[t]
            step.space.command(decoded, revision=step.space.revision)
            metrics['correct'] += int(decoded == step.action)
    return EvaluationMetrics(loss=total/max(count, 1), effective_actions=count,
                             by_scene=dict(by_scene))


@pytest.mark.parametrize('length', [1, 3])
@pytest.mark.parametrize('use_cache', [True, False])
def test_evaluation_matches_scalar_definition_with_forced_and_terminal_actions(
    length: int, use_cache: bool,
) -> None:
    steps = metric_examples()
    model = metric_policy(steps)
    trajectories = [steps[:3] * length + steps[3:], (steps[3], steps[4]), (steps[4],)]
    expected = scalar_evaluation(model, trajectories, use_cache=use_cache)
    actual = evaluate(model, iter(trajectories), use_cache=use_cache)
    assert actual['effective_actions'] == expected['effective_actions'] == 3 * length
    assert actual['action_loss'] == pytest.approx(expected['loss'], rel=1e-6, abs=1e-6)
    assert actual['by_scene'].keys() == expected['by_scene'].keys()
    for kind, metrics in expected['by_scene'].items():
        assert actual['by_scene'][kind] == pytest.approx(metrics, rel=1e-6, abs=1e-6)
    assert actual['by_scene']['card_select']['actions'] == length + 2
    assert actual['by_scene']['card_select']['effective_actions'] == length
    assert 'game_over' not in actual['by_scene']


def test_evaluation_reads_metrics_in_batches_instead_of_per_choice() -> None:
    steps = metric_examples()
    model = metric_policy(steps)
    trajectories = [(steps[0],) * 3 + steps[3:]]
    # Profiling checks the public resource contract separately from wall-clock
    # performance. Decoding is identical in both paths and can still read scalars.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as reference:
        scalar_evaluation(model, trajectories)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as batched:
        evaluate(model, trajectories)
    baseline_reads = sum(event.count for event in reference.key_averages()
                         if event.key == 'aten::_local_scalar_dense')
    batched_reads = sum(event.count for event in batched.key_averages()
                        if event.key == 'aten::_local_scalar_dense')
    assert batched_reads < baseline_reads
