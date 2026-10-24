"""Real CPU updates obey trajectory budgets and resume the same cosine run."""

import argparse
import json
import math
import random
import signal
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from monitoring.terminal import TrainingUI
from policy.scene_trace import SceneTracePolicy, TraceMemory, TraceStep
from training import trainer
from training.config import parse_args
from training.data.dataset import TraceDataset

type Microbatch = tuple[int, ...]
type Update = list[Microbatch]


@dataclass(frozen=True)
class TrainingCase:
    inputs: TraceDataset
    argv: tuple[str, ...]
    token_unit: int

    def args(self, output: Path, extra: Sequence[str] = ()) -> argparse.Namespace:
        return parse_args([*self.argv, '--set', f'output.directory={output}', *extra])


@pytest.fixture
def training_case(tmp_path: Path) -> TrainingCase:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    raw['before']['autospire']['map'] = []
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    action = tuple(raw['action'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), action)
    # Each decision occupies one Scene and one complete Action position.
    assert not any(entity.entity_type == 'map_node' for entity in observation.entities)
    unit = 2
    trajectories = tuple((step,) * length for length in (1, 2, 3, 4, 5, 6, 7, 8, 13))
    inputs = TraceDataset(
        trajectories, tuple(range(len(trajectories))), (),
        Vocabulary.from_observations([observation]), 'bucketed-training-fixture-v1',
    )
    argv = (
        '--set', f"data.dataset={tmp_path / 'in-memory'}",
        '--set', 'data.catalog=""',
        '--set', 'runtime.device=cpu',
        '--set', 'model.scene.width=8',
        '--set', 'model.scene.heads=2',
        '--set', 'model.trace.sdpa.heads=2',
        '--set', 'model.scene.layers=1',
        '--set', 'model.trace.layers=1',
        '--set', 'model.scene.summary_tokens=2',
        '--set', 'model.limits.scene_entities=64',
        '--set', 'model.limits.action_tokens=16',
        '--set', 'model.limits.trace_tokens=256',
        '--set', 'runtime.cpu_threads=1',
        '--set', 'optimizer.name=adamw',
        '--set', 'optimizer.adamw_lr=0.001',
        '--set', 'training.epochs=2',
        '--set', 'lr_schedule.name=cosine',
        '--set', 'lr_schedule.warmup_ratio=0',
        '--set', 'lr_schedule.min_lr_ratio=0.1',
        '--set', 'training.batching.max_trajectories=3',
        '--set', 'training.batching.length_bucket_size=64',
        '--set', f'training.batching.max_padded_tokens={10 * unit}',
        '--set', 'training.accumulation.mode=tokens',
        '--set', f'training.accumulation.target={15 * unit}',
        '--set', 'checkpoint.every_updates=0',
        '--set', 'evaluation.enabled=false',
        '--set', 'logging.tensorboard=false',
        '--set', 'logging.trackio=false',
    )
    return TrainingCase(inputs, argv, unit)


@dataclass
class RecordedRun:
    result: int
    state: dict[str, object]
    updates: list[Update]
    learning_rates: list[float]


def _checkpoint(output: Path) -> dict[str, object]:
    state: object = torch.load(output / 'checkpoints/trace-latest.pt',
                               weights_only=True, map_location='cpu')
    assert isinstance(state, dict)
    assert all(isinstance(key, str) for key in state)
    return state


def _run(case: TrainingCase, output: Path, monkeypatch: pytest.MonkeyPatch, *,
         extra: Sequence[str] = (), stop_after: int | None = None) -> RecordedRun:
    ui = TrainingUI(manage_signals=False)
    updates: list[Update] = []
    learning_rates: list[float] = []
    indices = {id(case.inputs.trajectories[index]): index for index in case.inputs.train}
    original_encode, original_update = SceneTracePolicy.encode, trainer.update

    def encode(model: SceneTracePolicy,
               trajectories: Sequence[Sequence[TraceStep]]) -> TraceMemory:
        if model.training:
            # Observe what the real model consumes, not the planner's return value.
            updates[-1].append(tuple(indices[id(trajectory)] for trajectory in trajectories))
            if len(updates) == stop_after and len(updates[-1]) == 1:
                assert ui.defer_interrupt
                ui.interrupt(signal.SIGINT, None)
                assert ui.stop_requested
        return original_encode(model, trajectories)

    def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
               batches: Iterable[list[tuple[TraceStep, ...]]]) -> dict[str, float | int]:
        updates.append([])
        learning_rates.append(float(optimizers[0].param_groups[0]['lr']))
        details = original_update(model, optimizers, batches)
        assert details['updated'] == 1
        assert details['effective_actions'] > 0
        assert math.isfinite(details['loss'])
        return details

    with monkeypatch.context() as patch:
        patch.setattr(SceneTracePolicy, 'encode', encode)
        patch.setattr(trainer, 'update', update)
        result = trainer.train(case.args(output, extra), case.inputs, ui)
    return RecordedRun(result, _checkpoint(output), updates, learning_rates)


def _assert_state_equal(actual: object, expected: object) -> None:
    """Compare all nested optimizer/scheduler tensors and metadata exactly."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert isinstance(actual, (list, tuple))
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_state_equal(left, right)
    else:
        assert actual == expected


def test_indexed_lengths_skip_trajectory_scan_and_preserve_training(
    training_case: TrainingCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _run(training_case, tmp_path / 'baseline', monkeypatch, extra=('--set', 'training.epochs=1'))
    lengths = tuple(len(trace) * training_case.token_unit
                    for trace in training_case.inputs.trajectories)
    indexed = replace(training_case, inputs=replace(training_case.inputs, trace_lengths=lengths))

    def forbidden_scan(*args: object, **kwargs: object) -> int:
        raise AssertionError('indexed trajectories must not be decoded to count tokens')

    monkeypatch.setattr(trainer, 'trajectory_length', forbidden_scan)
    actual = _run(indexed, tmp_path / 'indexed', monkeypatch, extra=('--set', 'training.epochs=1'))
    assert actual.result == 0
    assert actual.updates == baseline.updates
    _assert_state_equal(actual.state['model'], baseline.state['model'])
    _assert_state_equal(actual.state['optimizers'], baseline.state['optimizers'])


def _assert_epoch_coverage(updates: Sequence[Update], inputs: TraceDataset,
                           epochs: int) -> None:
    seen: list[int] = []
    completed = 0
    for group in updates:
        seen.extend(index for batch in group for index in batch)
        assert len(seen) <= len(inputs.train), 'an optimizer update crossed an epoch boundary'
        if len(seen) == len(inputs.train):
            assert Counter(seen) == Counter(inputs.train)
            seen = []
            completed += 1
    assert not seen
    assert completed == epochs


def _assert_budgets(updates: Sequence[Update], case: TrainingCase,
                    args: argparse.Namespace) -> None:
    lengths = {index: len(case.inputs.trajectories[index]) * case.token_unit
               for index in case.inputs.train}
    consumed = 0
    for group in updates:
        tokens = 0
        for batch in group:
            assert 0 < len(batch) <= args.batch_size
            padded = len(batch) * max(lengths[index] for index in batch)
            if args.batch_tokens:
                assert padded <= args.batch_tokens or (
                    len(batch) == 1 and lengths[batch[0]] > args.batch_tokens)
            if args.accumulation_tokens:
                assert tokens < args.accumulation_tokens, 'update continued beyond token target'
            tokens += sum(lengths[index] for index in batch)
        consumed += sum(map(len, group))
        last_in_epoch = consumed % len(case.inputs.train) == 0
        if args.accumulation_tokens:
            assert tokens >= args.accumulation_tokens or last_in_epoch
        else:
            assert len(group) == args.accumulation_steps or (
                last_in_epoch and len(group) < args.accumulation_steps)


def test_dynamic_batches_resume_identical_weights_optimizer_and_cosine_schedule(
    training_case: TrainingCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = training_case
    full = _run(case, tmp_path / 'full', monkeypatch)
    assert full.result == 0
    args = case.args(tmp_path / 'full')
    _assert_epoch_coverage(full.updates, case.inputs, args.epochs)
    _assert_budgets(full.updates, case, args)
    batches = [batch for group in full.updates for batch in group]
    assert {len(batch) for batch in batches} == {1, 2, 3}
    assert any(len(group) > 1 for group in full.updates)
    assert args.accumulation_steps == 1
    assert (8,) in batches  # Oversized trajectory is kept whole, not dropped or truncated.
    assert len(full.updates) > args.epochs
    for step, lr in enumerate(full.learning_rates):
        expected = args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio)
                              * (1 + math.cos(math.pi * step / len(full.updates))) / 2)
        assert lr == pytest.approx(expected)

    output = tmp_path / 'resumed'
    partial = _run(case, output, monkeypatch, stop_after=2)
    assert partial.result == 130
    assert partial.state['epoch'] == 0
    assert partial.state['phase'] == 'training'
    consumed = [index for group in partial.updates for batch in group for index in batch]
    position = partial.state['position']
    assert isinstance(position, int)
    assert 0 < position == len(consumed) < len(case.inputs.train)
    assert partial.state['global_updates'] == partial.state['updates'] == 2
    assert partial.updates == full.updates[:2]
    _assert_budgets(partial.updates, case, args)

    resumed = _run(case, output, monkeypatch, extra=('--resume', 'latest'))
    assert resumed.result == 0
    assert partial.updates + resumed.updates == full.updates
    assert partial.learning_rates + resumed.learning_rates == full.learning_rates
    _assert_epoch_coverage(partial.updates + resumed.updates, case.inputs, args.epochs)
    for key in ('model', 'optimizers', 'schedulers', 'rng', 'python_rng',
                'epoch', 'position', 'phase', 'global_updates', 'skipped_updates'):
        _assert_state_equal(resumed.state[key], full.state[key])
    optimizers = full.state['optimizers']
    schedulers = full.state['schedulers']
    assert isinstance(optimizers, list) and len(optimizers) == 1
    assert optimizers[0]['state']
    assert {int(value['step']) for value in optimizers[0]['state'].values()} == {len(full.updates)}
    assert isinstance(schedulers, list) and len(schedulers) == 1
    assert schedulers[0]['T_max'] == schedulers[0]['last_epoch'] == len(full.updates)
    assert schedulers[0]['_last_lr'] == pytest.approx([args.lr * args.min_lr_ratio])
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert 'validation_runs' not in report
    assert 'validation' not in resumed.state
    assert all('validation' not in row and row['autonomous_evaluation'] is None
               for row in report['epochs'])
    assert json.loads(json.dumps(resumed.state['report'])) == report
    expected_actions = sum(len(case.inputs.trajectories[index]) for index in case.inputs.train)
    assert [row['effective_actions'] for row in report['epochs']] == [expected_actions] * args.epochs


@pytest.mark.parametrize('mode', ('disabled', 'bucket_only', 'budget_only'))
def test_optional_budgets_and_step_accumulation_reach_real_model(
    training_case: TrainingCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    case = training_case
    extra = ('--set', 'training.epochs=1',
        '--set', f"training.batching.length_bucket_size={'64' if mode == 'bucket_only' else '0'}",
             '--set', f"training.batching.max_padded_tokens={str(10 * case.token_unit) if mode == 'budget_only' else '0'}",
             '--set', 'training.accumulation.mode=microbatches',
             '--set', 'training.accumulation.target=2')
    output = tmp_path / mode
    run = _run(case, output, monkeypatch, extra=extra)
    assert run.result == 0
    args = case.args(output, extra)
    _assert_epoch_coverage(run.updates, case.inputs, 1)
    _assert_budgets(run.updates, case, args)
    batches = [batch for group in run.updates for batch in group]
    if mode == 'bucket_only':
        assert set(batches) == {(0, 1, 2), (3, 4, 5), (6, 7, 8)}
    elif mode == 'disabled':
        expected = list(case.inputs.train)
        random.Random(args.seed).shuffle(expected)
        assert [index for batch in batches for index in batch] == expected
        assert [len(batch) for batch in batches] == [3, 3, 3]
        assert [len(group) for group in run.updates] == [2, 1]  # Flush final partial update.
    else:
        assert len({len(batch) for batch in batches}) > 1
        assert (8,) in batches


def test_exact_real_token_target_closes_update_at_microbatch_boundary(
    training_case: TrainingCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = training_case
    target = 6 * case.token_unit
    extra = ('--set', 'training.epochs=1',
        '--set', 'training.batching.max_padded_tokens=0',
        '--set', 'training.accumulation.mode=tokens',
        '--set', f'training.accumulation.target={target}')
    output = tmp_path / 'exact-target'
    run = _run(case, output, monkeypatch, extra=extra)
    assert run.result == 0
    _assert_epoch_coverage(run.updates, case.inputs, 1)
    _assert_budgets(run.updates, case, case.args(output, extra))
    # Sorted triples contain 6, 15, and 28 real step units. The first triple
    # has 9 padded units: using padding or requiring > instead of >= is wrong.
    assert all(len(group) == 1 for group in run.updates)
    exact = next(index for index, group in enumerate(run.updates) if group == [(0, 1, 2)])
    assert exact < len(run.updates) - 1, 'exact target must close before the epoch-end flush'


def test_checkpoint_rejects_changed_batching_parameters_before_training(
    training_case: TrainingCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = training_case
    output = tmp_path / 'interrupted'
    partial = _run(case, output, monkeypatch, stop_after=2)
    assert partial.result == 130
    checkpoint = output / 'checkpoints/trace-latest.pt'
    saved = checkpoint.read_bytes()

    def forbidden_update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
                         batches: Iterable[list[tuple[TraceStep, ...]]]) -> dict[str, float | int]:
        raise AssertionError('incompatible checkpoint reached an optimizer update')

    monkeypatch.setattr(trainer, 'update', forbidden_update)
    changes = (
        ('--set', 'training.batching.length_bucket_size=4'), ('--set', 'training.batching.length_bucket_size=0'),
        ('--set', f'training.batching.max_padded_tokens={11 * case.token_unit}'), ('--set', 'training.batching.max_padded_tokens=0'),
        ('--set', 'training.accumulation.mode=tokens',
            '--set', f'training.accumulation.target={16 * case.token_unit}'), ('--set', 'training.accumulation.mode=microbatches',
            '--set', 'training.accumulation.target=1'),
        ('--set', 'training.batching.max_trajectories=2'), ('--set', 'training.accumulation.mode=microbatches',
            '--set', 'training.accumulation.target=1'),
        ('--set', 'training.batching.length_bucket_size=0',
            '--set', 'training.batching.max_padded_tokens=0',
            '--set', 'training.accumulation.mode=microbatches',
            '--set', 'training.accumulation.target=1'),
    )
    for change in changes:
        with pytest.raises(ValueError, match='incompatible.*checkpoint'):
            trainer.train(case.args(output, ('--resume', 'latest', *change)),
                          case.inputs, TrainingUI(manage_signals=False))
        assert checkpoint.read_bytes() == saved
