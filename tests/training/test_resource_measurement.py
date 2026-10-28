"""Resource probes select real Trace lengths and keep sampling outside timed updates."""

import argparse
import json
import threading
import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import mlx.core as mx
import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from monitoring.terminal import TrainingUI
from policy.scene_trace import PolicyStep, SceneTracePolicy, TraceStep
from training import analysis, resource_measurement
from training.config import parse_args
from training.data.cache import CachedTrajectories, CacheEntry
from training.data.dataset import TraceDataset
from training.trainer import update


def _inputs() -> TraceDataset:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    terminal = replace(step, space=ActionSpace('terminal', {}, terminal=True), action=None)
    # Equal scene counts have different real Trace lengths; terminals add no tokens.
    rows: tuple[tuple[PolicyStep, ...], ...] = ((step, terminal), (step, step))
    return TraceDataset(rows, (0, 1), (), Vocabulary.from_observations([observation]), 'probe-test')


def _args(output: Path) -> argparse.Namespace:
    return parse_args(['--measure',
        '--set', f'data.dataset={output.parent}',
        '--set', f'output.directory={output}',
        '--set', 'runtime.device=cpu',
        '--set', 'runtime.precision=fp32',
                       '--set', 'model.scene.width=8',
                       '--set', 'model.scene.heads=2',
                       '--set', 'model.trace.sdpa.heads=2',
                       '--set', 'model.scene.layers=1',
                       '--set', 'model.trace.layers=1',
                       '--set', 'model.scene.repeats=1',
                       '--set', 'model.trace.repeats=1',
                       '--set', 'runtime.cpu_threads=2',
                       '--set', 'model.scene.summary_tokens=1',
                       '--set', 'optimizer.name=adamw', '--measure-steps', '1',
                       '--set', 'logging.trackio=false'])


def test_longest_selection_uses_current_index_and_reads_only_selected_cached_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs()
    entries = tuple(CacheEntry(str(i) * 64, f'run-{i}', 'a' * 64, 1, 1, 100 - i, {}, (),
                               trace_tokens=900 - i, trace_layout='scene-action-v1') for i in range(2))
    requested: list[str] = []

    def read(directory: Path, entry: CacheEntry) -> tuple[PolicyStep, ...]:
        requested.append(entry.run_hash)
        return inputs.trajectories[int(entry.run_hash[-1])]

    monkeypatch.setattr('training.data.cache.read_trajectory', read)
    cached = replace(inputs, trajectories=CachedTrajectories(tmp_path, entries), trace_lengths=(1, 2))
    index, trajectory, source = analysis._longest_trajectory(cached)
    assert index == 1 and len(trajectory) == 2
    assert source == 'current_trace_length_index'
    assert requested == ['run-1']
    # Without a valid current index, ignore entry.steps and legacy entry.trace_tokens.
    requested.clear()
    progress: list[int] = []
    index, _, source = analysis._longest_trajectory(
        replace(cached, trace_lengths=None), on_progress=progress.append)
    assert index == 1 and source == 'bounded_streaming_trace_length_scan'
    assert requested == ['run-0', 'run-1', 'run-1']
    assert progress == [1, 2]


@pytest.mark.parametrize(('warmup', 'steps', 'expected_calls', 'samples', 'steady'), [
    (1, 2, 3, [3., 5.], [3., 5.]),
    (2, 2, 4, [3., 5.], [3., 5.]),
    (0, 2, 2, [1., 3.], [3.]),
    (0, 1, 1, [1.], []),
])
def test_cold_warmup_and_formal_timing_semantics(
    monkeypatch: pytest.MonkeyPatch, warmup: int, steps: int, expected_calls: int,
    samples: list[float], steady: list[float],
) -> None:
    clock = iter([0., 1., 10., 13., 20., 25.])
    monkeypatch.setattr(time, 'perf_counter', lambda: next(clock))
    monkeypatch.setattr(resource_measurement, 'synchronize', lambda device: None)
    run = Mock(return_value={'updated': 1})
    progress: list[int] = []
    timing, details = resource_measurement.time_updates(
        run, device='cpu', warmup=warmup, steps=steps, on_progress=progress.append)
    assert run.call_count == expected_calls and details == {'updated': 1}
    assert progress == list(range(1, warmup + steps + 1))
    assert timing['cold_seconds'] == 1.
    assert timing['samples_seconds'] == samples
    assert timing['steady_samples_seconds'] == steady
    assert timing['cold_in_measured_samples'] == (warmup == 0)
    assert timing['seconds_median'] == sum(samples) / len(samples)


def test_mlx_sampler_reports_real_gaps_and_errors_without_affecting_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource_measurement, 'synchronize', lambda device: None)
    sampled = threading.Event()
    allocations = 0

    def allocated() -> int:
        nonlocal allocations
        allocations += 1
        if allocations >= 2:
            sampled.set()
        return allocations * 10

    monkeypatch.setattr(mx, 'get_active_memory', allocated)
    monkeypatch.setattr(mx, 'get_cache_memory', lambda: 100)
    monkeypatch.setattr(mx, 'get_peak_memory', lambda: 1000)

    def run() -> dict[str, float | int]:
        assert sampled.wait(timeout=1)
        return {'updated': 1}

    report = resource_measurement.measure_memory(run, device='gpu', interval_ms=1.5)
    device = report['device']
    assert report['included_in_timing'] is False and report['diagnostic_updates'] == 1
    assert device['sample_count'] >= 3 and device['actual_gap_seconds']['count'] >= 2
    assert device['actual_gap_seconds']['maximum'] >= device['actual_gap_seconds']['minimum'] > 0
    assert device['initial']['active_bytes'] == 10
    assert device['final']['active_bytes'] >= 30
    assert device['sampled_max_bytes']['active_bytes'] == device['final']['active_bytes']
    assert device['peak_active_bytes'] == 1000
    assert device['peak_is_lower_bound'] and report['status'] == 'complete'

    def broken() -> int:
        raise RuntimeError('allocator unavailable')

    monkeypatch.setattr(mx, 'get_active_memory', broken)
    failed = resource_measurement.measure_memory(lambda: {'updated': 1}, device='gpu', interval_ms=10.)
    assert failed['status'] == 'sampling_error'
    assert failed['device']['sample_count'] == 0
    assert failed['device']['sampling_errors']


@pytest.mark.parametrize('value_loss_kind', ['mse', None])
def test_cpu_real_updates_write_statistics_without_weights_and_separate_memory_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value_loss_kind: str | None,
) -> None:
    output = tmp_path / 'measure'
    ui = TrainingUI(manage_signals=False)
    progress: list[tuple[float, float | None]] = []
    original_update = ui.update

    def record_progress(completed: float | None = None, *, advance: float | None = None) -> None:
        original_update(completed, advance=advance)
        task = ui.progress.tasks[ui.task]
        progress.append((task.completed, task.total))

    monkeypatch.setattr(ui, 'update', record_progress)
    measured_calls = 0
    received_kinds: list[str] = []
    def counted(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
                microbatches: Iterable[list[tuple[PolicyStep, ...]]], *,
                value_loss_weight: float = 1.0, value_loss_kind: str = 'huber',
                precision: str = 'fp32') -> dict[str, float | int]:
        nonlocal measured_calls
        measured_calls += 1
        received_kinds.append(value_loss_kind)
        return update(model, optimizers, microbatches, value_loss_weight=value_loss_weight,
                      value_loss_kind=value_loss_kind, precision=precision)

    monkeypatch.setattr(analysis, 'update', counted)
    monkeypatch.setattr(torch, 'save', Mock(side_effect=AssertionError('weights must not be saved')))
    args = _args(output)
    if value_loss_kind is None:
        del args.value_loss_kind  # Existing programmatic Namespace callers inherit Huber.
    else:
        args.value_loss_kind = value_loss_kind
    expected_kind = value_loss_kind or 'huber'
    assert analysis.analyze(args, _inputs(), ui, measure=True) == 0
    report = json.loads((output / 'resource-measurement.json').read_text())
    measured = report['measurement']
    assert measured_calls == 3  # cold/warmup + one timed + one separate diagnostic
    assert progress == [(1, 2), (2, 2), (1, 2), (2, 2), (1, 1)]
    assert received_kinds == [expected_kind] * 3
    assert report['value_loss_kind'] == expected_kind
    assert report['status'] == 'complete'
    assert measured['index'] == 1 and measured['trace_tokens'] == 2
    assert measured['seconds'] == measured['timing']['seconds_median']
    assert measured['timing']['measured_updates'] == 1
    assert measured['memory']['included_in_timing'] is False
    assert measured['memory']['process_rss']['isolated_update_peak'] is False
    assert measured['runtime']['scene_batch_size'] == 32
    assert measured['scene_batches']['scene_count'] == 2
    assert sorted(path.name for path in output.iterdir()) == ['resource-measurement.json']


@pytest.mark.parametrize('failure', ['model_setup', 'selection', 'timing'])
def test_failed_measurement_replaces_old_success_and_propagates_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    output = tmp_path / 'measure'
    output.mkdir()
    destination = output / 'resource-measurement.json'
    destination.write_text('{"status":"complete","measurement":{"seconds":99}}')
    args = _args(output)
    inputs = _inputs()
    if failure == 'model_setup':
        monkeypatch.setattr(analysis, 'SceneTracePolicy', Mock(side_effect=RuntimeError('setup failed')))
    elif failure == 'selection':
        args.max_trace_tokens = 1
    else:
        monkeypatch.setattr(analysis, 'update', Mock(side_effect=RuntimeError('update failed')))
    with pytest.raises((ValueError, RuntimeError)):
        analysis.analyze(args, inputs, TrainingUI(manage_signals=False), measure=True)
    report = json.loads(destination.read_text())
    assert report['status'] == 'failed'
    assert report['phase'] == ('initializing' if failure == 'model_setup' else failure)
    assert report['error']
    assert 'measurement' not in report
