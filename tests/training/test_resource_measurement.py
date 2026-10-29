"""The existing resource entrypoint measures whole causal MLX updates."""

import argparse
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import mlx.core as mx
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from monitoring.terminal import TrainingUI
from policy.trace_input import PolicyStep, TraceStep
from training import analysis, resource_measurement
from training.config import parse_args
from training.data.cache import CachedTrajectories, CacheEntry
from training.data.dataset import TraceDataset


def _inputs() -> TraceDataset:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    terminal = replace(step, space=ActionSpace('terminal', {}, terminal=True), action=None)
    rows: tuple[tuple[PolicyStep, ...], ...] = ((step, terminal), (step, step))
    return TraceDataset(rows, (0, 1), (), Vocabulary.from_observations([observation]), 'probe-test')


def _args(output: Path) -> argparse.Namespace:
    return parse_args(['--measure', '--set', f'data.dataset={output.parent}',
        '--set', f'output.directory={output}', '--set', 'runtime.device=gpu',
        '--set', 'runtime.precision=fp32', '--set', 'model.scene.width=8',
        '--set', 'model.scene.heads=2', '--set', 'model.scene.query_layers=1',
        '--set', 'model.scene.summary_queries=1', '--set', 'model.trace.width=8',
        '--set', 'model.trace.layers=1', '--set', 'model.trace.repeats=1',
        '--set', 'model.flow.width=8', '--set', 'model.flow.heads=2',
        '--set', 'model.flow.layers=1', '--set', 'optimizer.name=adamw',
        '--measure-steps', '1', '--set', 'logging.trackio=false'])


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
    cached = replace(inputs, trajectories=CachedTrajectories(tmp_path, entries), trace_lengths=(1, 3))
    index, trajectory, source = analysis._longest_trajectory(cached)
    assert index == 1 and len(trajectory) == 2
    assert source == 'current_trace_length_index'
    assert requested == ['run-1']
    requested.clear()
    progress: list[int] = []
    index, _, source = analysis._longest_trajectory(
        replace(cached, trace_lengths=None), on_progress=progress.append)
    assert index == 1 and source == 'bounded_streaming_trace_length_scan'
    assert requested == ['run-0', 'run-1', 'run-1']
    assert progress == [1, 2]


@pytest.mark.parametrize(('warmup', 'steps', 'expected_calls', 'samples', 'steady'), [
    (1, 2, 3, [3., 5.], [3., 5.]), (2, 2, 4, [3., 5.], [3., 5.]),
    (0, 2, 2, [1., 3.], [3.]), (0, 1, 1, [1.], []),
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
    assert device['peak_active_bytes'] == 1000 and report['status'] == 'complete'

    def broken() -> int:
        raise RuntimeError('allocator unavailable')

    monkeypatch.setattr(mx, 'get_active_memory', broken)
    failed = resource_measurement.measure_memory(lambda: {'updated': 1}, device='gpu', interval_ms=10.)
    assert failed['status'] == 'sampling_error'
    assert failed['device']['sample_count'] == 0 and failed['device']['sampling_errors']


@pytest.mark.parametrize('optimizer', ['adamw', 'muon'])
def test_real_mlx_updates_write_statistics_without_weights_and_separate_memory_pass(
    tmp_path: Path, optimizer: str,
) -> None:
    output = tmp_path / 'measure'
    args = _args(output)
    args.optimizer = optimizer
    assert analysis.analyze(args, _inputs(), TrainingUI(manage_signals=False), measure=True) == 0
    report = json.loads((output / 'resource-measurement.json').read_text())
    measured = report['measurement']
    assert report['status'] == 'complete'
    assert report['parameter_scope'] == 'full_online_flow_iql'
    assert report['measured_policy_parameters'] < report['full_online_parameters'] == report['total_parameters']
    assert report['optimizer_parameter_scope'] == 'online.policy'
    assert sum(group['parameters'] for group in report['optimizers']) == report['trainable_parameters']
    assert report['backend'] == 'mlx' and report['compile']['mode'] == 'off'
    assert report['compile']['kernels'] == []
    assert measured['index'] == 1 and measured['trace_tokens'] == measured['trace_positions'] == 3
    assert measured['decisions'] == measured['effective_actions'] == 2
    assert measured['seconds'] == measured['timing']['seconds_median']
    assert measured['timing']['measured_updates'] == 1
    assert measured['memory']['included_in_timing'] is False
    assert measured['memory']['process_rss']['isolated_update_peak'] is False
    assert measured['runtime']['gdn_chunk_size'] == 64 and measured['runtime']['recompute']
    assert measured['scene_batches']['scene_count'] == 2
    assert measured['resources/mlx_active_bytes'] > 0
    assert sorted(path.name for path in output.iterdir()) == ['resource-measurement.json']


@pytest.mark.parametrize('failure', ['model_setup', 'selection', 'timing'])
def test_failed_measurement_replaces_old_success_and_propagates_error(
    tmp_path: Path, failure: str,
) -> None:
    output = tmp_path / 'measure'
    output.mkdir()
    destination = output / 'resource-measurement.json'
    destination.write_text('{"status":"complete","measurement":{"seconds":99}}')
    args = _args(output)
    if failure == 'model_setup':
        args.dimension = 9
    elif failure == 'selection':
        args.max_decisions = 1
    else:
        args.device = 'cpu'  # Production GDN explicitly rejects CPU execution.
    try:
        with pytest.raises((ValueError, RuntimeError)):
            analysis.analyze(args, _inputs(), TrainingUI(manage_signals=False), measure=True)
    finally:
        mx.set_default_device(mx.gpu)
    report = json.loads(destination.read_text())
    assert report['status'] == 'failed'
    assert report['phase'] == ('initializing' if failure == 'model_setup' else failure)
    assert report['error'] and 'measurement' not in report


def test_checkpointed_history_matches_full_update_gradient_with_packed_padding() -> None:
    """Checkpoint replay retains cross-chunk gradients and public padding validation."""
    import numpy as np

    from policy.mlx_gdn import GDNTrace

    mx.random.seed(51)
    model = GDNTrace(8, loops=4)
    events = mx.random.normal((1, 33, 8))
    valid = mx.array([[True] * 31 + [False] * 2])
    reset = mx.array([[True] + [False] * 14 + [True] + [False] * 17])
    weights = mx.random.normal(events.shape)

    def objective(values: mx.array, *, recompute: bool) -> mx.array:
        output, _ = model(values, reset=reset, valid=valid, chunk_size=8, recompute=recompute)
        return (output * weights).sum()

    expected_loss, expected_grad = mx.value_and_grad(lambda values: objective(values, recompute=False))(events)
    actual_loss, actual_grad = mx.value_and_grad(lambda values: objective(values, recompute=True))(events)
    np.testing.assert_allclose(float(actual_loss), float(expected_loss), atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(actual_grad), np.asarray(expected_grad), atol=5e-5, rtol=5e-4)
    np.testing.assert_array_equal(np.asarray(actual_grad[:, 31:]), 0)
    invalid = mx.array([[True, False, True] + [False] * 30])
    with pytest.raises(ValueError, match='padding must follow'):
        model(events, valid=invalid, chunk_size=8, recompute=True)


def test_scene_checkpoint_groups_match_independent_scenes_and_parameter_gradients() -> None:
    import numpy as np
    from mlx.nn.utils import value_and_grad
    from mlx.utils import tree_flatten

    from policy.mlx_model import MLXPolicy
    from policy.mlx_scene import QuerySceneEncoder
    from training.model_setup import model_config

    inputs = _inputs()
    args = _args(Path('/private/tmp/unused-resource-test'))
    model = MLXPolicy(inputs.vocabulary, model_config(args))
    rows = model.prepare_trajectories([inputs.trajectories[1]])[0]
    arrays = [row.array_scene for row in rows]
    references = [row.space.structure.references for row in rows]

    def objective(encoder: QuerySceneEncoder, *, recompute: bool) -> mx.array:
        # Public encoding with a one-scene budget forces independent groups.
        encoded = encoder.encode_many(arrays, references, max_scenes=1, recompute=recompute)
        return sum((scene.summary.square().sum() + scene.objects.square().sum()
                    for scene in encoded), mx.array(0.))

    expected, reference = value_and_grad(model.scene, lambda encoder: objective(encoder, recompute=False))(model.scene)
    actual, gradients = value_and_grad(model.scene, lambda encoder: objective(encoder, recompute=True))(model.scene)
    np.testing.assert_allclose(float(actual), float(expected), atol=2e-5, rtol=2e-4)
    actual_leaves: list[tuple[str, mx.array]] = []
    expected_leaves: list[tuple[str, mx.array]] = []
    tree_flatten(gradients, destination=actual_leaves)
    tree_flatten(reference, destination=expected_leaves)
    assert [name for name, _ in actual_leaves] == [name for name, _ in expected_leaves]
    for (_, left), (_, right) in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=5e-5, rtol=5e-4)


def test_public_analysis_counts_the_same_full_online_model_as_training(tmp_path: Path) -> None:
    from policy.flow_iql import FlowIQLModel
    from policy.parameters import parameter_metadata
    from training.model_setup import model_config

    args = _args(tmp_path / 'analyze')
    inputs = _inputs()
    expected = parameter_metadata(FlowIQLModel(inputs.vocabulary, model_config(args)))
    assert analysis.analyze(args, inputs, TrainingUI(manage_signals=False)) == 0
    report = json.loads((args.output / 'parameters.json').read_text())
    assert report['parameter_scope'] == 'full_online_flow_iql'
    assert report['total_parameters'] == report['full_online_parameters'] == expected['total_parameters']
    assert report['modules'] == expected['modules']
    assert report['optimizer_parameter_scope'] == 'full_online_flow_iql'
    assert sum(group['parameters'] for group in report['optimizers']) == report['trainable_parameters']
