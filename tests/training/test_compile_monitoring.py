"""Compile counters follow the normal training System Metrics boundary."""

from pathlib import Path

import mlx.core as mx
import pytest
from mlx.nn.layers.linear import Linear

from monitoring import tracking
from monitoring.terminal import TrainingUI
from policy.mlx_execution import Compilation, configure_execution
from tests.monitoring.test_tracking import FakeTrackio
from tests.training.test_mlx_workflow_resume import fixture
from training import flow_iql
from training.monitoring import compilation_metrics


def test_training_publishes_compile_totals_and_update_delta_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = fixture(tmp_path)
    args.trackio = True
    backend = FakeTrackio()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    updated = False

    def report(_execution: Compilation) -> dict[str, object]:
        return {'kernels': [
            {'scope': 'scene', 'traces': 3 if updated else 2,
             'trace_seconds': .5 if updated else .25},
            {'scope': 'flow', 'traces': 2 if updated else 0,
             'trace_seconds': .75 if updated else 0.},
        ]}

    def update(*_args: object, **_kwargs: object) -> dict[str, float]:
        nonlocal updated
        updated = True
        return {'flow_count': 1., 'flow_loss': 1., 'trace_positions': 1., 'trajectories': 1.}

    monkeypatch.setattr(Compilation, 'report', report)
    monkeypatch.setattr(flow_iql, 'update', update)
    assert flow_iql.train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                          stop_after_updates=1) == 130
    run = next(iter(backend.runs.values()))
    metrics = next(row for row in run.system_calls if 'performance/update_seconds' in row)
    assert metrics['compile/python_traces'] == 5
    assert metrics['compile/new_python_traces'] == 3
    assert metrics['compile/python_trace_seconds'] == 1.25
    assert metrics['compile/new_python_trace_seconds'] == 1.
    assert metrics['compile/scene/python_traces'] == 3
    assert metrics['compile/scene/new_python_traces'] == 1
    assert metrics['compile/flow/new_python_trace_seconds'] == .75
    assert metrics['compile/trace/python_traces'] == 0
    assert not any(key.startswith('compile/') for _, row in run.calls for key in row)


def test_compile_metrics_combine_online_and_target_without_device_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, target = Linear(1, 1), Linear(1, 1)
    online = configure_execution(model, 'global')
    target_execution = configure_execution(target, 'global')
    kernels: dict[int, list[dict[str, object]]] = {
        id(online): [], id(target_execution): [],
    }

    def report(execution: Compilation) -> dict[str, object]:
        return {'kernels': kernels[id(execution)]}

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail('compile monitoring performed device work or rebuilt a callable')

    monkeypatch.setattr(Compilation, 'report', report)
    for name in ('eval', 'async_eval', 'synchronize', 'compile'):
        monkeypatch.setattr(mx, name, forbidden)
    before = compilation_metrics(model, target=target)
    kernels[id(online)] = [
        {'scope': 'scene', 'traces': 2, 'trace_seconds': .5},
        {'scope': 'scene', 'traces': 1, 'trace_seconds': .25},
        {'scope': 'flow', 'traces': 3, 'trace_seconds': .25},
    ]
    kernels[id(target_execution)] = [
        {'scope': 'scene', 'traces': 1, 'trace_seconds': .25},
        {'scope': 'trace', 'traces': 2, 'trace_seconds': .5},
        {'scope': 'global', 'traces': 1, 'trace_seconds': .25},
    ]
    metrics = compilation_metrics(model, target=target, previous=before)
    assert len(metrics) == 20
    assert metrics['compile/python_traces'] == metrics['compile/new_python_traces'] == 10
    assert metrics['compile/python_trace_seconds'] == 2.
    assert metrics['compile/scene/python_traces'] == 4
    assert metrics['compile/scene/new_python_trace_seconds'] == 1.
    steady = compilation_metrics(model, target=target, previous=metrics)
    assert steady['compile/new_python_traces'] == steady['compile/new_python_trace_seconds'] == 0

    # Stage preparation invalidates online entries before taking the baseline;
    # the target's independent entries survive, so totals can decrease.
    kernels[id(online)] = []
    reset = compilation_metrics(model, target=target)
    assert reset['compile/python_traces'] == 4
    kernels[id(online)] = [{'scope': 'scene', 'traces': 1, 'trace_seconds': .125}]
    resumed = compilation_metrics(model, target=target, previous=reset)
    assert resumed['compile/python_traces'] == 5
    assert resumed['compile/new_python_traces'] == 1
    assert resumed['compile/new_python_trace_seconds'] == .125


def test_compile_disabled_has_explicit_zero_counters() -> None:
    model = Linear(1, 1)
    configure_execution(model, 'off')
    before = compilation_metrics(model)
    assert set(compilation_metrics(model, previous=before).values()) == {0.}
