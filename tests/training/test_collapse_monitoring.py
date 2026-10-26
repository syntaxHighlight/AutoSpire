"""Sparse head diagnostics follow successful optimizer updates and learning clocks."""

from collections.abc import Mapping
from pathlib import Path

import pytest
import torch

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun
from policy.scene_trace import PolicyStep, SceneTracePolicy
from tests.training.test_autonomous_metrics import RecordingTracking
from tests.training.test_value_training import _case
from training import trainer
from training.config import parse_args
from training.data.dataset import TraceDataset
from training.monitoring import log_training_metrics


def test_collapse_metrics_use_learning_clock_and_skip_unsuccessful_updates(tmp_path: Path) -> None:
    tracking = RecordingTracking(tmp_path)
    metrics = {'collapse/source/count': 3., 'collapse/source/normalized_entropy': 1.,
               'train/update_seconds': 0.5}
    log_training_metrics(tracking, metrics, step=20)
    assert tracking.curves == [{key: value for key, value in metrics.items()
                                if key.startswith('collapse/')}]
    assert tracking.system == [{'progress/updates': 20, 'performance/update_seconds': 0.5}]
    log_training_metrics(tracking, metrics, step=20, updated=False)
    assert len(tracking.curves) == 1
    assert not any(key.startswith('collapse/') for key in tracking.system[-1])


def test_sampling_frequency_continues_across_resume_and_skipped_updates() -> None:
    assert [step + 1 for step in range(65) if trainer.sample_action_head_collapse(step)] == [20, 40, 60]
    # A skipped update leaves the checkpoint's successful-update count unchanged.
    assert trainer.sample_action_head_collapse(19)
    assert trainer.sample_action_head_collapse(19)
    assert not trainer.sample_action_head_collapse(20)


def test_training_samples_all_microbatches_only_at_successful_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, traces = _case()
    trajectories = (traces[2],) * 44
    inputs = TraceDataset(trajectories, tuple(range(44)), (), model.vocabulary, 'collapse-fixture')
    calls: list[bool] = []
    logged: list[tuple[int, bool, dict[str, float]]] = []

    def fake_update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
                    microbatches: list[list[tuple[PolicyStep, ...]]], *,
                    track_collapse: bool = False) -> dict[str, float | int]:
        calls.append(track_collapse)
        assert len(microbatches) == 2
        updated = len(calls) != 20
        for optimizer in optimizers:
            optimizer.step()
        details: dict[str, float | int] = dict(
            loss=0., loss_sum=0., effective_actions=0, value_loss_sum=0.,
            value_count=0, value_position_count=0, action_loss=0., value_loss=0.,
            grad_norm=0., updated=int(updated))
        if track_collapse and updated:
            details['collapse/source/count'] = 2
            details['collapse/target/count'] = 0
        return details

    def record(tracking: TrackingRun, metrics: Mapping[str, float], *,
               step: int, updated: bool = True) -> None:
        logged.append((step, updated, dict(metrics)))

    monkeypatch.setattr(trainer, 'update', fake_update)
    monkeypatch.setattr(trainer, 'log_training_metrics', record)
    args = parse_args([
        '--set', f'data.dataset={tmp_path}', '--set', f'output.directory={tmp_path / "run"}',
        '--set', 'runtime.device=cpu', '--set', 'runtime.precision=fp32',
        '--set', 'evaluation.enabled=false', '--set', 'logging.tensorboard=false',
        '--set', 'logging.trackio=false', '--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'training.batching.length_bucket_size=0',
        '--set', 'training.batching.max_padded_tokens=0',
        '--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=2', '--set', 'model.scene.width=8',
        '--set', 'model.scene.heads=2', '--set', 'model.scene.layers=1',
        '--set', 'model.scene.summary_tokens=2', '--set', 'model.trace.layers=1',
        '--set', 'model.trace.sdpa.heads=2',
    ])
    with TrainingUI(manage_signals=False) as ui:
        assert trainer.train(args, inputs, ui) == 0
    assert len(calls) == 22
    assert [index + 1 for index, sampled in enumerate(calls) if sampled] == [20, 21]
    sampled_logs = [(step, updated) for step, updated, metrics in logged
                    if any(key.startswith('collapse/') for key in metrics)]
    assert sampled_logs == [(20, True)]
