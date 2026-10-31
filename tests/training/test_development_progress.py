"""Development progress observes completed trajectories without changing evaluation."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from rich.console import Console

from monitoring.terminal import TrainingUI
from tests.training.test_evaluation_workflow import setup_evaluation
from tests.training.test_flow_iql_workflow import _fixture
from training import flow_iql, game_evaluation
from training.evaluation_workflow import DevelopmentResult, run_checkpoint_evaluation
from training.flow_iql_learning import FlowIQLModel
from training.model_setup import model_config


class ProgressUI(TrainingUI):
    def __init__(self) -> None:
        self.records: list[tuple[str, float | None, float]] = []
        super().__init__(manage_signals=False)

    def record(self) -> None:
        task = self.progress.tasks[self.task]
        self.records.append((task.description, task.total, task.completed))

    def stage(self, label: str, total: float | None = None, completed: float = 0) -> None:
        super().stage(label, total, completed)
        self.record()

    def update(self, completed: float | None = None, *, advance: float | None = None) -> None:
        super().update(completed, advance=advance)
        self.record()

    def development_records(self) -> list[tuple[str, float | None, float]]:
        return [record for record in self.records if '验证' in record[0]]






def test_flow_progress_preserves_results_rng_and_partial_failure(tmp_path: Path) -> None:
    args, inputs = _fixture(tmp_path)
    data = flow_iql.bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    inputs = replace(inputs, train=(), validation=(0, 1))
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    original_rng = [np.asarray(value).copy() for value in mx.random.state]
    expected = flow_iql.evaluate(model, args, inputs, data)
    progress: list[int] = []
    boundaries: list[str] = []

    def check_memory(boundary: str) -> None:
        boundaries.append(boundary)
        if boundary == 'before_development_trajectory':
            assert progress == list(range(1, boundaries.count(boundary)))

    actual = flow_iql.evaluate(model, args, inputs, data, on_progress=progress.append,
                               check_memory=check_memory)
    assert actual.keys() == expected.keys()
    for name in expected.keys() - {'groups'}:
        value = expected[name]
        assert actual[name] == (pytest.approx(value, abs=2e-6, rel=2e-6)
                                if isinstance(value, float) else value)
    assert actual['groups'].keys() == expected['groups'].keys()
    for group, metrics in expected['groups'].items():
        assert actual['groups'][group].keys() == metrics.keys()
        for name, value in metrics.items():
            assert actual['groups'][group][name] == (pytest.approx(value, abs=2e-6, rel=2e-6)
                                                    if isinstance(value, float) else value)
    assert progress == [1, 2]
    for value, expected_rng in zip(mx.random.state, original_rng, strict=True):
        np.testing.assert_array_equal(np.asarray(value), expected_rng)
    assert model.training
    progress.clear()
    flow_iql.evaluate(model, args, replace(inputs, validation=()), data, on_progress=progress.append)
    assert progress == []

    def fail_second(boundary: str) -> None:
        if boundary == 'before_development_trajectory' and progress == [1]:
            raise RuntimeError('second trajectory failed')

    with pytest.raises(RuntimeError, match='second trajectory failed'):
        flow_iql.evaluate(model, args, inputs, data, on_progress=progress.append,
                          check_memory=fail_second)
    assert progress == [1]
    assert model.training


def test_training_and_checkpoint_entrypoints_publish_completed_trajectory_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = _fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    training_ui = ProgressUI()
    assert flow_iql.train(args, inputs, training_ui, run_hashes=('closed', 'unknown')) == 0
    records = training_ui.development_records()
    expected_stages = 3
    assert len(records) == expected_stages * 2
    for initial, completed in zip(records[::2], records[1::2], strict=True):
        assert initial[1:] == (1, 0)
        assert completed == (initial[0], 1, 1)
        assert '轨迹' in initial[0]

    checkpoint = args.output / 'checkpoints' / 'flow-iql-latest.safetensors'
    saved = checkpoint.read_bytes()
    saved_status = (args.output / 'training-status.json').read_bytes()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args:
                        pytest.fail('offline checkpoint evaluation must not prepare an engine'))
    monkeypatch.setattr(game_evaluation, 'run_games', lambda *_args, **_kwargs:
                        pytest.fail('offline checkpoint evaluation must not run games'))
    evaluation_ui = ProgressUI()
    assert flow_iql.evaluate_checkpoint(args, inputs, evaluation_ui,
                                        run_hashes=('closed', 'unknown')) == 0
    assert evaluation_ui.development_records() == [
        ('开发验证 · 轨迹', 1, 0), ('开发验证 · 轨迹', 1, 1), ('离线开发验证完成', 1, 0)]
    assert checkpoint.read_bytes() == saved
    assert (args.output / 'training-status.json').read_bytes() == saved_status


def test_checkpoint_failure_keeps_partial_development_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, policy, checkpoint, _backend = setup_evaluation(tmp_path, monkeypatch)
    ui = ProgressUI()

    def development() -> DevelopmentResult:
        ui.update(completed=1)
        raise RuntimeError('second trajectory failed')

    with pytest.raises(RuntimeError, match='second trajectory failed'):
        run_checkpoint_evaluation(args, ui, policy=policy, checkpoint=checkpoint,
                                  global_step=5, epoch=4, development=development,
                                  development_total=2)
    assert ui.development_records() == [
        ('开发验证 · 轨迹', 2, 0), ('开发验证 · 轨迹', 2, 1)]


def test_rich_render_shows_completed_development_trajectories() -> None:
    ui = TrainingUI(manage_signals=False)
    ui.stage('开发验证 · 轨迹', 227)
    ui.update(completed=2)
    stream = StringIO()
    console = Console(file=stream, width=120, color_system=None)
    console.print(ui.render())
    assert '2/227' in stream.getvalue()
    assert '开发验证' in stream.getvalue()
