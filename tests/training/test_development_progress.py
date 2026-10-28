"""Development progress observes completed trajectories without changing evaluation."""

from collections.abc import Iterator
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
import torch
from rich.console import Console

from monitoring.terminal import TrainingUI
from policy.scene_trace import PolicyStep, TraceMemory
from tests.training.test_evaluation_metrics import metric_examples, metric_policy
from tests.training.test_evaluation_workflow import setup_evaluation
from tests.training.test_flow_iql_workflow import _fixture, _JournaledGames
from training import flow_iql, game_evaluation, trainer
from training.evaluation_workflow import DevelopmentResult, run_checkpoint_evaluation
from training.flow_iql_learning import FlowIQLModel
from training.imitation_learning import evaluate as evaluate_imitation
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


def test_imitation_progress_is_streamed_and_preserves_results_and_rng() -> None:
    steps = metric_examples()
    model = metric_policy(steps)
    trajectories = ((steps[0], steps[-1]), (steps[1],), (steps[-1],))
    expected = evaluate_imitation(model, iter(trajectories))
    original_rng = torch.get_rng_state().clone()
    progress: list[int] = []

    def stream() -> Iterator[tuple[PolicyStep, ...]]:
        for index, trajectory in enumerate(trajectories):
            assert progress == list(range(1, index + 1))
            yield trajectory

    actual = evaluate_imitation(model, stream(), on_progress=progress.append)
    assert actual == expected
    assert progress == [1, 2, 3]  # The terminal-only trajectory is fully processed too.
    torch.testing.assert_close(torch.get_rng_state(), original_rng, rtol=0, atol=0)
    progress.clear()
    evaluate_imitation(model, (), on_progress=progress.append)
    assert progress == []


def test_imitation_failure_does_not_advance_unfinished_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = metric_examples()
    model = metric_policy(steps)
    encode = model.encode
    calls = 0

    def failing_encode(trajectories: list[tuple[PolicyStep, ...]]) -> TraceMemory:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('second trajectory failed')
        return encode(trajectories)

    monkeypatch.setattr(model, 'encode', failing_encode)
    progress: list[int] = []
    with pytest.raises(RuntimeError, match='second trajectory failed'):
        evaluate_imitation(model, ((steps[0],), (steps[1],)), on_progress=progress.append)
    assert progress == [1]


def test_flow_progress_preserves_results_rng_and_partial_failure(tmp_path: Path) -> None:
    args, inputs = _fixture(tmp_path)
    data = flow_iql.bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    inputs = replace(inputs, train=(), validation=(0, 1))
    torch.set_num_threads(1)
    model = FlowIQLModel(model_config(args, inputs.vocabulary))
    original_rng = torch.get_rng_state().clone()
    expected = flow_iql.evaluate(model, args, inputs, data)
    progress: list[int] = []
    boundaries: list[str] = []

    def check_memory(boundary: str) -> None:
        boundaries.append(boundary)
        if boundary == 'before_development_trajectory':
            assert progress == list(range(1, boundaries.count(boundary)))

    actual = flow_iql.evaluate(model, args, inputs, data, on_progress=progress.append,
                               check_memory=check_memory)
    assert actual == expected
    assert progress == [1, 2]
    torch.testing.assert_close(torch.get_rng_state(), original_rng, rtol=0, atol=0)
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


@pytest.mark.parametrize('algorithm', ['flow', 'imitation'])
def test_training_and_checkpoint_entrypoints_publish_completed_trajectory_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, algorithm: str,
) -> None:
    args, inputs = _fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    training_ui = ProgressUI()
    if algorithm == 'flow':
        assert flow_iql.train(args, inputs, training_ui, run_hashes=('closed', 'unknown')) == 0
    else:
        args.action_mode, args.workflow, args.epochs = 'autoregressive', 'imitation', 1
        assert trainer.train(args, inputs, training_ui) == 0
    records = training_ui.development_records()
    expected_stages = 3 if algorithm == 'flow' else 1
    assert len(records) == expected_stages * 2
    for initial, completed in zip(records[::2], records[1::2], strict=True):
        assert initial[1:] == (1, 0)
        assert completed == (initial[0], 1, 1)
        assert '轨迹' in initial[0]

    checkpoint = args.output / 'checkpoints' / (
        'flow-iql-latest.pt' if algorithm == 'flow' else 'trace-latest.pt')
    saved = checkpoint.read_bytes()
    saved_status = (args.output / 'training-status.json').read_bytes()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    monkeypatch.setattr(game_evaluation, 'run_games', _JournaledGames().run)
    evaluation_ui = ProgressUI()
    if algorithm == 'flow':
        assert flow_iql.evaluate_checkpoint(args, inputs, evaluation_ui,
                                            run_hashes=('closed', 'unknown')) == 0
    else:
        assert trainer.evaluate_checkpoint(args, inputs, evaluation_ui) == 0
    assert evaluation_ui.development_records() == [
        ('开发验证 · 轨迹', 1, 0), ('开发验证 · 轨迹', 1, 1)]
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
