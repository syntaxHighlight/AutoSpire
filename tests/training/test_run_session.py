"""Monitoring lifecycle is shared while algorithm state stays with its caller."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from monitoring import tracking
from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun, read_json
from tests.monitoring.test_tracking import FakeTrackio
from training.run_session import RunSession


def session_args(output: Path) -> argparse.Namespace:
    return argparse.Namespace(output=output, trackio=True, trackio_project='fixture',
                              trackio_directory=output / 'trackio', resume=False,
                              tensorboard=False)


@dataclass
class FakeWriter:
    scalars: list[tuple[str, float, int]] = field(default_factory=list)
    closed: bool = False

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        self.scalars.append((tag, scalar_value, global_step))

    def close(self) -> None:
        self.closed = True


def test_session_owns_tracking_writer_and_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import run_session

    backend = FakeTrackio()
    writer = FakeWriter()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    monkeypatch.setattr(run_session, 'TensorBoardWriter', lambda _directory: writer)
    args = session_args(tmp_path)
    args.tensorboard = True
    ui = TrainingUI()
    ui.defer_interrupt = True

    def guide(run: TrackingRun) -> None:
        run.log_report('monitoring/guide', 'Fixture guide', step=0)

    with RunSession(args, ui, guide=guide, config={'fixture': True}) as session:
        session.tracking.log({'train/loss': 1.}, step=2)
        session.write_scalars({'train/loss': 1.}, 2)
        session.outcome = 'completed'
    assert not ui.defer_interrupt
    assert writer.closed and writer.scalars == [('train/loss', 1., 2)]
    assert session.writer is None
    assert read_json(tmp_path / 'tracking-state.json')['status'] == 'completed'
    run = backend.runs[session.tracking.backend_name]
    assert run.finished
    assert run.calls[0] == (0, {'monitoring/guide': {'markdown': 'Fixture guide'}})
    assert backend.options[0]['config'] == {'fixture': True}


@pytest.mark.parametrize(('error', 'outcome'), [
    (RuntimeError('fixture failure'), 'failed'), (KeyboardInterrupt(), 'interrupted'),
])
def test_session_exception_overrides_outcome_and_releases_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, outcome: str,
) -> None:
    backend = FakeTrackio()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    writer = FakeWriter()
    args = session_args(tmp_path)
    ui = TrainingUI()
    ui.defer_interrupt = True
    with pytest.raises(type(error)):
        with RunSession(args, ui) as session:
            session.writer = writer
            session.outcome = 'completed'
            raise error
    assert writer.closed and not ui.defer_interrupt
    assert session.outcome == outcome
    assert read_json(tmp_path / 'tracking-state.json')['status'] == outcome
    assert backend.runs[session.tracking.backend_name].finished


def test_evaluation_session_preserves_failed_training_status_and_metric_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeTrackio()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    args = session_args(tmp_path)
    with RunSession(args, TrainingUI()) as training:
        training.tracking.log({'train/loss': 1.}, step=5)
    original = read_json(tmp_path / 'tracking-state.json')
    assert original['status'] == 'failed'
    with RunSession(args, TrainingUI(), resume=True, preserve_training_status=True) as evaluation:
        evaluation.tracking.log({'validation/decoded_action_accuracy': .5}, step=5)
        evaluation.outcome = 'completed'
    resumed = read_json(tmp_path / 'tracking-state.json')
    assert resumed['status'] == 'failed'
    assert resumed['run_id'] == original['run_id']
    assert resumed['metric_steps'] == {
        'train/loss': 5, 'validation/decoded_action_accuracy': 5}


def test_session_cleans_up_when_guide_fails_during_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import run_session

    backend = FakeTrackio()
    writer = FakeWriter()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    monkeypatch.setattr(run_session, 'TensorBoardWriter', lambda _directory: writer)
    args = session_args(tmp_path)
    args.tensorboard = True

    def guide(_run: TrackingRun) -> None:
        raise RuntimeError('guide unavailable')

    with pytest.raises(RuntimeError, match='guide unavailable'):
        with RunSession(args, TrainingUI(), guide=guide):
            pytest.fail('enter unexpectedly succeeded')
    assert writer.closed
    assert all(run.finished for run in backend.runs.values())
    assert read_json(tmp_path / 'tracking-state.json')['status'] == 'failed'


def test_tensorboard_scalars_round_trip_without_loading_torch(tmp_path: Path) -> None:
    import subprocess
    import sys

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    script = '''
import argparse
import sys
from pathlib import Path
from monitoring.terminal import TrainingUI
from training.run_session import RunSession
output = Path(sys.argv[1])
args = argparse.Namespace(output=output, trackio=False, trackio_project='fixture',
                         trackio_directory=output/'trackio', resume=False, tensorboard=True)
with RunSession(args, TrainingUI()) as session:
    session.write_scalars({'train/loss': 0.75}, 7)
assert 'torch' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', script, str(tmp_path)], check=True)
    events = EventAccumulator(str(tmp_path / 'tensorboard')).Reload().Scalars('train/loss')
    assert len(events) == 1
    assert (events[0].step, events[0].value) == (7, .75)
