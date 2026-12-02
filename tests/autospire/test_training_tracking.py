from concurrent.futures import ThreadPoolExecutor
from threading import Event

from pytest import CaptureFixture, MonkeyPatch

from autospire.json_types import JSONObject
from autospire.training import tracking as training_tracking
from autospire.training.tracking import (
    TrainingTracking,
    _evaluation_metrics,
    _round_metrics,
)


class _RecordingRun:
    def __init__(self, log_error: OSError | None = None) -> None:
        self.records: list[tuple[int, dict[str, int | float]]] = []
        self.finished = 0
        self.log_error = log_error

    def log(self, metrics: dict[str, int | float], *, step: int) -> None:
        self.records.append((step, metrics))
        if self.log_error is not None:
            raise self.log_error

    def finish(self) -> None:
        self.finished += 1


def _round(step: int) -> JSONObject:
    return {"type": "rloo_round_committed", "round": step, "summary": {"policy_loss": -0.125}}


def _evaluation(step: int) -> JSONObject:
    return {"type": "rloo_evaluation", "round": step, "verified_terminal_runs": 2, "known_scores": 1,
            "wins": 1, "act1_boss_wins": 1}


def test_tracking_starts_lazily_and_logs_training_and_evaluation_at_the_same_step(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str],
) -> None:
    started: JSONObject = {"type": "rloo_started", "experiment_id": "test-experiment"}
    starts: list[JSONObject] = []
    run = _RecordingRun()

    def start(event: JSONObject) -> _RecordingRun:
        starts.append(event)
        print("local writer initialized")
        return run

    monkeypatch.setattr(training_tracking, "_start_run", start)
    with TrainingTracking() as tracking:
        tracking.handle({"type": "rloo_rollout_progress", "round": 4})
        tracking.handle(_round(4))
        assert starts == [] and run.records == []
        tracking.handle(started)
        tracking.handle(_round(4))
        tracking.handle(_evaluation(4))
        assert run.finished == 0

    assert starts == [started]
    assert run.records == [
        (4, {"train/policy_loss": -0.125}),
        (4, {"eval/verified_terminal_runs": 2, "eval/known_scores": 1, "eval/wins": 1,
             "eval/act1_boss_wins": 1, "eval/win_rate": 0.5, "eval/act1_boss_win_rate": 1.0}),
    ]
    assert run.finished == 1
    output = capsys.readouterr()
    assert not output.out
    assert output.err == "local writer initialized\n"


def test_tracking_reports_start_failure_once(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str],
) -> None:
    attempts = 0

    def unavailable(event: JSONObject) -> _RecordingRun:
        nonlocal attempts
        attempts += 1
        raise OSError("cannot open tracking database")

    monkeypatch.setattr(training_tracking, "_start_run", unavailable)
    with TrainingTracking() as tracking:
        tracking.handle({"type": "rloo_started"})
        tracking.handle(_round(1))
        tracking.handle(_evaluation(1))

    output = capsys.readouterr()
    assert attempts == 1
    assert not output.out
    assert output.err.count("Trackio:") == 1
    assert "cannot open tracking database" in output.err


def test_tracking_stops_logging_after_write_failure_and_finishes_the_run(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str],
) -> None:
    run = _RecordingRun(OSError("cannot append tracking record"))

    def start(event: JSONObject) -> _RecordingRun:
        return run

    monkeypatch.setattr(training_tracking, "_start_run", start)
    with TrainingTracking() as tracking:
        tracking.handle({"type": "rloo_started"})
        tracking.handle(_round(1))
        tracking.handle(_evaluation(1))
        tracking.handle(_round(2))

    output = capsys.readouterr()
    assert run.records == [(1, {"train/policy_loss": -0.125})]
    assert run.finished == 1
    assert not output.out
    assert output.err.count("Trackio:") == 1
    assert "cannot append tracking record" in output.err


def test_tracking_delivers_queued_events_before_finish_without_blocking_training(
    monkeypatch: MonkeyPatch,
) -> None:
    first_write_started = Event()
    release_first_write = Event()
    deliveries: list[int | str] = []

    class BlockingRun:
        def log(self, metrics: dict[str, int | float], *, step: int) -> None:
            if step == 1:
                first_write_started.set()
                release_first_write.wait()
            deliveries.append(step)

        def finish(self) -> None:
            deliveries.append("finished")

    monkeypatch.setattr(training_tracking, "_start_run", lambda event: BlockingRun())
    with ThreadPoolExecutor(max_workers=1) as trainer, TrainingTracking() as tracking:
        tracking.handle({"type": "rloo_started"})
        try:
            first = trainer.submit(tracking.handle, _round(1))
            assert first_write_started.wait(timeout=5)
            first.result(timeout=5)
            trainer.submit(tracking.handle, _evaluation(2)).result(timeout=5)
            assert deliveries == []
        finally:
            release_first_write.set()

    assert deliveries == [1, 2, "finished"]


def test_evaluation_boss_rate_uses_only_runs_with_known_progress() -> None:
    metrics = _evaluation_metrics({"verified_terminal_runs": 2, "known_scores": 1, "wins": 1, "act1_boss_wins": 1})
    assert metrics["eval/win_rate"] == 0.5
    assert metrics["eval/act1_boss_win_rate"] == 1.0


def test_tracking_reports_effective_rates_and_phase_critic_metrics() -> None:
    metrics = _round_metrics({"summary": {
        "gradient_norm": 2.0, "clip_scale": 0.5, "learning_rate": 0.0, "adamw_learning_rate": 0.001,
        "critic_combat_value_loss": 0.5, "critic_combat_explained_variance": None, "critic_combat_decisions": 15,
        "critic_between_combat_value_loss": 0.75, "critic_between_combat_explained_variance": -0.1,
        "critic_between_combat_decisions": 3,
    }})
    assert metrics == {
        "train/gradient_norm": 2.0, "train/clip_scale": 0.5, "train/learning_rate": 0.0,
        "train/adamw_learning_rate": 0.001, "train/critic_combat_value_loss": 0.5, "train/critic_combat_decisions": 15,
        "train/critic_between_combat_value_loss": 0.75, "train/critic_between_combat_explained_variance": -0.1,
        "train/critic_between_combat_decisions": 3,
    }
