import io
import sys

import pytest

from autospire.json_types import JSONObject
from autospire.training.console import TrainingConsole

_START: JSONObject = {
    "type": "rloo_started", "rounds": 3, "completed_rounds": 1, "groups_per_round": 2,
    "group_size": 4, "rollout_concurrency": 4, "experiment_dir": "output/[trial]",
}


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_training_console_only_renders_to_terminal_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")

    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        print('{"type":"rloo_round_started"}', flush=True)
        console.handle({"type": "rloo_rollout_progress", "round": 2, "completed_runs": 8, "planned_runs": 8})
        console.handle({"type": "rloo_update_started", "round": 2, "valid_runs": 7, "mean_progress": 0.6})
        console.handle({
            "type": "rloo_round_committed", "round": 2,
            "summary": {
                "planned_runs": 8, "valid_runs": 7, "wins": 2, "mean_progress": 0.6,
                "mean_within_group_score_sd": 0.2, "mean_abs_advantage": 0.19,
                "nonzero_advantage_fraction": 0.75, "policy_loss": -0.01, "difference_loss": 0.015,
                "capture_seconds": 20.1, "update_seconds": 6.2, "learning_rate": 0.005, "adamw_learning_rate": 0,
            },
        })
        console.handle({"type": "rloo_evaluation_started", "round": 2, "attempts": 3})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "attempts": 3, "verified_terminal_runs": 0,
            "wins": 0, "mean_remaining_progress": None,
        })

    output = stderr.getvalue()
    assert "1/3 rounds complete" in output
    assert "Experiment output/[trial]" in output
    assert "Round 2/3 · Rollouts 0/8" in output
    assert "Round 2/3 · Updating model" in output
    assert output.count("Round 2/3 · 7/8 valid · wins 2 · mean progress 0.600") == 1
    assert "nonzero 75.0%" in output
    assert "learning rate 0.005" in output
    assert "AdamW rate 0" in output
    assert "Round 2/3 · Evaluating" in output
    assert output.count("Round 2/3 evaluation · 0/3 verified · wins 0 · mean progress n/a") == 1
    assert stdout.getvalue() == '{"type":"rloo_round_started"}\n'


def test_training_console_is_silent_when_redirected(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("FORCE_COLOR", "1")

    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})

    assert stderr.getvalue() == ""
