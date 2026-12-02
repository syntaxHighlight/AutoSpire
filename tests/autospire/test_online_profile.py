import json
from collections.abc import Callable
from pathlib import Path

import pytest

from autospire.cli import model_main
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.json_types import JSONObject, JSONValue

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("device_memory", [False, True])
def test_online_profile_excludes_warmup_and_weights_throughput(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], device_memory: bool,
) -> None:
    pytest.importorskip("mlx.core")
    from autospire.training import online as training

    monkeypatch.setenv("COLUMNS", "80")

    async def fake_train(
        model: ModelConfig, configuration: TrainingConfig, experiment: Path, *, emit: Callable[[JSONValue], None],
    ) -> None:
        assert model.critic is not None
        assert configuration.evaluation is None
        assert configuration.fields["adaptiveRollout"] is None
        assert configuration.fields["rounds"] == 3
        assert configuration.fields["rolloutConcurrency"] == 3
        assert configuration.fields["profileDeviceMemory"] is device_memory
        assert experiment.is_dir()
        emit({
            "type": "rloo_started", "rounds": 3, "completed_rounds": 0, "groups_per_round": 1, "group_size": 4,
            "rollout_concurrency": 3, "experiment_dir": str(experiment),
        })
        for index, (decisions, wall, peak) in enumerate(((100, 100, 1000), (10, 1, 100), (20, 4, 200)), start=1):
            event: JSONObject = {
                "type": "rloo_round_committed", "round": index,
                "committed_policy_decisions": decisions, "round_wall_seconds": wall,
                "checkpoint_wall_seconds": wall / 10, "round_peak_mlx_active_bytes": peak,
                "summary": {
                    "capture_seconds": wall / 2, "update_seconds": wall * 0.3, "valid_runs": 3, "planned_runs": 4,
                    "wins": 0, "mean_progress": 0.3, "mean_within_group_score_sd": 0.2, "mean_abs_advantage": 0.1,
                    "nonzero_advantage_fraction": 0.5, "policy_loss": -0.1, "difference_loss": 0.15,
                },
            }
            if device_memory:
                event["device_phase_seconds"] = {"history_forward_evaluation": wall / 5}
            emit(event)

    monkeypatch.setattr(training, "train_configured_online", fake_train)
    fields = read_config(_CONFIGS / "training/rloo-critic.yaml")
    training_path = tmp_path / "training.json"
    original = json.dumps({
        **fields, "profileDeviceMemory": True,
        "adaptiveRollout": {"peakMLXBudgetMiB": 2048, "queueWaitBudgetMilliseconds": 2},
    })
    training_path.write_text(original, encoding="utf-8")
    experiment = tmp_path / "experiment"
    args = [
        "profile", str(_CONFIGS / "models/scene-20m-mingru-critic.yaml"), str(training_path),
        str(experiment), "--measure-rounds", "2", "--rollout-concurrency", "3",
    ]
    if device_memory:
        args.append("--device-memory")
    assert model_main(args) == 0
    report = json.loads((experiment / "profile.json").read_text(encoding="utf-8"))
    assert report["warmup_rounds"] == 1
    assert [row["round"] for row in report["measured_rounds"]] == [2, 3]
    assert report["total"]["committed_policy_decisions_per_second"] == 6
    assert report["total"]["round_peak_mlx_active_bytes"] == 200
    assert report["total"]["capture_seconds"] == 2.5
    assert report.get("device_phase_seconds") == ({"history_forward_evaluation": 1.0} if device_memory else None)
    assert training_path.read_text(encoding="utf-8") == original
    output = capsys.readouterr().out
    assert "6.00" in output
    assert "Decisions" in output
    assert "Rollout s" in output
