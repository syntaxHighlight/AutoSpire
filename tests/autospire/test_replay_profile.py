import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from autospire.cli import main
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.engine.session import EngineOptions
from autospire.publication import NativeMilestones
from autospire.rollouts.recipe_collection import RecipeEpisode, RecipeEvaluation
from autospire.rollouts.trajectory import ArchiveOutcome


def test_frozen_capture_uses_only_policy_weights_and_replay_requires_the_recorded_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.training import capture as checkpoint_capture, replay as training
    from autospire.training.checkpoint import LoadedCheckpointPolicy, save_checkpoint

    config_path = Path(__file__).with_name("fixtures") / "rloo.json"
    fields = read_config(config_path)
    configuration = TrainingConfig.from_json(fields)
    model = ModelConfig(16, 2, 4, 1, "A | A")
    catalog = "a" * 64
    weights = {"fixture": mx.array([1.0])}
    checkpoints = [
        save_checkpoint(
            tmp_path / "checkpoints", round_index, experiment_id=configuration.experiment_id(model),
            model_configuration=model.to_json(),
            vocabulary={"definitionCatalogID": catalog}, catalog_id=catalog,
            optimizer_configuration=configuration.optimizer_configuration(), weights=weights, optimizer_state={},
        )
        for round_index in (0, 1)
    ]
    initial, later = checkpoints
    assert initial.policy_id == later.policy_id
    assert initial.optimizer_id == later.optimizer_id

    async def capture(
        checkpoint: LoadedCheckpointPolicy, options: EngineOptions, output: Path, seeds: Sequence[str], lanes: int, budget: int,
        *, recording: TrainingConfig | None = None, debug_validation: bool = False,
    ) -> RecipeEvaluation:
        assert checkpoint.metadata == initial
        assert checkpoint.weights["fixture"].item() == 1.0
        output.mkdir()
        (output / "summary.json").write_text("{}\n")
        return RecipeEvaluation({}, tuple(
            RecipeEpisode(
                f"run-{index}", (), (), ArchiveOutcome("defeat", "player_death_completed"),
                NativeMilestones((1, 0, 0), (0, 0, 0)), 0, checkpoint.metadata.policy_id, catalog,
            )
            for index in range(2)
        ))

    monkeypatch.setattr(training, "_capture_checkpoint_recipes", capture)
    recording = tmp_path / "recording"
    default_training = tmp_path / "default-training.json"
    default_training.write_text(json.dumps({**fields, "trainingSeed": 1}))
    project = tmp_path / "autospire.yaml"
    project.write_text("model: missing-model.yaml\ntraining: default-training.json\n")
    record = ["record", str(initial.directory), str(recording)]
    tensor_file = initial.directory / "model.safetensors"
    moved_tensor = tensor_file.rename(tmp_path / tensor_file.name)
    assert main(["--config", str(project), *record]) == 1
    assert not recording.exists()
    assert "--training" in capsys.readouterr().err
    moved_tensor.rename(tensor_file)

    other_optimizer = tmp_path / "other-optimizer.json"
    other_optimizer.write_text(json.dumps({**fields, "learningRate": 0.1}))
    assert main([*record, "--training", str(other_optimizer)]) == 1
    assert not recording.exists()
    assert "Recording requires the checkpoint's optimizer configuration" in capsys.readouterr().err

    optimizer_file = initial.directory / "optimizer.safetensors"
    optimizer_file.write_bytes(b"corrupt")
    monkeypatch.setattr(checkpoint_capture, "_capture_checkpoint_recipes", capture)
    assert main(["--config", str(project), "collect", str(tmp_path / "archive"), "REPLAY",
                 "--checkpoint", str(initial.directory)]) == 0
    assert main([*record, "--training", str(default_training)]) == 0
    default_training.write_text(json.dumps(fields))
    matched_recording = tmp_path / "matched-recording"
    assert main(["--config", str(project), "record", str(initial.directory), str(matched_recording)]) == 0
    missing_project = tmp_path / "missing-autospire.yaml"
    assert main(["--config", str(missing_project), "replay", str(later.directory), str(matched_recording)]) == 1
    assert "Replay requires the exact checkpoint used to record the group" in capsys.readouterr().err
    assert main(["--config", str(missing_project), "replay", str(initial.directory), str(matched_recording)]) == 1
    assert "tensors do not match their digest" in capsys.readouterr().err
