from collections.abc import Sequence
from pathlib import Path

import pytest

from autospire.cli import model_main
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.engine.session import EngineOptions
from autospire.publication import NativeMilestones
from autospire.rollouts.recipe_collection import RecipeEpisode, RecipeEvaluation
from autospire.rollouts.trajectory import ArchiveOutcome

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_replay_requires_the_recorded_round_even_with_identical_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.training import replay as training
    from autospire.training.checkpoint import LoadedCheckpoint, save_checkpoint

    config_path = _CONFIGS / "training/rloo.json"
    configuration = TrainingConfig.from_json(read_config(config_path))
    model = ModelConfig(16, 2, 4, 1, "A | A").to_json()
    catalog = "a" * 64
    weights = {"fixture": mx.array([1.0])}
    checkpoints = [
        save_checkpoint(
            tmp_path / "checkpoints", round_index, experiment_id="same-experiment", model_configuration=model,
            vocabulary={"definitionCatalogID": catalog}, catalog_id=catalog,
            optimizer_configuration=configuration.optimizer_configuration(), weights=weights, optimizer_state={},
        )
        for round_index in (0, 1)
    ]
    initial, later = checkpoints
    assert initial.policy_id == later.policy_id
    assert initial.optimizer_id == later.optimizer_id

    async def capture(
        checkpoint: LoadedCheckpoint, options: EngineOptions, output: Path, seeds: Sequence[str], lanes: int, budget: int,
        *, recording: TrainingConfig | None = None, debug_validation: bool = False,
    ) -> RecipeEvaluation:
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
    assert model_main(["record", str(initial.directory), str(config_path), str(recording)]) == 0
    assert model_main(["replay", str(later.directory), str(recording)]) == 1
    assert "Replay requires the exact checkpoint used to record the group" in capsys.readouterr().err
