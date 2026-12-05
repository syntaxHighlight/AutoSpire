from dataclasses import replace
from pathlib import Path

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.training.checkpoint import CheckpointMetadata
from autospire.training.curriculum import CurriculumObservation, CurriculumState


@pytest.mark.metal
@pytest.mark.parametrize("adaptive_roles", [False, True])
def test_resume_curriculum_recovers_observations_and_the_current_promotion(tmp_path: Path, adaptive_roles: bool) -> None:
    pytest.importorskip("mlx.core")
    from autospire.training import online

    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutCharacters": ["Ironclad", "Silent"],
        "curriculum": {"promotionWinRate": 0.5, "consecutivePasses": 1,
                       "roleSampling": {"groupsPerWindow": 2} if adaptive_roles else None},
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01"]},
    })
    observed = CurriculumState.initial(configuration).observe([
        CurriculumObservation(RunTarget("CHARACTER.IRONCLAD", 0), 2, 8, 16.0),
        CurriculumObservation(RunTarget("CHARACTER.SILENT", 0), 0, 8, 7.0),
    ])
    evaluated = CheckpointMetadata(
        directory=tmp_path / "checkpoints" / "round-2", completed_rounds=2, experiment_id="experiment",
        policy_id="policy-2", optimizer_id="optimizer-2", catalog_id="catalog", model_configuration={},
        vocabulary={}, optimizer_configuration={}, weights_sha256="weights", optimizer_sha256="optimizer",
        optimizer_updates=2, curriculum_state=observed.to_json(),
    )
    assert online._resume_curriculum(tmp_path, evaluated, configuration) == (observed, 0)
    advanced = observed.advance({"Ironclad": (1, 1, 1), "Silent": (0, 1, 1)})
    record = online._curriculum_record(tmp_path, 2)
    record.parent.mkdir()
    online._write_json(record, {**online._curriculum_checkpoint(evaluated), "progress": advanced.progress_json()})

    resumed, round_number = online._resume_curriculum(tmp_path, evaluated, configuration)
    assert round_number == 2
    assert resumed == advanced
    assert resumed.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    with pytest.raises(ValueError, match="disagrees with the evaluated checkpoint"):
        online._resume_curriculum(tmp_path, replace(evaluated, policy_id="other-policy"), configuration)

    later = advanced.observe([CurriculumObservation(RunTarget("CHARACTER.IRONCLAD", 1), 3, 8, 13.0)])
    pending = replace(evaluated, completed_rounds=4, directory=evaluated.directory.with_name("round-4"),
                      curriculum_state=later.to_json())
    assert online._resume_curriculum(tmp_path, pending, configuration) == (later, 0)
