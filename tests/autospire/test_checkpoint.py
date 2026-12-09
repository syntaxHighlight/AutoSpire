import errno
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from autospire.config import MOONLIGHT_MUON_KIND, ModelConfig, TrainingConfig, read_config
from autospire.json_types import JSONObject, json_object
from autospire.training import checkpoint
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointExistsError,
    CheckpointMetadata,
    ExperimentLock,
    ExperimentLockedError,
    load_checkpoint,
    load_latest_checkpoint,
    prune_checkpoints,
    read_checkpoint_metadata,
    save_checkpoint,
)

MODEL: JSONObject = ModelConfig(16, 2, 4, 1, "A | B").to_json()
_RLOO_FIXTURE = Path(__file__).with_name("fixtures") / "rloo.json"
OPTIMIZER: JSONObject = {"kind": MOONLIGHT_MUON_KIND, "learningRate": 0.01, "weightDecay": 0.01}
VOCABULARY: JSONObject = {
    "recipeVocabularyID": "vocab-fp-1",
    "tableSize": 5000,
    "criticMoveVocabularyID": "move-fp-1",
    "criticMoveCount": 12,
}


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def write(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode("utf-8"))

    def load(path: Path) -> dict[str, object]:
        data = path.read_bytes()
        if data != path.name.encode("utf-8"):
            raise CheckpointError(f"Could not load checkpoint tensors: {path}")
        return {}

    monkeypatch.setattr(checkpoint, "_write_arrays", write)
    monkeypatch.setattr(checkpoint, "_load_arrays", load)


def _publish_without_tensors(
    directory: Path, completed_rounds: int, *, optimizer_updates: int = 0, curriculum_state: JSONObject | None = None,
) -> CheckpointMetadata:
    return save_checkpoint(
        directory, completed_rounds, model_configuration=MODEL, vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
        optimizer_updates=optimizer_updates, curriculum_state=curriculum_state,
        online_policy_id=f"session:{optimizer_updates}",
    )


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_persists_optimizer_updates_and_optional_curriculum_state(tmp_path: Path) -> None:
    state: JSONObject = {"sample_counts": {"seed-1": 2}, "promotions": [1]}
    saved = _publish_without_tensors(tmp_path, 4, optimizer_updates=2, curriculum_state=state)
    loaded = read_checkpoint_metadata(tmp_path, 4)
    assert loaded == saved
    assert loaded.optimizer_updates == 2
    assert loaded.curriculum_state == state
    assert loaded.online_policy_id == "session:2"

    without_state = _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 1).curriculum_state is None
    assert "curriculum_state" not in json.loads((without_state.directory / "checkpoint.json").read_bytes())

    path = saved.directory / "checkpoint.json"
    manifest = json.loads(path.read_bytes())
    manifest["curriculum_state"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 4)


def test_experiment_lock_is_exclusive_and_released_on_exception(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    with pytest.raises(RuntimeError, match="exercise exception"):
        with ExperimentLock(experiment):
            with pytest.raises(ExperimentLockedError):
                with ExperimentLock(experiment):
                    pytest.fail("concurrent trainer acquired the same lock")
            raise RuntimeError("exercise exception")
    with ExperimentLock(experiment):
        assert (experiment / "train.lock").is_file()


def test_experiment_lock_rejects_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other"
    target.write_bytes(b"original")
    (tmp_path / "train.lock").symlink_to(target)
    with pytest.raises(OSError) as caught:
        with ExperimentLock(tmp_path):
            pytest.fail("trainer acquired a symlink lock")
    assert caught.value.errno in (errno.ELOOP, errno.EMLINK)
    assert target.read_bytes() == b"original"


@pytest.mark.usefixtures("stub_tensor_io")
def test_failed_publish_leaves_last_round_and_no_leftover_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _publish_without_tensors(tmp_path, 0)

    def fail_replace(source: Path, destination: Path) -> None:
        assert (source / "checkpoint.json").is_file()
        assert destination.name == "round-1"
        raise OSError(errno.EIO, "simulated rename failure")

    with monkeypatch.context() as context:
        context.setattr(checkpoint.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated rename failure"):
            _publish_without_tensors(tmp_path, 1)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-0"]
    assert read_checkpoint_metadata(tmp_path, 0) == original
    assert _publish_without_tensors(tmp_path, 1).completed_rounds == 1
    with pytest.raises(CheckpointExistsError):
        _publish_without_tensors(tmp_path, 1)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_checkpoints_removes_only_earlier_rounds(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    current = _publish_without_tensors(tmp_path, 2)
    _publish_without_tensors(tmp_path, 3)
    note = tmp_path / "notes.txt"
    note.write_text("keep")

    prune_checkpoints(current)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["notes.txt", "round-2", "round-3"]
    assert read_checkpoint_metadata(tmp_path, 2) == current

    # Pruning again with no earlier rounds is a no-op.
    prune_checkpoints(current)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["notes.txt", "round-2", "round-3"]


@pytest.mark.usefixtures("stub_tensor_io")
def test_save_checkpoint_overwrite_restores_backup_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = save_checkpoint(
        tmp_path, 1, model_configuration=MODEL, vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
        optimizer_updates=1, online_policy_id="session:original", evaluated_round=0,
    )
    real_replace = checkpoint.os.replace
    failed_once = False

    def fail_stage_replace(source: Path, destination: Path) -> None:
        nonlocal failed_once
        if not failed_once and source.name.startswith(".checkpoint-") and destination.name == "round-1":
            failed_once = True
            raise OSError(errno.EIO, "simulated overwrite failure")
        real_replace(source, destination)

    with monkeypatch.context() as context:
        context.setattr(checkpoint.os, "replace", fail_stage_replace)
        with pytest.raises(OSError, match="simulated overwrite failure"):
            save_checkpoint(
                tmp_path, 1, model_configuration=MODEL, vocabulary=VOCABULARY,
                optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
                optimizer_updates=1, online_policy_id="session:updated", evaluated_round=1,
                overwrite=True,
            )

    assert failed_once
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-1"]
    assert read_checkpoint_metadata(tmp_path, 1) == original


@pytest.mark.usefixtures("stub_tensor_io")
def test_changing_dotnet_rounds_or_learning_rate_resumes_cleanly(tmp_path: Path) -> None:
    fields = read_config(_RLOO_FIXTURE)
    engine = json_object(fields["engine"], "engine")
    initial_training = TrainingConfig.from_json(fields)
    saved = save_checkpoint(
        tmp_path, 2,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
        optimizer_configuration=initial_training.optimizer_configuration(),
        weights={},
        optimizer_state={},
        optimizer_updates=2,
    )

    # Cross-machine / schedule adjustments do not block resume.
    updated_training = TrainingConfig.from_json({
        **fields,
        "rounds": 512,
        "learningRate": 0.0001,
        "engine": {**engine, "dotnet": "/usr/local/bin/dotnet", "timeoutSeconds": 240},
    })
    resumed = load_latest_checkpoint(
        tmp_path,
        model_configuration=MODEL,
        optimizer_kind=str(updated_training.optimizer_configuration()["kind"]),
        vocabulary=VOCABULARY,
    )
    assert resumed is not None
    assert resumed.metadata == saved

    # Persisting evaluated_round on the same round with overwrite=True replaces atomically without error.
    evaluated = save_checkpoint(
        tmp_path, 2,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
        optimizer_configuration=initial_training.optimizer_configuration(),
        weights={},
        optimizer_state={},
        optimizer_updates=2,
        evaluated_round=2,
        overwrite=True,
    )
    assert evaluated.evaluated_round == 2
    assert read_checkpoint_metadata(tmp_path, 2).evaluated_round == 2


@pytest.mark.usefixtures("stub_tensor_io")
def test_compatibility_checks_report_exact_differing_fields(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 0)

    with pytest.raises(CheckpointError, match=r"model configuration mismatch.*width.*16.*32"):
        load_checkpoint(tmp_path, 0, model_configuration={**MODEL, "width": 32})

    with pytest.raises(CheckpointError, match=r"model configuration mismatch.*critic\.layers"):
        load_checkpoint(tmp_path, 0, model_configuration={**MODEL, "critic": {"layers": 2}})

    with pytest.raises(CheckpointError, match=r"optimizer kind mismatch.*moonlight-muon.*adam"):
        load_checkpoint(tmp_path, 0, optimizer_kind="adam")

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*recipeVocabularyID"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "recipeVocabularyID": "vocab-fp-2"})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*tableSize"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "tableSize": 5001})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*criticMoveCount"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "criticMoveCount": 13})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*criticMoveVocabularyID"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "criticMoveVocabularyID": "move-fp-2"})


@pytest.mark.usefixtures("stub_tensor_io")
def test_latest_ignores_abandoned_stages(tmp_path: Path) -> None:
    stage = tmp_path / ".checkpoint-abandoned"
    stage.mkdir()
    assert load_latest_checkpoint(tmp_path) is None
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 0).completed_rounds == 0
    latest = load_latest_checkpoint(tmp_path)
    assert latest is not None and latest.metadata.completed_rounds == 1


@pytest.mark.metal
def test_mlx_checkpoint_resumes_moonlight_muon_update_exactly(tmp_path: Path) -> None:
    from mlx import core as mx
    from mlx import optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    from autospire.training.optimizing import MoonlightMuon

    configuration: JSONObject = {"kind": MOONLIGHT_MUON_KIND, "learningRate": 0.01, "weightDecay": 0.01}

    def make_optimizer() -> optim.Optimizer:
        return optim.MultiOptimizer(
            [MoonlightMuon(0.01, weight_decay=0.01), optim.AdamW(0.01, weight_decay=0.01)],
            [lambda name, _: name == "weight"],
        )

    weights = {"bias": mx.array([0.1, -0.2]), "weight": mx.array([[1.0, 2.0], [3.0, 4.0]])}
    gradients = {"bias": mx.array([0.07, -0.03]), "weight": mx.full((2, 2), 0.25)}
    optimizer = make_optimizer()

    def save_round(current: int, tensors: dict[str, mx.array]) -> CheckpointMetadata:
        return save_checkpoint(
            tmp_path, current, model_configuration=MODEL, vocabulary=VOCABULARY,
            optimizer_configuration=configuration, weights=tensors,
            optimizer_state=dict(tree_flatten(optimizer.state)),
            optimizer_updates=current,
        )

    save_round(0, weights)
    optimizer.update(weights, gradients)
    trained = save_round(1, weights)
    with pytest.raises(CheckpointExistsError):
        save_round(1, weights)

    latest = load_latest_checkpoint(
        tmp_path, model_configuration=MODEL, optimizer_kind=MOONLIGHT_MUON_KIND, vocabulary=VOCABULARY,
    )
    assert latest is not None
    assert latest.metadata == trained
    restored_optimizer = make_optimizer()
    restored_optimizer.state = tree_unflatten(list(latest.optimizer_state.items()))
    optimizer.update(weights, gradients)
    restored_optimizer.update(latest.weights, gradients)
    assert all(mx.array_equal(weights[key], latest.weights[key]).item() for key in weights)
    expected_state = dict(tree_flatten(optimizer.state))
    observed_state = dict(tree_flatten(restored_optimizer.state))
    assert expected_state.keys() == observed_state.keys()
    assert all(mx.array_equal(expected_state[key], observed_state[key]).item() for key in expected_state)

    (trained.directory / "optimizer.safetensors").write_bytes(b"corrupt")
    with pytest.raises(CheckpointError, match="Could not load checkpoint tensors"):
        load_checkpoint(tmp_path, 1)
