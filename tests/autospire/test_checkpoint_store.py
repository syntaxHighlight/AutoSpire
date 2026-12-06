import hashlib
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from autospire.cli import main
from autospire.identity import content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.training import checkpoint, checkpoint_store
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    save_checkpoint,
)
from autospire.training.checkpoint_store import CheckpointStore, restore_checkpoint

_CATALOG = content_id("test-catalog", {})
_EXPERIMENT = content_id("test-experiment", {})
_ONLINE_POLICY = content_id("test-online-policy", {})
_TRAINING: JSONObject = {"trainingSeed": 2**64 - 1}


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def write(path: Path, arrays: Mapping[str, object]) -> str:
        assert not arrays
        blob = path.name.encode()
        path.write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    monkeypatch.setattr(checkpoint, "_write_arrays", write)


def _save(experiment: Path, completed_rounds: int) -> CheckpointMetadata:
    return save_checkpoint(
        experiment / "checkpoints", completed_rounds, experiment_id=_EXPERIMENT, model_configuration={},
        vocabulary={"definitionCatalogID": _CATALOG}, catalog_id=_CATALOG, optimizer_configuration={},
        weights={}, optimizer_state={}, optimizer_updates=completed_rounds,
    )


def test_restore_checkpoints_cli_requires_a_complete_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    store = tmp_path / "store"
    store.mkdir()
    experiment = tmp_path / "local"

    assert main(["restore-checkpoint", str(store), str(experiment)]) == 1
    assert "No complete checkpoint snapshot" in capsys.readouterr().err
    assert not experiment.exists()
    assert not list(store.iterdir())


@pytest.mark.usefixtures("stub_tensor_io")
def test_interrupted_upload_preserves_the_previous_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    first, second = _save(local, 1), _save(local, 2)
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(first)
    copy = checkpoint_store._copy_payload
    target = durable / "snapshot-2" / "round-2" / "optimizer.safetensors"

    def interrupt(source: Path, destination: Path, expected: str) -> None:
        if destination == target:
            destination.write_bytes(b"interrupted")
            raise OSError("upload interrupted")
        copy(source, destination, expected)

    monkeypatch.setattr(checkpoint_store, "_copy_payload", interrupt)
    with pytest.raises(OSError, match="upload interrupted"):
        store.sync(second)
    assert target.read_bytes() == b"interrupted"
    restored = restore_checkpoint(durable, tmp_path / "recovered")
    assert restored == replace(first, directory=restored.directory)


@pytest.mark.usefixtures("stub_tensor_io")
def test_upload_readback_failure_can_be_retried_from_the_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, durable, recovered = (tmp_path / name for name in ("local", "store", "recovered"))
    first, second = _save(local, 1), _save(local, 2)
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(first)
    copy = checkpoint_store._copy_payload
    target = durable / "snapshot-2" / "round-2" / "optimizer.safetensors"

    def corrupt(source: Path, destination: Path, expected: str) -> None:
        copy(source, destination, expected)
        if destination == target:
            destination.write_bytes(b"corrupt")

    with monkeypatch.context() as injected:
        injected.setattr(checkpoint_store, "_copy_payload", corrupt)
        with pytest.raises(CheckpointError, match="does not match its digest"):
            store.sync(second)

    previous = restore_checkpoint(durable, recovered)
    assert previous.completed_rounds == 1
    recovered_store = CheckpointStore(durable, recovered, _TRAINING)
    recovered_store.check_local(previous, _EXPERIMENT)
    assert recovered_store.sync(_save(recovered, 2))
    assert restore_checkpoint(durable, tmp_path / "newest").completed_rounds == 2
    assert {path.name for path in durable.iterdir() if path.is_dir()} == {"snapshot-1", "snapshot-2"}


@pytest.mark.usefixtures("stub_tensor_io")
def test_new_writer_keeps_the_predecessor_and_refuses_an_unrestored_store(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    for completed_rounds in (1, 2, 3):
        assert store.sync(_save(local, completed_rounds))
    assert {path.name for path in durable.iterdir() if path.is_dir()} == {"snapshot-2", "snapshot-3"}
    other = CheckpointStore(durable, tmp_path / "other", _TRAINING)
    with pytest.raises(CheckpointError, match="another training run"):
        other.check_local(None, _EXPERIMENT)
    stale = CheckpointStore(durable, local, _TRAINING)
    with pytest.raises(CheckpointError, match="Restore the latest complete checkpoint"):
        stale.check_local(checkpoint.read_checkpoint_metadata(local / "checkpoints", 2), _EXPERIMENT)


@pytest.mark.usefixtures("stub_tensor_io")
def test_upload_refuses_another_experiments_local_checkpoints(tmp_path: Path) -> None:
    local, other = tmp_path / "local", tmp_path / "other"
    saved = _save(local, 2)
    earlier, existing = _save(other, 1), _save(other, 2)
    durable = other / "checkpoints"

    with pytest.raises(CheckpointError, match="Unrecognized checkpoint store"):
        CheckpointStore(durable, local, _TRAINING).sync(saved)

    assert {path.name for path in durable.iterdir()} == {"round-1", "round-2"}
    assert checkpoint.read_checkpoint_metadata(durable, 1) == earlier
    assert checkpoint.read_checkpoint_metadata(durable, 2) == existing


@pytest.mark.usefixtures("stub_tensor_io")
def test_upload_refuses_a_foreign_storage_root(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "foreign"
    durable.mkdir()
    artifact = durable / "existing.txt"
    artifact.write_bytes(b"unrelated data")
    saved = _save(local, 0)

    with pytest.raises(CheckpointError, match="Unrecognized checkpoint store"):
        CheckpointStore(durable, local, _TRAINING).sync(saved)

    assert list(durable.iterdir()) == [artifact]
    assert artifact.read_bytes() == b"unrelated data"


@pytest.mark.usefixtures("stub_tensor_io")
def test_store_rejects_a_newer_checkpoint_from_an_independent_run_with_the_same_config(tmp_path: Path) -> None:
    local, durable, other, other_store = (tmp_path / name for name in ("local", "store", "other", "other-store"))
    original = _save(local, 2)
    unrelated = _save(other, 9)
    assert original.experiment_id == unrelated.experiment_id
    assert CheckpointStore(durable, local, _TRAINING).sync(original)
    assert CheckpointStore(other_store, other, _TRAINING).sync(unrelated)

    wrong_run = CheckpointStore(durable, other, _TRAINING)
    with pytest.raises(CheckpointError, match="another training run"):
        wrong_run.check_local(unrelated, _EXPERIMENT)
    with pytest.raises(CheckpointError, match="another training run"):
        wrong_run.sync(unrelated)

    recovered = restore_checkpoint(durable, tmp_path / "recovered")
    assert recovered == replace(original, directory=recovered.directory)
    assert not (durable / "snapshot-9").exists()


@pytest.mark.usefixtures("stub_tensor_io")
def test_owned_store_refuses_to_prune_an_unrelated_entry(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    for completed_rounds in (1, 2):
        assert store.sync(_save(local, completed_rounds))
    artifact = durable / "snapshot-1" / "existing.txt"
    artifact.write_bytes(b"unrelated data")

    with pytest.raises(CheckpointError, match="Unexpected entry in checkpoint snapshot"):
        store.sync(_save(local, 3))

    assert artifact.read_bytes() == b"unrelated data"
    assert not (durable / "snapshot-3").exists()


def test_restore_cli_recovers_safetensors_and_curriculum_after_corruption(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    mx = pytest.importorskip("mlx.core")
    local, durable, recovered = (tmp_path / name for name in ("local", "store", "recovered"))
    store = CheckpointStore(durable, local, _TRAINING)
    curriculum: JSONObject = {"progress": {"Ironclad": 1}}
    report: JSONObject = {"round": 1, "policy_id": _ONLINE_POLICY, "status": "completed", "wins": 1}
    relative_report = Path("evaluation/round-1-Ironclad/metrics.json")
    local_report = local / relative_report
    local_report.parent.mkdir(parents=True)
    local_report.write_text(json.dumps(report))
    latest_optimizer = durable / "snapshot-2" / "round-2" / "optimizer.safetensors"

    with mx.stream(mx.cpu):
        for completed_rounds in (1, 2):
            saved = save_checkpoint(
                local / "checkpoints", completed_rounds, experiment_id=_EXPERIMENT, model_configuration={"width": 16},
                vocabulary={"definitionCatalogID": _CATALOG}, catalog_id=_CATALOG, optimizer_configuration={"kind": "adam"},
                weights={"weight": mx.array([float(completed_rounds)])},
                optimizer_state={"step": mx.array(completed_rounds), "scene_encoder_ema.weight": mx.array([0.5])},
                optimizer_updates=completed_rounds, curriculum_state=curriculum, online_policy_id=_ONLINE_POLICY,
            )
            assert store.sync(saved)
        latest_optimizer.write_bytes(b"corrupt")

        assert main(["restore-checkpoint", str(durable), str(recovered)]) == 0
        output = json.loads(capsys.readouterr().out)
        assert output["round"] == output["optimizer_updates"] == 1
        restored = checkpoint.load_checkpoint(
            recovered / "checkpoints", 1, experiment_id=_EXPERIMENT, model_configuration={"width": 16},
            optimizer_configuration={"kind": "adam"}, catalog_id=_CATALOG,
        )
        assert restored.weights["weight"].tolist() == [1.0]
        assert restored.optimizer_state["step"].item() == 1
        assert restored.optimizer_state["scene_encoder_ema.weight"].tolist() == [0.5]
        assert restored.metadata.curriculum_state == curriculum

    assert json.loads((recovered / relative_report).read_bytes()) == report
    assert json.loads((recovered / "training.json").read_bytes()) == _TRAINING
    assert json.loads((recovered / "model.json").read_bytes()) == {"width": 16}
    assert latest_optimizer.read_bytes() == b"corrupt"


@pytest.mark.usefixtures("stub_tensor_io")
def test_train_cli_routes_explicit_checkpoint_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None],
        debug_validation: bool, checkpoint_store: Path,
    ) -> None:
        assert experiment == local
        CheckpointStore(checkpoint_store, experiment, _TRAINING).sync(_save(experiment, 0))

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "tracking"))
    assert main(["train", str(local), "--model", "model.yaml", "--training", "training.yaml",
                 "--checkpoint-store", str(durable)]) == 0
    assert restore_checkpoint(durable, tmp_path / "recovered").completed_rounds == 0
