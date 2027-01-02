"""Unit tests for checkpoint archiving, pruning, inspection, async disk offload, and directory locks."""

from __future__ import annotations

import asyncio
import errno
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from autospire.config import ModelConfig
from autospire.json_types import JSONObject
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training import checkpoint, publication
from autospire.training._support import PolicyVersion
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
    update_checkpoint_progress,
)
from autospire.training.optimizing import make_optimizer
from autospire.training.publication import CheckpointPublisher, TrainingState
from tests.autospire._builders import make_local_checkpoint, make_model_config, make_training_config

MODEL: JSONObject = make_model_config().to_json()
OPTIMIZER: JSONObject = {"learningRate": 0.01, "weightDecay": 0.01}
VOCABULARY: JSONObject = {
    "recipeVocabularyID": "vocab-fp-1",
    "tableSize": 5000,
    "criticMoveVocabularyID": "move-fp-1",
    "criticMoveCount": 12,
}


def _publish_without_tensors(
    directory: Path, completed_rounds: int, *, optimizer_updates: int = 0,
) -> CheckpointMetadata:
    return make_local_checkpoint(
        directory,
        completed_rounds,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER,
        optimizer_updates=optimizer_updates,
        online_policy_id=f"session:{optimizer_updates}",
    )


def test_experiment_lock_is_exclusive_and_released_on_exception(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    with pytest.raises(RuntimeError, match="exercise exception"), ExperimentLock(experiment):
        with pytest.raises(ExperimentLockedError), ExperimentLock(experiment):
            pytest.fail("concurrent trainer acquired the same lock")
        raise RuntimeError("exercise exception")
    with ExperimentLock(experiment):
        assert (experiment / "train.lock").is_file()


def test_experiment_lock_rejects_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other"
    target.write_bytes(b"original")
    (tmp_path / "train.lock").symlink_to(target)
    with pytest.raises(OSError) as caught, ExperimentLock(tmp_path):
        pytest.fail("trainer acquired a symlink lock")
    assert caught.value.errno in (errno.ELOOP, errno.EMLINK)
    assert target.read_bytes() == b"original"


@pytest.mark.usefixtures("stub_tensor_io")
def test_failed_publish_leaves_last_round_and_no_leftover_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _publish_without_tensors(tmp_path, 0)
    real_replace = checkpoint.os.replace

    def fail_replace(source: Path, destination: Path) -> None:
        if destination != tmp_path / "round-1":
            real_replace(source, destination)
            return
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
def test_latest_ignores_abandoned_stages(tmp_path: Path) -> None:
    stage = tmp_path / ".checkpoint-abandoned"
    stage.mkdir()
    assert load_latest_checkpoint(tmp_path) is None
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 0).completed_rounds == 0
    latest = load_latest_checkpoint(tmp_path)
    assert latest is not None and latest.metadata.completed_rounds == 1


def test_periodic_checkpoint_offloads_disk_write_and_drains_on_flush_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = recipe_policy(8, ModelConfig.from_json(MODEL), device="cpu")
    config = make_training_config()
    opt_config = config.optimizer_configuration()
    optimizer = make_optimizer(model, opt_config)
    events: list[JSONObject] = []

    def update() -> None:
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()

    update()
    expected_weights = {name: value.clone() for name, value in model.state_dict().items()}
    expected_state = optimizer.state_tensors()

    entered = threading.Event()
    release = threading.Event()
    save_threads: list[str] = []
    real_save = publication.save_checkpoint

    def blocking_save(*args, **kwargs):
        save_threads.append(threading.current_thread().name)
        entered.set()
        assert release.wait(timeout=5.0)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(publication, "save_checkpoint", blocking_save)

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            publisher = CheckpointPublisher(
                directory=tmp_path,
                mirror=None,
                learner=learner,
                emit=events.append,
                model=model,
                optimizer=optimizer,
                model_configuration=MODEL,
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_config,
                configuration=config,
                local=None,
                confirmed=None,
            )
            state = TrainingState(
                version=PolicyVersion(completed_rounds=1, optimizer_updates=1, policy_id="policy:1"),
                ready=None,
                evaluated_round=0,
            )
            path, _ = await publisher.publish(state, "periodic")
            assert path == tmp_path / "round-1"
            assert publisher.local is None
            assert await asyncio.to_thread(entered.wait, 5.0)
            assert save_threads and save_threads[0].startswith("checkpoint-mirror")

            # The next committed update can run while the writer still holds round 1.
            try:
                await asyncio.get_running_loop().run_in_executor(learner, update)
            finally:
                release.set()
            await publisher.flush()
            assert publisher.local is not None
            assert publisher.local.completed_rounds == 1
            assert any(e.get("type") == "rloo_checkpoint_saved" and e.get("round") == 1 for e in events)

            await publisher.close()
            assert publisher._mirror_executor is None

    asyncio.run(exercise())
    assert optimizer.step_count == 2
    saved = load_checkpoint(tmp_path, 1)
    torch.testing.assert_close(saved.weights, expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(saved.optimizer_state, expected_state, rtol=0, atol=0)


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_archived_flag_persists_and_cannot_be_revoked(tmp_path: Path) -> None:
    archived = save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    assert archived.archived is True
    assert json.loads((archived.directory / "checkpoint.json").read_bytes())["archived"] is True
    assert read_checkpoint_metadata(tmp_path, 512) == archived

    # Same-round progress update preserves archived=True and rejects revoking it.
    updated = update_checkpoint_progress(
        tmp_path, 512, online_policy_id="session:512", optimizer_updates=512,
        evaluated_round=512,
    )
    assert updated.archived is True
    with pytest.raises(CheckpointError, match="archive status cannot be revoked"):
        update_checkpoint_progress(
            tmp_path, 512, online_policy_id="session:512", optimizer_updates=512,
            evaluated_round=512, archived=False,
        )

    # Unarchived manifests explicitly record "archived": false.
    unarchived = _publish_without_tensors(tmp_path, 6144, optimizer_updates=6144)
    raw_unarchived = json.loads((unarchived.directory / "checkpoint.json").read_bytes())
    assert raw_unarchived["archived"] is False
    assert read_checkpoint_metadata(tmp_path, 6144).archived is False

    # Non-boolean archived value is rejected.
    bad_manifest = dict(raw_unarchived, archived="yes")
    (unarchived.directory / "checkpoint.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 6144)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_checkpoints_preserves_archived_rounds_by_default(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 64, optimizer_updates=64)
    save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    latest = _publish_without_tensors(tmp_path, 576, optimizer_updates=576)

    prune_checkpoints(latest)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-512", "round-576"]

    # When mirror already confirmed the archive, local scratch pruning may reclaim it if not in keep_rounds.
    prune_checkpoints(latest, keep_rounds={512}, keep_archived=False)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-512", "round-576"]
    prune_checkpoints(latest, keep_rounds=(), keep_archived=False)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-576"]


@pytest.mark.usefixtures("stub_tensor_io")
def test_inspect_and_select_distinguish_complete_incomplete_corrupt_and_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    saved_64 = _publish_without_tensors(tmp_path, 64, optimizer_updates=64)
    (tmp_path / "round-128").mkdir()  # Empty incomplete directory.
    saved_192 = _publish_without_tensors(tmp_path, 192, optimizer_updates=192)
    (saved_192.directory / "checkpoint.json").write_text("{corrupt", encoding="utf-8")

    inspected = {item.completed_rounds: item for item in checkpoint.inspect_checkpoint_rounds(tmp_path)}
    assert inspected[64].status == "complete"
    assert inspected[64].metadata == saved_64
    assert inspected[128].status == "incomplete"
    assert set(inspected[128].missing_files) == {"model.pt", "optimizer.pt", "checkpoint.json"}
    assert inspected[192].status == "corrupt"

    # Corrupt newer round warns clearly and falls back to complete round-64; incomplete round-128 is skipped.
    selected = checkpoint.select_latest_complete_checkpoint(tmp_path)
    assert selected == saved_64
    err = capsys.readouterr().err
    assert "round-192" in err and "round-64" in err

    loaded = load_latest_checkpoint(tmp_path)
    assert loaded is not None and loaded.metadata == saved_64

    # Read error on a 3-file round must NOT be treated as incomplete or silently skipped.
    saved_256 = _publish_without_tensors(tmp_path, 256, optimizer_updates=256)
    real_open = checkpoint._open_regular

    def fail_open(path: Path):
        if path == saved_256.directory / "checkpoint.json":
            raise OSError(errno.EIO, "simulated disk read error")
        return real_open(path)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_open_regular", fail_open)
        inspection = checkpoint.inspect_checkpoint_round(tmp_path, 256)
        assert inspection.status == "read_error"
        assert inspection.errno == errno.EIO
        with pytest.raises(OSError, match="simulated disk read error"):
            checkpoint.select_latest_complete_checkpoint(tmp_path)
        with pytest.raises(OSError, match="simulated disk read error"):
            load_latest_checkpoint(tmp_path)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_preserves_corrupt_reclaims_incomplete_newer_and_surfaces_dir_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Corrupt earlier round (originally archived=True with mutated negative updates) is never pruned.
    archived_512 = save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    manifest_512 = json.loads((archived_512.directory / "checkpoint.json").read_bytes())
    manifest_512["optimizer"]["updates"] = -1
    (archived_512.directory / "checkpoint.json").write_text(json.dumps(manifest_512), encoding="utf-8")
    before_512 = {
        name: (archived_512.directory / name).read_bytes()
        for name in ("model.pt", "optimizer.pt", "checkpoint.json")
    }
    saved_576 = _publish_without_tensors(tmp_path, 576, optimizer_updates=576)
    (tmp_path / "round-640").mkdir()  # Empty incomplete newer directory.
    corrupt_704 = _publish_without_tensors(tmp_path, 704, optimizer_updates=704)
    (corrupt_704.directory / "checkpoint.json").write_text("{broken", encoding="utf-8")
    before_704 = (corrupt_704.directory / "checkpoint.json").read_bytes()

    selected = checkpoint.select_latest_complete_checkpoint(tmp_path)
    assert selected == saved_576
    prune_checkpoints(saved_576, keep_archived=False)
    err = capsys.readouterr().err
    assert "round-512" in err
    assert {name: (archived_512.directory / name).read_bytes() for name in before_512} == before_512
    assert (corrupt_704.directory / "checkpoint.json").read_bytes() == before_704
    assert not (tmp_path / "round-640").exists()

    # 2. Even without calling prune_checkpoints, saving directly over a confirmed-incomplete directory succeeds.
    (tmp_path / "round-640").mkdir()
    (tmp_path / "round-640" / "model.pt").write_bytes(b"stale-partial")
    republished = _publish_without_tensors(tmp_path, 640, optimizer_updates=640)
    assert republished.completed_rounds == 640
    assert read_checkpoint_metadata(tmp_path, 640) == republished

    # Corrupt round-704 must still refuse overwrite and remain untouched.
    with pytest.raises(CheckpointError, match="corrupt"):
        _publish_without_tensors(tmp_path, 704, optimizer_updates=704)
    assert (corrupt_704.directory / "checkpoint.json").read_bytes() == before_704

    # 3. Directory-level OSError on round-800 is NOT hidden by is_dir() during enumeration.
    (tmp_path / "round-800").mkdir()
    real_lstat = Path.lstat

    def fail_dir_lstat(self: Path):
        if self == tmp_path / "round-800":
            raise OSError(errno.EIO, "simulated dir stat failure")
        return real_lstat(self)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", fail_dir_lstat)
        assert 800 in checkpoint.checkpoint_rounds(tmp_path)
        with pytest.raises(OSError, match="simulated dir stat failure"):
            checkpoint.select_latest_complete_checkpoint(tmp_path)
        with pytest.raises(OSError, match="simulated dir stat failure"):
            prune_checkpoints(republished)


@pytest.mark.usefixtures("stub_tensor_io")
def test_single_pass_inspection_tracks_archive_status_and_blocks_incomplete_archived_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    archived = save_checkpoint(
        tmp_path, 4,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=4, online_policy_id="sess:4",
        archived=True,
    )
    complete_info = checkpoint.inspect_checkpoint_round(tmp_path, 4)
    assert complete_info.status == "complete"
    assert complete_info.archive_status == "archived"

    # Remove model.pt so round-4 is incomplete while its archived manifest remains intact.
    (archived.directory / "model.pt").unlink()
    partial_info = checkpoint.inspect_checkpoint_round(tmp_path, 4)
    assert partial_info.status == "incomplete"
    assert partial_info.missing_files == ("model.pt",)
    assert partial_info.archive_status == "archived"

    with pytest.raises(CheckpointExistsError, match="Archived checkpoint already exists"):
        _publish_without_tensors(tmp_path, 4, optimizer_updates=4)

    # Corrupt manifest on incomplete dir marks archive_status="unknown" and blocks overwrite.
    (archived.directory / "checkpoint.json").write_text("{corrupt", encoding="utf-8")
    unknown_info = checkpoint.inspect_checkpoint_round(tmp_path, 4)
    assert unknown_info.status == "incomplete"
    assert unknown_info.archive_status == "unknown"
    assert unknown_info.archive_error is not None
    with pytest.raises(CheckpointError, match="unknown archive status"):
        _publish_without_tensors(tmp_path, 4, optimizer_updates=4)

    # EIO on manifest while incomplete preserves archive_errno for raise_if_archive_read_error().
    real_open = checkpoint._open_regular

    def fail_open(path: Path):
        if path == archived.directory / "checkpoint.json":
            raise OSError(errno.EIO, "simulated archive manifest EIO")
        return real_open(path)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_open_regular", fail_open)
        eio_info = checkpoint.inspect_checkpoint_round(tmp_path, 4)
        assert eio_info.status == "incomplete"
        assert eio_info.archive_status == "unknown"
        assert eio_info.archive_errno == errno.EIO
        with pytest.raises(OSError, match="simulated archive manifest EIO") as exc_info:
            eio_info.raise_if_archive_read_error()
        assert exc_info.value.errno == errno.EIO
