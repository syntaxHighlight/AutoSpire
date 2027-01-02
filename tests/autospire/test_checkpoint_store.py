"""Unit tests for local and S3 checkpoint stores, restore workflows, CLI routing, and EMA completeness."""

from __future__ import annotations

import asyncio
import errno
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from autospire.cli import build_parser, main
from autospire.json_types import JSONObject, JSONValue
from autospire.storage import StorageError, list_storage, parse_storage
from autospire.storage_watch import inspect_remote_experiment
from autospire.training import checkpoint, checkpoint_store
from autospire.training.checkpoint import (
    EMA_WEIGHTS_NAME,
    CheckpointError,
    CheckpointMetadata,
    save_checkpoint,
    update_checkpoint_progress,
)
from autospire.training.checkpoint_store import (
    CheckpointStore,
    S3CheckpointStore,
    open_readonly_checkpoint,
    restore_checkpoint,
    restore_remote_checkpoint,
)
from tests.autospire._builders import make_local_checkpoint, make_s3_backend

_TRAINING: JSONObject = {"trainingSeed": 2**64 - 1}
_OPTIMIZER: JSONObject = {"learningRate": 0.0003}
_VOCAB: JSONObject = {"recipeVocabularyID": "vocab-1", "tableSize": 100}


def _save(
    experiment: Path,
    completed_rounds: int,
    *,
    archived: bool = False,
    training_configuration: JSONObject | None = None,
) -> CheckpointMetadata:
    return make_local_checkpoint(
        experiment / "checkpoints",
        completed_rounds,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        optimizer_updates=completed_rounds,
        online_policy_id=f"sess:{completed_rounds}",
        archived=archived,
        training_configuration=training_configuration,
    )


def test_resume_cli_requires_a_complete_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    experiment = tmp_path / "local"

    assert main(["resume", str(experiment), "--checkpoint-store", str(store)]) == 1
    assert "No complete checkpoint" in capsys.readouterr().err
    assert not experiment.exists()
    assert not list(store.iterdir())


@pytest.mark.usefixtures("stub_tensor_io")
def test_interrupted_upload_preserves_the_previous_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    first, second = _save(local, 1), _save(local, 2)
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(first)

    copy = checkpoint_store._copy_durable

    def interrupt(source: Path, destination: Path) -> None:
        if source == second.directory / "optimizer.pt":
            destination.write_bytes(b"interrupted")
            raise OSError("upload interrupted")
        copy(source, destination)

    with monkeypatch.context() as context:
        context.setattr(checkpoint_store, "_copy_durable", interrupt)
        with pytest.raises(OSError, match="upload interrupted"):
            store.sync(second)
    assert {path.name for path in durable.iterdir() if path.is_dir()} == {"round-1"}

    restored = restore_checkpoint(durable, tmp_path / "recovered")
    assert restored == replace(first, directory=restored.directory)
    assert store.sync(second)
    assert checkpoint_store.latest_complete_checkpoint(durable).completed_rounds == 2


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("missing", ["checkpoint.json", "optimizer.pt"])
def test_republish_skipped_partial_round_after_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str,
) -> None:
    local, durable, resumed = (tmp_path / name for name in ("local", "store", "resumed"))
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(_save(local, 1))
    assert store.sync(_save(local, 2))
    partial = durable / "round-2"
    (partial / missing).unlink()
    (partial / "model.pt").write_bytes(b"old")
    note = partial / "notes.txt"
    note.write_text("unrelated")
    assert restore_checkpoint(durable, resumed).completed_rounds == 1
    retry = CheckpointStore(durable, resumed, _TRAINING)
    second = _save(resumed, 2)
    copy = checkpoint_store._copy_durable

    def interrupt(source: Path, destination: Path) -> None:
        if source.name == "checkpoint.json":
            raise OSError("copy interrupted")
        copy(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_store, "_copy_durable", interrupt)
        with pytest.raises(OSError, match="copy interrupted"):
            retry.sync(second)
    assert (partial / "model.pt").read_bytes() == b"old"
    assert checkpoint_store.latest_complete_checkpoint(durable).completed_rounds == 1
    publish = checkpoint_store.os.replace

    def interrupt_publish(source: Path, destination: Path) -> None:
        if destination.parent == partial:
            assert not (partial / "checkpoint.json").exists()
        if destination == partial / "checkpoint.json":
            raise OSError("manifest interrupted")
        publish(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_store.os, "replace", interrupt_publish)
        with pytest.raises(OSError, match="manifest interrupted"):
            retry.sync(second)
    assert restore_checkpoint(durable, tmp_path / "fallback").completed_rounds == 1
    assert retry.sync(second)
    restored = restore_checkpoint(durable, tmp_path / "verified")
    assert restored == replace(second, directory=restored.directory)
    for name in ("model.pt", "optimizer.pt"):
        assert (restored.directory / name).read_bytes() == (second.directory / name).read_bytes()
    assert note.read_text() == "unrelated"


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("member", [None, "checkpoint.json"])
def test_store_does_not_repair_through_symlinks(tmp_path: Path, member: str | None) -> None:
    local, durable, outside = (tmp_path / name for name in ("local", "store", "outside"))
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(_save(local, 1))
    outside.mkdir()
    target = outside / "important"
    target.write_bytes(b"unrelated")
    partial = durable / "round-2"
    if member is None:
        partial.symlink_to(outside, target_is_directory=True)
    else:
        partial.mkdir()
        (partial / member).symlink_to(target)

    with pytest.raises(CheckpointError):
        store.sync(_save(local, 2))
    assert list(outside.iterdir()) == [target] and target.read_bytes() == b"unrelated"
    assert checkpoint_store.latest_complete_checkpoint(durable).completed_rounds == 1


@pytest.mark.usefixtures("stub_tensor_io")
def test_store_ignores_ds_store_and_unrelated_files_and_keeps_two_complete_rounds(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    durable.mkdir()
    ds_store = durable / ".DS_Store"
    ds_store.write_bytes(b"\x00\x00\x00\x01Bud1")
    note = durable / "README.txt"
    note.write_text("do not delete")

    store = CheckpointStore(durable, local, _TRAINING)
    for completed_rounds in (1, 2, 3):
        assert store.sync(_save(local, completed_rounds))

    # Only round-1 is pruned; round-2 and round-3 remain, and unrelated files are untouched.
    assert {path.name for path in durable.iterdir() if path.is_dir()} == {"round-2", "round-3"}
    assert ds_store.read_bytes() == b"\x00\x00\x00\x01Bud1"
    assert note.read_text() == "do not delete"
    assert json.loads((durable / "model.json").read_bytes()) == {"width": 16}
    assert json.loads((durable / "training.json").read_bytes()) == _TRAINING

    # Adding .DS_Store inside round-3 does not break restore.
    (durable / "round-3" / ".DS_Store").write_bytes(b"finder")
    restored = restore_checkpoint(durable, tmp_path / "recovered")
    assert restored.completed_rounds == 3
    assert json.loads((tmp_path / "recovered" / "model.json").read_bytes()) == {"width": 16}
    assert json.loads((tmp_path / "recovered" / "training.json").read_bytes()) == _TRAINING


@pytest.mark.usefixtures("stub_tensor_io")
def test_store_sync_same_round_preserves_existing_tensors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    first = _save(local, 1)
    assert store.sync(first)
    initial_round_2 = _save(local, 2)
    assert store.sync(initial_round_2)

    updated = update_checkpoint_progress(
        local / "checkpoints", 2, online_policy_id="sess:2", optimizer_updates=2,
        evaluated_round=2, curriculum_state={"progress": {"Ironclad": {"ascension": 9}}},
    )

    def reject_tensor_copy(source: Path, destination: Path) -> None:
        pytest.fail(f"Unexpected copy {source} to {destination}")

    with monkeypatch.context() as context:
        context.setattr(checkpoint_store, "_copy_durable", reject_tensor_copy)
        assert store.sync(updated)
    assert {path.name for path in durable.iterdir() if path.is_dir()} == {"round-1", "round-2"}

    restored = restore_checkpoint(durable, tmp_path / "recovered")
    assert restored == replace(updated, directory=restored.directory)
    assert restored.evaluated_round == 2
    assert restored.curriculum_state == {"progress": {"Ironclad": {"ascension": 9}}}


def test_store_failed_progress_update_keeps_only_copy_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    original = save_checkpoint(
        local / "checkpoints", 1, model_configuration={"width": 16}, vocabulary=_VOCAB, optimizer_configuration=_OPTIMIZER,
        weights={"w": torch.ones(2)}, optimizer_state={"optimizer.step": torch.tensor(1)},
        optimizer_updates=1, online_policy_id="sess:1",
    )
    assert store.sync(original)
    updated = update_checkpoint_progress(
        local / "checkpoints", 1, online_policy_id="sess:1", optimizer_updates=1, evaluated_round=1,
    )

    def fail_replace(source: Path, destination: Path) -> None:
        assert destination == durable / "round-1" / "checkpoint.json"
        assert checkpoint_store.latest_complete_checkpoint(durable).evaluated_round == 0
        raise OSError("mirror interrupted")

    with monkeypatch.context() as context:
        context.setattr(checkpoint.os, "replace", fail_replace)
        with pytest.raises(OSError, match="mirror interrupted"):
            store.sync(updated)
    recovered = restore_checkpoint(durable, tmp_path / "recovered")
    assert recovered == replace(original, directory=recovered.directory)
    loaded = checkpoint.load_checkpoint_tensors(recovered)
    torch.testing.assert_close(loaded.weights["w"], torch.ones(2))
    assert loaded.optimizer_state["optimizer.step"].item() == 1
    assert store.sync(updated)
    assert checkpoint_store.latest_complete_checkpoint(durable).evaluated_round == 1


@pytest.mark.usefixtures("stub_tensor_io")
def test_store_rejects_progress_for_a_different_policy_or_configuration(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    original = _save(local, 1)
    assert store.sync(original)
    for changed in (
        replace(original, online_policy_id="other"),
        replace(original, optimizer_updates=0),
    ):
        with pytest.raises(CheckpointError, match="mismatch"):
            store.sync(changed)
    assert checkpoint_store.latest_complete_checkpoint(durable) == replace(original, directory=durable / "round-1")


@pytest.mark.usefixtures("stub_tensor_io")
def test_restore_checkpoint_rejects_existing_destination(tmp_path: Path) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    assert store.sync(_save(local, 1))

    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("original")

    with pytest.raises(CheckpointError, match="Restore destination already exists"):
        restore_checkpoint(durable, existing)
    assert sentinel.read_text() == "original"
    assert not (existing / "checkpoints").exists()


@pytest.mark.usefixtures("stub_tensor_io")
def test_store_rejects_overlapping_store_and_experiment_directories(tmp_path: Path) -> None:
    local = tmp_path / "local"
    with pytest.raises(CheckpointError, match="separate directories"):
        CheckpointStore(local / "store", local, _TRAINING)
    with pytest.raises(CheckpointError, match="separate directories"):
        restore_checkpoint(local, local)


def test_resume_cli_recovers_safetensors_and_evaluated_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.chdir(tmp_path)
    local, durable, recovered = (tmp_path / name for name in ("local", "store", "recovered"))
    store = CheckpointStore(durable, local, _TRAINING)

    for completed_rounds in (1, 2):
        saved = save_checkpoint(
            local / "checkpoints", completed_rounds,
            model_configuration={"width": 16},
            vocabulary=_VOCAB,
            optimizer_configuration=_OPTIMIZER,
            weights={"weight": torch.tensor([float(completed_rounds)])},
            optimizer_state={
                "step": torch.tensor(completed_rounds, dtype=torch.int64),
                "adamw.weight.exp_avg": torch.tensor([0.5]),
            },
            optimizer_updates=completed_rounds, evaluated_round=completed_rounds,
            online_policy_id=f"sess:{completed_rounds}",
        )
        assert store.sync(saved)
    # Simulate an incomplete round-2 missing checkpoint.json -> falls back to round-1.
    (durable / "round-2" / "checkpoint.json").unlink()

    calls: list[Path] = []

    def train(
        model: Path, training: Path, directory: Path, mirror: Path | None, debug: bool, *,
        restored: CheckpointMetadata, **_kwargs: object,
    ) -> None:
        assert restored.completed_rounds == 1
        assert (model, training) == (recovered / "model.json", recovered / "training.json")
        assert mirror == durable and not debug
        calls.append(directory)

    monkeypatch.setattr("autospire.cli.experiment._train", train)
    assert main(["resume", str(recovered), "--checkpoint-store", str(durable)]) == 0
    assert calls == [recovered]
    restored = checkpoint.load_checkpoint(
        recovered / "checkpoints", 1,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
    )
    assert restored.weights["weight"].tolist() == [1.0]
    assert restored.metadata.completed_rounds == restored.metadata.optimizer_updates == 1
    assert restored.optimizer_state["step"].item() == 1
    assert restored.optimizer_state["adamw.weight.exp_avg"].tolist() == [0.5]
    assert restored.metadata.evaluated_round == 1

    assert json.loads((recovered / "training.json").read_bytes()) == _TRAINING
    assert json.loads((recovered / "model.json").read_bytes()) == {"width": 16}


@pytest.mark.usefixtures("stub_tensor_io")
def test_train_cli_routes_explicit_checkpoint_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    local, durable = tmp_path / "local", tmp_path / "store"

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None],
        debug_validation: bool, checkpoint_store: Path, restored: CheckpointMetadata | None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        assert restored is None
        assert experiment == local
        assert mode == "train" and run_id is not None
        CheckpointStore(checkpoint_store, experiment, _TRAINING).sync(_save(experiment, 0))

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)
    assert main(["train", str(local), "--model", "model.yaml", "--training", "training.yaml",
                 "--checkpoint-store", str(durable)]) == 0
    assert restore_checkpoint(durable, tmp_path / "recovered").completed_rounds == 0


@pytest.mark.usefixtures("stub_tensor_io")
def test_named_experiment_reuses_local_weights_and_saved_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    experiment = Path(".local/runs/train/R1")
    store = experiment / "checkpoints"
    calls: list[tuple[Path, Path]] = []

    def train(
        model: Path, training: Path, directory: Path, mirror: Path | None, debug: bool, *,
        restored: CheckpointMetadata | None, **_kwargs: object,
    ) -> None:
        assert directory == experiment and mirror is None
        calls.append((model, training))
        if len(calls) == 1:
            assert restored is None
            checkpoint_store.save_configuration(store, {"width": 16}, _TRAINING)
            _save(directory, 1)
        else:
            assert restored is not None and restored.completed_rounds == 1

    monkeypatch.setattr("autospire.cli.experiment._train", train)
    fresh = ["train", "R1", "--model", "model.yaml", "--training", "train.yaml"]
    assert main(fresh) == 0
    assert main(fresh) == 1 and "already exists" in capsys.readouterr().err
    assert main(["resume", "R1"]) == 0
    assert calls == [(Path("model.yaml"), Path("train.yaml")), (store / "model.json", store / "training.json")]
    assert main(["resume", "absent"]) == 1
    assert len(calls) == 2 and not (experiment.parent / "absent").exists()
    assert list(tmp_path.rglob("model.pt")) == [tmp_path / store / "round-1/model.pt"]


@pytest.mark.usefixtures("stub_tensor_io")
def test_named_external_experiment_restores_with_one_writer_and_archives_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTOSPIRE_REVISION", "f00")
    root = tmp_path / "drive"
    store = root / "R1/checkpoints"
    options = ["--storage", str(root)]
    runs: list[Path] = []

    def train(
        model: Path, training: Path, directory: Path, mirror: Path | None, debug: bool, *,
        restored: CheckpointMetadata | None = None, **_kwargs: object,
    ) -> None:
        assert mirror == store
        runs.append(directory)
        if len(runs) == 1:
            assert restored is None
            CheckpointStore(store, directory, _TRAINING).sync(_save(directory, 1))
            assert main(["resume", "R1", *options]) == 1
            assert "Another trainer" in capsys.readouterr().err
        else:
            assert restored is not None and restored.completed_rounds == 1
            assert json.loads(training.read_bytes()) == _TRAINING
            assert (directory / "checkpoints/round-1/checkpoint.json").is_file()
        (directory / "events.jsonl").write_text('{"type":"rloo_started"}\n')

    monkeypatch.setattr("autospire.cli.experiment._train", train)
    assert main(["train", "R1", *options, "--model", "m.yaml", "--training", "t.yaml"]) == 0
    assert main(["train", "R1", *options]) == 1
    assert main(["resume", "R1", *options]) == 0
    assert len(set(runs)) == len(runs) == 2
    archived = list((root / "R1/runs").iterdir())
    assert len(archived) == 2
    for path in archived:
        assert json.loads((path / "version.json").read_text())["commit"] == "f00"
        assert json.loads((path / "events.jsonl").read_text())["type"] == "rloo_started"


@pytest.mark.parametrize("external", [False, True])
def test_evaluation_uses_named_store_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["--storage", "drive"] if external else []
    base = Path("drive/R1") if external else Path(".local/runs/train/R1")
    calls: list[Path] = []

    async def evaluate(store: Path, output: Path, **options: object) -> None:
        assert store == base / "checkpoints"
        assert output.parent == (Path(".local/runs/train") if external else base / "eval")
        assert options["characters"] == ["Fool", "Silent"] and options["greedy"] and options["count"] == 1
        calls.append(output)
        (output / "evaluation").mkdir(parents=True)
        (output / "evaluation/metrics.json").write_text('{"wins":1}')
        (output / "summary.json").write_text('{"round":1}')

    monkeypatch.setattr("autospire.training.evaluate.evaluate_checkpoint", evaluate)
    assert main(["eval", "R1", *args, "--character", "Fool", "--character", "Silent", "--count", "1", "--greedy"]) == 0
    assert len(calls) == 1 and not (base / "checkpoints").exists()
    result, = (base / ("runs" if external else "eval")).iterdir()
    assert (result / "evaluation/metrics.json").read_text() == '{"wins":1}'
    assert (result / "summary.json").read_text() == '{"round":1}'


@pytest.mark.parametrize("name", ["../outside", "a/b", ".", "colab-cache", "bench"])
def test_managed_experiment_requires_a_unique_simple_name(name: str, tmp_path: Path) -> None:
    assert main(["train", name, "--storage", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("fault", ["io_error", "permission_error", "corrupt_manifest", "identity_conflict"])
def test_store_does_not_overwrite_three_file_target_on_read_error_corrupt_or_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    local, durable = tmp_path / "local", tmp_path / "store"
    store = CheckpointStore(durable, local, _TRAINING)
    original = _save(local, 1)
    assert store.sync(original)

    target_dir = durable / "round-1"
    if fault == "corrupt_manifest":
        (target_dir / "checkpoint.json").write_bytes(b"{not valid json")
    before = {name: (target_dir / name).read_bytes() for name in ("model.pt", "optimizer.pt", "checkpoint.json")}

    def forbid_repair(directory: Path, stage: Path) -> None:
        pytest.fail(f"Unexpected commit_staged_into_incomplete({directory}, {stage}) on 3-file target")

    monkeypatch.setattr(checkpoint_store, "commit_staged_into_incomplete", forbid_repair)

    candidate = replace(original, online_policy_id="different:1") if fault == "identity_conflict" else original
    if fault in ("io_error", "permission_error"):
        real_open = checkpoint._open_regular
        err_no = errno.EIO if fault == "io_error" else errno.EACCES

        def fail_open(path: Path):
            if path == target_dir / "checkpoint.json":
                raise OSError(err_no, f"simulated {fault}")
            return real_open(path)

        monkeypatch.setattr(checkpoint, "_open_regular", fail_open)
        expected_exc: type[Exception] = PermissionError if fault == "permission_error" else OSError
    else:
        expected_exc = CheckpointError

    with pytest.raises(expected_exc):
        store.sync(candidate)

    after = {name: (target_dir / name).read_bytes() for name in ("model.pt", "optimizer.pt", "checkpoint.json")}
    assert after == before


@pytest.mark.usefixtures("stub_tensor_io")
def test_inplace_resume_selects_round_once_and_skips_empty_newer_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from autospire.training.online_runtime import _load_restored_checkpoint
    from kernels.torch_device import DeviceExecutor

    monkeypatch.chdir(tmp_path)
    experiment = Path(".local/runs/train/R1")
    store = experiment / "checkpoints"
    checkpoint_store.save_configuration(store, {"width": 16}, _TRAINING)
    saved_64 = _save(experiment, 64)
    (store / "round-128").mkdir()  # Empty incomplete directory with higher round number!

    select_calls = 0
    real_select = checkpoint_store.latest_complete_checkpoint

    def counting_select(path: Path) -> CheckpointMetadata:
        nonlocal select_calls
        select_calls += 1
        return real_select(path)

    monkeypatch.setattr(checkpoint_store, "latest_complete_checkpoint", counting_select)

    received: list[CheckpointMetadata | None] = []

    def train(
        model: Path, training: Path, directory: Path, mirror: Path | None, debug: bool, *,
        restored: CheckpointMetadata | None, **_kwargs: object,
    ) -> None:
        del model, training, mirror, debug
        received.append(restored)
        assert directory == experiment
        assert restored is not None
        assert restored.completed_rounds == 64

    monkeypatch.setattr("autospire.cli.experiment._train", train)
    assert main(["resume", "R1"]) == 0
    assert select_calls == 1
    assert len(received) == 1 and received[0] == saved_64

    # Downstream runtime loads the exact selected CheckpointMetadata without re-selecting round-128.
    def _stub_load_arrays(path: Path) -> dict[str, object]:
        assert path.parent == saved_64.directory
        return {}

    monkeypatch.setattr(checkpoint, "_load_arrays", _stub_load_arrays)

    async def verify_runtime() -> None:
        with DeviceExecutor("test-learner", torch.device("cpu")) as learner:
            loaded = await _load_restored_checkpoint(
                store, experiment / "rollouts", experiment,
                model_configuration={"width": 16}, restored=received[0], learner=learner,
            )
            assert loaded is not None and loaded.metadata.completed_rounds == 64
            # Direct callers passing restored=None also select complete round-64 over empty round-128.
            loaded_direct = await _load_restored_checkpoint(
                store, experiment / "rollouts", experiment,
                model_configuration={"width": 16}, restored=None, learner=learner,
            )
            assert loaded_direct is not None and loaded_direct.metadata.completed_rounds == 64

    asyncio.run(verify_runtime())

    # After falling back to round-64, startup prune clears the incomplete round-128 and in-place save succeeds.
    checkpoint.prune_checkpoints(saved_64)
    assert not (store / "round-128").exists()
    republished_128 = _save(experiment, 128)
    assert republished_128.completed_rounds == 128

    # Even without startup prune, saving directly over an empty incomplete round-192 succeeds without CheckpointExistsError.
    (store / "round-192").mkdir()
    republished_192 = _save(experiment, 192)
    assert republished_192.completed_rounds == 192


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("fail_boundary", ["tensor", "manifest", "root_training_json"])
def test_config_override_binds_training_configuration_across_failure_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_boundary: str,
) -> None:
    cfg_64: JSONObject = {"rounds": 64}
    cfg_128: JSONObject = {"rounds": 128}
    local = tmp_path / "local"
    ckpt_64 = _save(local, 64, training_configuration=cfg_64)
    ckpt_128 = _save(local, 128, training_configuration=cfg_128)

    # 1. S3CheckpointStore failure boundaries.
    backend, client = make_s3_backend("s3://bucket")
    store1 = S3CheckpointStore(backend, "exp", cfg_64)
    assert store1.sync(ckpt_64)
    assert json.loads(client.objects[("bucket", "experiments/exp/checkpoints/training.json")]) == cfg_64

    store2 = S3CheckpointStore(backend, "exp", cfg_128, restored=ckpt_64, sync_training=True)
    key_map = {
        "tensor": "experiments/exp/checkpoints/round-128/optimizer.pt",
        "manifest": "experiments/exp/checkpoints/round-128/checkpoint.json",
        "root_training_json": "experiments/exp/checkpoints/training.json",
    }
    client.fail_upload_keys.add(key_map[fail_boundary])
    with pytest.raises(StorageError):
        store2.sync(ckpt_128)

    restored_s3 = restore_remote_checkpoint(backend, "exp", tmp_path / f"s3-restored-{fail_boundary}")
    if fail_boundary == "root_training_json":
        # Even though root training.json still holds stale rounds=64, round-128 manifest binds rounds=128.
        assert json.loads(client.objects[("bucket", "experiments/exp/checkpoints/training.json")]) == cfg_64
        assert restored_s3.metadata.completed_rounds == 128
        assert json.loads(restored_s3.training_path.read_bytes()) == cfg_128
    else:
        assert restored_s3.metadata.completed_rounds == 64
        assert json.loads(restored_s3.training_path.read_bytes()) == cfg_64

    # 2. Local CheckpointStore failure boundaries.
    durable = tmp_path / f"durable-{fail_boundary}"
    local_store1 = CheckpointStore(durable, local, cfg_64)
    assert local_store1.sync(ckpt_64)
    local_store2 = CheckpointStore(durable, local, cfg_128, sync_training=True)
    real_copy = checkpoint_store._copy_durable
    real_write_json = checkpoint_store.write_json

    def fail_copy(source: Path, dest: Path) -> None:
        if (fail_boundary == "tensor" and source.name == "optimizer.pt") or (
            fail_boundary == "manifest" and source.name == "checkpoint.json"
        ):
            raise OSError(f"{fail_boundary} copy failed")
        real_copy(source, dest)

    def fail_root_training(path: Path, payload: JSONValue, **kwargs: object) -> None:
        if fail_boundary == "root_training_json" and path == durable / "training.json":
            raise OSError("root training.json write failed")
        real_write_json(path, payload, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_store, "_copy_durable", fail_copy)
        patch.setattr(checkpoint_store, "write_json", fail_root_training)
        with pytest.raises(OSError):
            local_store2.sync(ckpt_128)

    restored_local_dir = tmp_path / f"local-restored-{fail_boundary}"
    restored_local = restore_checkpoint(durable, restored_local_dir)
    if fail_boundary == "root_training_json":
        assert json.loads((durable / "training.json").read_bytes()) == cfg_64
        assert restored_local.completed_rounds == 128
        assert json.loads((restored_local_dir / "training.json").read_bytes()) == cfg_128
    else:
        assert restored_local.completed_rounds == 64
        assert json.loads((restored_local_dir / "training.json").read_bytes()) == cfg_64


@pytest.mark.usefixtures("stub_tensor_io")
def test_readonly_selection_matches_between_local_and_s3_while_resume_requires_all_three(tmp_path: Path) -> None:
    local_root = tmp_path / "local-storage"
    exp_dir = local_root / "exp1"
    r1 = _save(exp_dir, 1, training_configuration={"rounds": 10})
    r2 = _save(exp_dir, 2, training_configuration={"rounds": 10})
    # Remove optimizer.pt from round-2 so R1 has 3 files and R2 has only model.pt + checkpoint.json.
    (r2.directory / "optimizer.pt").unlink()

    backend, _ = make_s3_backend("s3://bucket")
    backend.upload_json({"width": 16}, "experiments/exp1/checkpoints/model.json")
    backend.upload_json({"rounds": 10}, "experiments/exp1/checkpoints/training.json")
    for fname in ("model.pt", "optimizer.pt", "checkpoint.json"):
        backend.upload_file(r1.directory / fname, f"experiments/exp1/checkpoints/round-1/{fname}")
    for fname in ("model.pt", "checkpoint.json"):
        backend.upload_file(r2.directory / fname, f"experiments/exp1/checkpoints/round-2/{fname}")

    # Read-only loading (by experiment name, explicit round, and play) consistently selects R2 on both local and S3.
    for source in ("exp1", "exp1/round-2"):
        with open_readonly_checkpoint(source, local_root=local_root) as local_meta:
            assert local_meta.completed_rounds == 2
        with open_readonly_checkpoint(source, remote=backend, scratch_parent=tmp_path / "scratch") as s3_meta:
            assert s3_meta.completed_rounds == 2
    assert restore_remote_checkpoint(
        backend, "exp1", tmp_path / "play-s3", purpose="play",
    ).metadata.completed_rounds == 2
    play_local = checkpoint.select_latest_complete_checkpoint(exp_dir / "checkpoints", require_optimizer=False)
    assert play_local is not None and play_local.completed_rounds == 2

    # Resume strictly requires all 3 files (model.pt + optimizer.pt + checkpoint.json) and selects R1 on both.
    assert checkpoint_store.latest_complete_checkpoint(exp_dir / "checkpoints").completed_rounds == 1
    assert restore_checkpoint(exp_dir / "checkpoints", tmp_path / "resumed-local").completed_rounds == 1
    assert restore_remote_checkpoint(
        backend, "exp1", tmp_path / "resumed-s3", purpose="resume",
    ).metadata.completed_rounds == 1


def test_experiment_subparsers_disallow_option_abbreviation() -> None:
    parser = build_parser()
    for argv in (
        ["train", "R1", "--gp", "local"],
        ["resume", "R1", "--roun", "128"],
        ["eval", "R1", "--gree"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


@pytest.mark.usefixtures("stub_tensor_io")
def test_ema_checkpoint_completeness_aligned_across_stores_listing_and_watch(tmp_path: Path) -> None:
    local_src = tmp_path / "src"
    r1 = save_checkpoint(
        local_src / "checkpoints", 1,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        weights={}, optimizer_state={}, ema_weights={}, ema_step=1,
        optimizer_updates=1, online_policy_id="sess:1",
    )
    r2 = save_checkpoint(
        local_src / "checkpoints", 2,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        weights={}, optimizer_state={}, ema_weights={}, ema_step=2,
        optimizer_updates=2, online_policy_id="sess:2",
    )

    local_storage_root = tmp_path / "local-storage"
    durable = local_storage_root / "exp-ema" / "checkpoints"
    local_store = CheckpointStore(durable, local_src, _TRAINING)
    assert local_store.sync(r1)
    assert local_store.sync(r2)

    backend, client = make_s3_backend("s3://bucket")
    s3_loc = backend.location
    s3_store = S3CheckpointStore(backend, "exp-ema", _TRAINING)
    assert s3_store.sync(r1)
    assert s3_store.sync(r2)

    # Remove ema_model.pt from round-2 in both local and S3 stores -> all completeness checks must fall back to round-1.
    ema_bytes = (durable / "round-2" / EMA_WEIGHTS_NAME).read_bytes()
    (durable / "round-2" / EMA_WEIGHTS_NAME).unlink()
    del client.objects[("bucket", f"experiments/exp-ema/checkpoints/round-2/{EMA_WEIGHTS_NAME}")]

    local_loc = parse_storage(local_storage_root)
    assert local_loc is not None
    assert checkpoint_store.latest_complete_checkpoint(durable).completed_rounds == 1
    assert restore_remote_checkpoint(backend, "exp-ema", tmp_path / "resumed-1").metadata.completed_rounds == 1
    assert list_storage(local_loc)["experiments"] == [{"name": "exp-ema", "latest_round": 1}]
    assert list_storage(s3_loc, backend=backend)["experiments"] == [{"name": "exp-ema", "latest_round": 1}]
    assert inspect_remote_experiment(backend, "exp-ema")["latest_checkpoint_round"] == 1

    # Restore ema_model.pt for round-2 -> all completeness checks must agree on round-2.
    (durable / "round-2" / EMA_WEIGHTS_NAME).write_bytes(ema_bytes)
    client.objects[("bucket", f"experiments/exp-ema/checkpoints/round-2/{EMA_WEIGHTS_NAME}")] = ema_bytes

    assert checkpoint_store.latest_complete_checkpoint(durable).completed_rounds == 2
    assert restore_remote_checkpoint(backend, "exp-ema", tmp_path / "resumed-2").metadata.completed_rounds == 2
    assert list_storage(local_loc)["experiments"] == [{"name": "exp-ema", "latest_round": 2}]
    assert list_storage(s3_loc, backend=backend)["experiments"] == [{"name": "exp-ema", "latest_round": 2}]
    assert inspect_remote_experiment(backend, "exp-ema")["latest_checkpoint_round"] == 2


def test_open_readonly_checkpoint_relative_path_and_explicit_missing_with_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.checkpoint_store import open_readonly_checkpoint

    monkeypatch.chdir(tmp_path)
    rel_round = Path("exports/exp-rel/checkpoints/round-3")
    saved = save_checkpoint(
        rel_round.parent,
        completed_rounds=3,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        weights={},
        optimizer_state={},
        optimizer_updates=3,
        online_policy_id="sess:3",
    )
    assert saved.directory == rel_round

    backend, _ = make_s3_backend("s3://bucket")
    s3_store = S3CheckpointStore(backend, "exp-remote", _TRAINING)
    assert s3_store.sync(saved)

    # Multi-segment relative path without `./` prefix still resolves locally even when remote/local_root is set.
    with open_readonly_checkpoint(
        "exports/exp-rel/checkpoints/round-3", remote=backend, scratch_parent=tmp_path / "scratch",
    ) as meta:
        assert meta.completed_rounds == 3
        assert meta.directory == rel_round

    # Explicit nonexistent Path must fail locally instead of falling through to remote with the same name.
    with (
        pytest.raises(CheckpointError, match="Could not find checkpoint source"),
        open_readonly_checkpoint(Path("exp-remote"), remote=backend, scratch_parent=tmp_path / "scratch"),
    ):
        pass
