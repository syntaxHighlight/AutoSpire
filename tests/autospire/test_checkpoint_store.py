import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from autospire.cli import main
from autospire.json_types import JSONObject, JSONValue
from autospire.training import checkpoint, checkpoint_store
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    save_checkpoint,
    update_checkpoint_progress,
)
from autospire.training.checkpoint_store import CheckpointStore, restore_checkpoint

_TRAINING: JSONObject = {"trainingSeed": 2**64 - 1}
_OPTIMIZER: JSONObject = {"learningRate": 0.0003}
_VOCAB: JSONObject = {"recipeVocabularyID": "vocab-1", "tableSize": 100}


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def write(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint, "_write_arrays", write)


def _save(
    experiment: Path,
    completed_rounds: int,
    *,
    archived: bool = False,
    training_configuration: JSONObject | None = None,
) -> CheckpointMetadata:
    return save_checkpoint(
        experiment / "checkpoints", completed_rounds,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=completed_rounds,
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


def test_store_failed_progress_update_keeps_only_copy_recoverable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_checkpoint_publisher_serializes_concurrent_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from autospire.training import publication

    active = 0
    max_active = 0
    guard = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def slow_prune(checkpoint: CheckpointMetadata, *, keep_rounds: frozenset[int] = frozenset()) -> None:
        nonlocal active, max_active
        del checkpoint, keep_rounds
        with guard:
            active += 1
            max_active = max(max_active, active)
        entered.set()
        release.wait(timeout=1.0)
        with guard:
            active -= 1

    monkeypatch.setattr(publication, "prune_checkpoints", slow_prune)
    pub = object.__new__(publication.CheckpointPublisher)
    pub._prune_lock = threading.Lock()
    meta = CheckpointMetadata(
        directory=tmp_path, completed_rounds=1, optimizer_updates=1,
        online_policy_id="policy:1", model_configuration={}, vocabulary={},
        optimizer_configuration={}, evaluated_round=0,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
        assert entered.wait(timeout=1.0)
        f2 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
        release.set()
        f1.result(timeout=2.0)
        f2.result(timeout=2.0)
    assert max_active == 1


def test_prune_rounds_preserves_archived_and_unknown_and_prunes_unarchived() -> None:
    complete = {0, 64, 512, 576, 1024, 1088, 1152, 1216}
    archived = {512, 1024}
    unknown = {256}
    # 1536 is an incomplete newer directory; 256 has unknown eligibility; 512 & 1024 are archived; 1152 & 1216 are rolling last 2.
    rounds = sorted([0, 64, 256, 512, 576, 1024, 1088, 1152, 1216, 1536], reverse=True)
    removed: list[int] = []
    reported_unknown: list[int] = []
    checkpoint_store._prune_rounds(
        rounds,
        1216,
        is_complete=lambda index: index in complete,
        archive_status=lambda index: (
            "archived" if index in archived else ("unknown" if index in unknown else "unarchived")
        ),
        remove=removed.append,
        on_unknown=reported_unknown.append,
    )
    assert set(removed) == {0, 64, 576, 1088}
    assert reported_unknown == [256]

    # An incomplete unarchived round older than keep_from is pruned, while archived or unknown ones are preserved.
    removed_incomplete: list[int] = []
    checkpoint_store._prune_rounds(
        sorted([512, 1024, 1536, 1600, 1664], reverse=True),
        1664,
        is_complete=lambda index: index in {512, 1600, 1664},
        archive_status=lambda index: "archived" if index == 512 else "unarchived",
        remove=removed_incomplete.append,
    )
    assert set(removed_incomplete) == {1024, 1536}


@pytest.mark.usefixtures("stub_tensor_io")
def test_s3_checkpoint_store_retains_complete_milestones_and_validates_interval(tmp_path: Path) -> None:
    class _FakeS3:
        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}
            self.purged: list[str] = []

        def target(self, prefix: str) -> str:
            return f"s3://bucket/{prefix}"

        def list_prefixes(self, prefix: str) -> list[str]:
            head = f"{prefix}/"
            return sorted({
                key[len(head):].split("/", 1)[0]
                for key in self.files
                if key.startswith(head) and "/" in key[len(head):]
            })

        def list_files(self, prefix: str) -> list[str]:
            head = f"{prefix}/"
            return sorted(key[len(head):] for key in self.files if key.startswith(head))

        def upload_file(self, source: Path, key: str) -> None:
            self.files[key] = source.read_bytes()

        def upload_json(self, data: JSONValue, key: str) -> None:
            self.files[key] = json.dumps(data).encode()

        def delete_file(self, key: str) -> None:
            self.files.pop(key, None)

        def read_bytes(self, key: str) -> bytes:
            return self.files[key]

        def purge(self, prefix: str) -> None:
            self.purged.append(prefix)
            head = f"{prefix}/"
            for key in [k for k in self.files if k.startswith(head)]:
                del self.files[key]

    fake = _FakeS3()
    local = tmp_path / "local"
    store = checkpoint_store.S3CheckpointStore(fake, "exp", _TRAINING)  # type: ignore[arg-type]

    # Sync complete rounds: 512 (archived=True), 576 (unarchived), 1088, 1152; plus an incomplete round-1024.
    fake.files["experiments/exp/checkpoints/round-1024/model.pt"] = b"partial"
    for r, is_arch in ((512, True), (576, False), (1088, False), (1152, False)):
        assert store.sync(_save(local, r, archived=is_arch))

    remaining = set(fake.list_prefixes("experiments/exp/checkpoints"))
    assert remaining == {"round-512", "round-1088", "round-1152"}


def test_checkpoint_publisher_publish_if_due_emits_milestone_and_does_not_coalesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from collections import deque

    from autospire.training._support import PolicyVersion
    from autospire.training.publication import CheckpointPublisher, TrainingState

    published: list[tuple[int, str]] = []

    pub = object.__new__(CheckpointPublisher)
    pub.local = None
    pub.checkpoint_every_rounds = 64
    pub.checkpoint_archive_every_rounds = 512
    pub._mirror_queue = deque()
    pub._mirror_task = None

    async def fake_publish(self: CheckpointPublisher, state: TrainingState, reason: str) -> tuple[Path | None, float]:
        del self
        published.append((state.version.completed_rounds, reason))
        return tmp_path / f"round-{state.version.completed_rounds}", 0.0

    monkeypatch.setattr(CheckpointPublisher, "publish", fake_publish)

    def _state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(policy_id=f"p:{completed}", completed_rounds=completed, optimizer_updates=completed),
            ready=None,
            evaluated_round=0,
        )

    async def _run() -> None:
        await pub.publish_if_due(_state(64), final=False)
        await pub.publish_if_due(_state(512), final=False)
        await pub.publish_if_due(_state(100), final=False)
        await pub.publish_if_due(_state(101), final=False, promoted=True)

        # Verify _enqueue_mirror does not coalesce milestone entries.
        done_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(0))
        await done_task

        class _DoneTask:
            def done(self) -> bool:
                return False

        pub._mirror_task = _DoneTask()  # type: ignore[assignment]
        m1 = CheckpointMetadata(
            directory=tmp_path / "r1", completed_rounds=64, optimizer_updates=64,
            online_policy_id="p:64", model_configuration={}, vocabulary={},
            optimizer_configuration={}, evaluated_round=0,
        )
        m2 = replace(m1, completed_rounds=128)
        m3 = replace(m1, completed_rounds=512)
        m4 = replace(m1, completed_rounds=576)
        pub._enqueue_mirror(m1, "periodic")
        pub._enqueue_mirror(m2, "periodic")
        pub._enqueue_mirror(m3, "milestone")
        pub._enqueue_mirror(m4, "periodic")
        assert [(m.completed_rounds, r) for m, r in pub._mirror_queue] == [
            (64, "periodic"),
            (128, "periodic"),
            (512, "milestone"),
            (576, "periodic"),
        ]

    asyncio.run(_run())
    assert published == [(64, "periodic"), (512, "milestone"), (101, "curriculum")]


class _InMemoryS3:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.purged: list[str] = []
        self.fail_upload_keys: set[str] = set()

    def target(self, prefix: str) -> str:
        return f"s3://bucket/{prefix}"

    def list_prefixes(self, prefix: str) -> list[str]:
        head = f"{prefix}/"
        return sorted({
            key[len(head):].split("/", 1)[0]
            for key in self.files
            if key.startswith(head) and "/" in key[len(head):]
        })

    def list_files(self, prefix: str) -> list[str]:
        head = f"{prefix}/"
        return sorted(key[len(head):] for key in self.files if key.startswith(head))

    def upload_file(self, source: Path, key: str) -> None:
        from autospire.storage import StorageError

        if key in self.fail_upload_keys:
            raise StorageError(f"injected upload failure: {key}")
        self.files[key] = source.read_bytes()

    def upload_json(self, data: JSONValue, key: str) -> None:
        from autospire.storage import StorageError

        if key in self.fail_upload_keys:
            raise StorageError(f"injected upload failure: {key}")
        self.files[key] = json.dumps(data).encode()

    def delete_file(self, key: str) -> None:
        self.files.pop(key, None)

    def read_bytes(self, key: str) -> bytes:
        return self.files[key]

    def download_files(self, pairs: list[tuple[str, Path]]) -> None:
        for key, dest in pairs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.files[key])

    def purge(self, prefix: str) -> None:
        self.purged.append(prefix)
        head = f"{prefix}/"
        for key in [k for k in self.files if k.startswith(head)]:
            del self.files[key]


def test_publisher_mirrors_same_round_curriculum_change_without_another_tensor_upload(tmp_path: Path) -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from autospire.config import TrainingConfig
    from autospire.training._support import PolicyVersion
    from autospire.training.curriculum import CurriculumState
    from autospire.training.optimizing import make_optimizer
    from autospire.training.publication import CheckpointPublisher, TrainingState
    from autospire.training.rloo_math import CurriculumObservation
    from tests.autospire._support_fields import base_training_fields

    config = TrainingConfig.from_json(base_training_fields(curriculum={"initialAscension": 8, "consecutivePasses": 1}))
    before = CurriculumState.initial(config)
    before = before.observe([CurriculumObservation("Ironclad", 8, 2, 4)])
    after, decisions = before.advance([{
        "character": "Ironclad", "target_ascension": 8, "greedy": True, "wins": 2,
        "verified_terminal_runs": 2, "attempts": 2,
    }])
    assert decisions[0]["promoted"] is True
    model = torch.nn.Linear(1, 1)
    opt_cfg = config.optimizer_configuration()
    remote = _InMemoryS3()
    prefix = "experiments/exp/checkpoints/round-2"
    store = checkpoint_store.S3CheckpointStore(remote, "exp", config.fields)  # ty: ignore[invalid-argument-type]

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as learner:
            publisher = CheckpointPublisher(
                directory=tmp_path / "checkpoints", mirror=store, learner=learner, emit=lambda _: None,
                model=model, optimizer=make_optimizer(model, opt_cfg), model_configuration={"width": 1},
                vocabulary=_VOCAB, optimizer_configuration=opt_cfg, configuration=config, local=None, confirmed=None,
            )
            state = TrainingState(PolicyVersion(2, 0, "policy:2"), None, 2, curriculum=before)
            try:
                await publisher.publish(state, "periodic")
                await publisher.flush()
                assert json.loads(remote.files[f"{prefix}/checkpoint.json"])["curriculum_state"] == before.to_json()
                remote.fail_upload_keys.update({f"{prefix}/model.pt", f"{prefix}/optimizer.pt"})
                await publisher.publish_if_due(replace(state, curriculum=after), final=False, promoted=True)
                await publisher.flush()
                assert publisher.confirmed is publisher.local
                restored = json.loads(remote.files[f"{prefix}/checkpoint.json"])["curriculum_state"]
                assert CurriculumState.from_json(config, restored) == after
                assert checkpoint.read_checkpoint_metadata(publisher.directory, 2).curriculum_state == after.to_json()
            finally:
                await publisher.close()

    asyncio.run(exercise())


@pytest.mark.usefixtures("stub_tensor_io")
def test_changing_archive_interval_respects_persisted_archive_identity_only(tmp_path: Path) -> None:
    fake = _InMemoryS3()
    local = tmp_path / "local"
    store_initial = checkpoint_store.S3CheckpointStore(fake, "exp", _TRAINING)  # type: ignore[arg-type]
    for r, archived in ((512, True), (576, False), (1024, True)):
        assert store_initial.sync(_save(local, r, archived=archived))

    # Reopening a fresh store preserves persisted archived=True rounds during prune.
    store_next = checkpoint_store.S3CheckpointStore(fake, "exp", _TRAINING)  # type: ignore[arg-type]
    for r in (1088, 1152):
        assert store_next.sync(_save(local, r, archived=False))

    remaining = set(fake.list_prefixes("experiments/exp/checkpoints"))
    assert remaining == {"round-512", "round-1024", "round-1088", "round-1152"}

    # Rounds explicitly marked archived=False are pruned even on milestone-numbered rounds.
    store_explicit = checkpoint_store.S3CheckpointStore(fake, "explicit", _TRAINING)  # type: ignore[arg-type]
    for r in (4096, 6144, 6208, 6272):
        assert store_explicit.sync(_save(local / "explicit", r, archived=False))
    assert set(fake.list_prefixes("experiments/explicit/checkpoints")) == {"round-6208", "round-6272"}

    # Local durable CheckpointStore also preserves archived=True rounds.
    durable = tmp_path / "durable"
    local_store = CheckpointStore(durable, local, _TRAINING)
    for r, archived in ((512, True), (576, False), (640, False), (704, False)):
        assert local_store.sync(_save(local / "mirror", r, archived=archived))
    assert {p.name for p in durable.iterdir() if p.is_dir()} == {"round-512", "round-640", "round-704"}


def test_archive_upload_failure_keeps_local_copy_protected_and_reports_on_final(tmp_path: Path) -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from autospire.config import ModelConfig, TrainingConfig
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import PolicyVersion
    from autospire.training.optimizing import make_optimizer
    from autospire.training.publication import CheckpointPublisher, TrainingState

    fake = _InMemoryS3()
    model_cfg = ModelConfig(16, 2, "A")
    training_fields: JSONObject = {
        "rounds": 576, "groupsPerRound": 1, "groupSize": 4, "rolloutConcurrency": 2,
        "rolloutBatchWorkLimit": 65536, "trainingSeed": 20261121, "learningRate": 0.0003,
        "checkpointArchiveEveryRounds": 512,
        "engine": {
            "fork": "vendor/spire-sim", "character": "Ironclad", "ascension": 0,
            "decisionBudget": 1500, "timeoutSeconds": 120,
        },
    }
    training_cfg = TrainingConfig.from_json(training_fields)
    opt_cfg = training_cfg.optimizer_configuration()
    model = recipe_policy(8, model_cfg, device="cpu")
    optimizer = make_optimizer(model, opt_cfg)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()

    store = checkpoint_store.S3CheckpointStore(fake, "exp", training_fields)  # type: ignore[arg-type]
    fake.fail_upload_keys.add("experiments/exp/checkpoints/round-512/checkpoint.json")
    events: list[JSONValue] = []

    def make_state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(completed_rounds=completed, optimizer_updates=1, policy_id=f"p:{completed}"),
            ready=None,
            evaluated_round=0,
        )

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            pub = CheckpointPublisher(
                directory=tmp_path / "checkpoints",
                mirror=store,
                learner=learner,
                emit=events.append,
                model=model,
                optimizer=optimizer,
                model_configuration=model_cfg.to_json(),
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_cfg,
                configuration=training_cfg,
                local=None,
                confirmed=None,
                checkpoint_every_rounds=64,
                checkpoint_archive_every_rounds=512,
            )
            try:
                # Persist the archive flag before the remote upload.
                await pub.publish_if_due(make_state(512), final=False)
                await pub.flush()
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert json.loads((tmp_path / "checkpoints/round-512/checkpoint.json").read_bytes())["archived"] is True
                assert 512 in pub.failed_archive_rounds
                assert 512 in pub._protected_rounds()

                # Round 576 periodic succeeds locally & remotely; local round-512 must remain protected!
                await pub.publish_if_due(make_state(576), final=False)
                await pub.flush()
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert (tmp_path / "checkpoints/round-576/checkpoint.json").is_file()
                assert "experiments/exp/checkpoints/round-576/checkpoint.json" in fake.files
                assert "experiments/exp/checkpoints/round-512/checkpoint.json" not in fake.files

                # Final drain while round 512 still fails must explicitly raise and keep local round-512 intact.
                with pytest.raises(CheckpointError, match="round-512"):
                    await pub.publish_if_due(make_state(576), final=True)
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_archive_incomplete" for e in events)

                # Once remote recovers, final drain retries and uploads round-512 cleanly.
                fake.fail_upload_keys.clear()
                await pub.publish_if_due(make_state(576), final=True)
                assert not pub.failed_archive_rounds
                assert "experiments/exp/checkpoints/round-512/checkpoint.json" in fake.files
            finally:
                await pub.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("injected_error", ["boto3_s3_upload_failed", "unexpected_runtime"])
def test_real_s3_backend_archive_upload_failure_and_unexpected_mirror_error_preserve_local_archive(
    tmp_path: Path, injected_error: str,
) -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import boto3.exceptions
    import torch

    from autospire.config import ModelConfig, TrainingConfig
    from autospire.storage import S3Backend, parse_storage
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import PolicyVersion
    from autospire.training.optimizing import make_optimizer
    from autospire.training.publication import CheckpointPublisher, TrainingState
    from tests.autospire.test_storage import FakeS3Client

    class FaultyS3Client(FakeS3Client):
        def __init__(self) -> None:
            super().__init__()
            self.fail_key: str | None = "experiments/exp/checkpoints/round-512/checkpoint.json"

        def upload_file(self, Filename: str, Bucket: str, Key: str, Config: object = None) -> None:
            if Key == self.fail_key:
                if injected_error == "boto3_s3_upload_failed":
                    raise boto3.exceptions.S3UploadFailedError(f"Failed to upload {Filename} to {Bucket}/{Key}")
                raise RuntimeError("unexpected non-SDK mirror failure")
            super().upload_file(Filename, Bucket, Key, Config=Config)

    client = FaultyS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=client)

    model_cfg = ModelConfig(16, 2, "A")
    training_fields: JSONObject = {
        "rounds": 576, "groupsPerRound": 1, "groupSize": 4, "rolloutConcurrency": 2,
        "rolloutBatchWorkLimit": 65536, "trainingSeed": 20261121, "learningRate": 0.0003,
        "checkpointArchiveEveryRounds": 512,
        "engine": {
            "fork": "vendor/spire-sim", "character": "Ironclad", "ascension": 0,
            "decisionBudget": 1500, "timeoutSeconds": 120,
        },
    }
    training_cfg = TrainingConfig.from_json(training_fields)
    opt_cfg = training_cfg.optimizer_configuration()
    model = recipe_policy(8, model_cfg, device="cpu")
    optimizer = make_optimizer(model, opt_cfg)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()

    store = checkpoint_store.S3CheckpointStore(backend, "exp", training_fields)
    events: list[JSONValue] = []

    def make_state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(completed_rounds=completed, optimizer_updates=1, policy_id=f"p:{completed}"),
            ready=None,
            evaluated_round=0,
        )

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            pub = CheckpointPublisher(
                directory=tmp_path / "checkpoints",
                mirror=store,
                learner=learner,
                emit=events.append,
                model=model,
                optimizer=optimizer,
                model_configuration=model_cfg.to_json(),
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_cfg,
                configuration=training_cfg,
                local=None,
                confirmed=None,
                checkpoint_every_rounds=64,
                checkpoint_archive_every_rounds=512,
            )
            try:
                await pub.publish_if_due(make_state(512), final=False)
                # Let the background mirror task finish on its own before enqueueing round 576.
                assert pub._mirror_task is not None
                if injected_error == "boto3_s3_upload_failed":
                    await pub.flush()
                    assert 512 in pub.failed_archive_rounds
                    assert 512 in pub.protected_archive_rounds
                    assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_mirror_failed" for e in events)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()

                    # Publish round 576 and flush: local round-512 must remain protected and intact.
                    await pub.publish_if_due(make_state(576), final=False)
                    await pub.flush()
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                    assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") not in client.objects

                    # Final drain while still failing raises and keeps local round-512 intact.
                    with pytest.raises(CheckpointError, match="round-512"):
                        await pub.publish_if_due(make_state(576), final=True)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()

                    # Once remote recovers, retry succeeds, protection lifts, and local round-512 can be pruned.
                    client.fail_key = None
                    await pub.publish_if_due(make_state(576), final=True)
                    assert not pub.failed_archive_rounds
                    assert not pub.protected_archive_rounds
                    assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") in client.objects
                    assert not (tmp_path / "checkpoints/round-512").exists()
                else:
                    # Wait for background task to terminate without calling flush first (reproduces silent replacement).
                    while not pub._mirror_task.done():
                        await asyncio.sleep(0.01)
                    assert 512 in pub.failed_archive_rounds
                    assert 512 in pub.protected_archive_rounds
                    assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_mirror_failed" for e in events)
                    # Enqueueing the next round must reap and surface the unexpected error, never deleting round-512.
                    with pytest.raises(RuntimeError, match="unexpected non-SDK mirror failure"):
                        await pub.publish_if_due(make_state(576), final=False)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                    with pytest.raises(RuntimeError, match="unexpected non-SDK mirror failure"):
                        await pub.flush()
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
            finally:
                await pub.close()

    asyncio.run(exercise())


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("backend_kind", ["local", "s3"])
@pytest.mark.parametrize(
    ("scenario", "expect_512_kept"),
    [
        ("corrupt_negative_updates", True),
        ("corrupt_json", True),
        ("read_error", True),
        ("incomplete_no_manifest", False),
        ("archived_interval_zero", True),
        ("unarchived_matching_interval", False),
    ],
)
def test_archive_eligibility_three_state_matrix_for_local_and_s3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend_kind: str,
    scenario: str,
    expect_512_kept: bool,
) -> None:
    import errno

    from botocore.exceptions import ClientError

    from autospire.storage import S3Backend, parse_storage
    from tests.autospire.test_storage import FakeS3Client

    local_src = tmp_path / "src"
    is_archived_512 = scenario != "unarchived_matching_interval"
    ckpt_512 = _save(local_src, 512, archived=is_archived_512)
    ckpt_576 = _save(local_src, 576, archived=False)
    ckpt_640 = _save(local_src, 640, archived=False)

    if backend_kind == "local":
        durable = tmp_path / "durable"
        store_init = CheckpointStore(durable, local_src, _TRAINING)
        assert store_init.sync(ckpt_512)
        assert store_init.sync(ckpt_576)

        r512_dir = durable / "round-512"
        if scenario == "corrupt_negative_updates":
            doc = json.loads((r512_dir / "checkpoint.json").read_bytes())
            doc["optimizer"]["updates"] = -1
            (r512_dir / "checkpoint.json").write_text(json.dumps(doc), encoding="utf-8")
        elif scenario == "corrupt_json":
            (r512_dir / "checkpoint.json").write_bytes(b"{corrupt")
        elif scenario == "incomplete_no_manifest":
            (r512_dir / "checkpoint.json").unlink()
            (r512_dir / "optimizer.pt").unlink()

        before_512 = {p.name: p.read_bytes() for p in r512_dir.iterdir() if p.is_file()}
        store_next = CheckpointStore(durable, local_src, _TRAINING)

        if scenario == "read_error":
            real_open = checkpoint._open_regular

            def fail_open(path: Path):
                if path == r512_dir / "checkpoint.json":
                    raise OSError(errno.EIO, "simulated local manifest read error")
                return real_open(path)

            monkeypatch.setattr(checkpoint, "_open_regular", fail_open)
            with pytest.raises(OSError, match="simulated local manifest read error"):
                store_next.sync(ckpt_640)
        else:
            assert store_next.sync(ckpt_640)

        if expect_512_kept:
            assert r512_dir.is_dir()
            after_512 = {p.name: p.read_bytes() for p in r512_dir.iterdir() if p.is_file()}
            assert after_512 == before_512
            if scenario in ("corrupt_negative_updates", "corrupt_json"):
                assert "round-512" in capsys.readouterr().err
        else:
            assert not r512_dir.exists()
        return

    # S3 path with real S3Backend + FakeS3Client.
    class FaultyReadS3Client(FakeS3Client):
        def __init__(self) -> None:
            super().__init__()
            self.fail_get_key: str | None = None

        def get_object(self, *, Bucket: str, Key: str):
            if Key == self.fail_get_key:
                raise ClientError(
                    {"Error": {"Code": "InternalError", "Message": "simulated S3 read error"}},
                    "GetObject",
                )
            return super().get_object(Bucket=Bucket, Key=Key)

    client = FaultyReadS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=client)

    store_init_s3 = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    assert store_init_s3.sync(ckpt_512)
    assert store_init_s3.sync(ckpt_576)

    prefix_512 = "experiments/exp/checkpoints/round-512"
    manifest_key = ("bucket", f"{prefix_512}/checkpoint.json")
    if scenario == "corrupt_negative_updates":
        doc = json.loads(client.objects[manifest_key].decode("utf-8"))
        doc["optimizer"]["updates"] = -1
        client.objects[manifest_key] = json.dumps(doc).encode("utf-8")
    elif scenario == "corrupt_json":
        client.objects[manifest_key] = b"{corrupt"
    elif scenario == "read_error":
        client.fail_get_key = manifest_key[1]
    elif scenario == "incomplete_no_manifest":
        del client.objects[manifest_key]
        del client.objects[("bucket", f"{prefix_512}/optimizer.pt")]

    before_s3 = {k: v for k, v in client.objects.items() if k[1].startswith(f"{prefix_512}/")}
    store_next_s3 = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    assert store_next_s3.sync(ckpt_640)

    after_s3 = {k: v for k, v in client.objects.items() if k[1].startswith(f"{prefix_512}/")}
    if expect_512_kept:
        assert after_s3 == before_s3
        if scenario in ("corrupt_negative_updates", "corrupt_json", "read_error"):
            assert "round-512" in capsys.readouterr().err
    else:
        assert not after_s3


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("fault", ["io_error", "permission_error", "corrupt_manifest", "identity_conflict"])
def test_store_does_not_overwrite_three_file_target_on_read_error_corrupt_or_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    import errno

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
    import asyncio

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
    from autospire.storage import StorageError

    cfg_64: JSONObject = {"rounds": 64}
    cfg_128: JSONObject = {"rounds": 128}
    local = tmp_path / "local"
    ckpt_64 = _save(local, 64, training_configuration=cfg_64)
    ckpt_128 = _save(local, 128, training_configuration=cfg_128)

    # 1. S3CheckpointStore failure boundaries.
    fake = _InMemoryS3()
    store1 = checkpoint_store.S3CheckpointStore(fake, "exp", cfg_64)  # type: ignore[arg-type]
    assert store1.sync(ckpt_64)
    assert json.loads(fake.files["experiments/exp/checkpoints/training.json"]) == cfg_64

    store2 = checkpoint_store.S3CheckpointStore(
        fake, "exp", cfg_128, restored=ckpt_64, sync_training=True,  # type: ignore[arg-type]
    )
    key_map = {
        "tensor": "experiments/exp/checkpoints/round-128/optimizer.pt",
        "manifest": "experiments/exp/checkpoints/round-128/checkpoint.json",
        "root_training_json": "experiments/exp/checkpoints/training.json",
    }
    fake.fail_upload_keys.add(key_map[fail_boundary])
    with pytest.raises(StorageError):
        store2.sync(ckpt_128)

    restored_s3 = checkpoint_store.restore_remote_checkpoint(fake, "exp", tmp_path / f"s3-restored-{fail_boundary}")  # type: ignore[arg-type]
    if fail_boundary == "root_training_json":
        # Even though root training.json still holds stale rounds=64, round-128 manifest binds rounds=128.
        assert json.loads(fake.files["experiments/exp/checkpoints/training.json"]) == cfg_64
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
    from autospire.storage import S3Backend, parse_storage
    from autospire.training.checkpoint_store import open_readonly_checkpoint, restore_remote_checkpoint
    from tests.autospire.test_storage import FakeS3Client

    local_root = tmp_path / "local-storage"
    exp_dir = local_root / "exp1"
    r1 = _save(exp_dir, 1, training_configuration={"rounds": 10})
    r2 = _save(exp_dir, 2, training_configuration={"rounds": 10})
    # Remove optimizer.pt from round-2 so R1 has 3 files and R2 has only model.pt + checkpoint.json.
    (r2.directory / "optimizer.pt").unlink()

    client = FakeS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=client)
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
    from autospire.cli import build_parser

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
    from autospire.storage import S3Backend, list_storage, parse_storage
    from autospire.storage_watch import inspect_remote_experiment
    from autospire.training.checkpoint import EMA_WEIGHTS_NAME
    from autospire.training.checkpoint_store import S3CheckpointStore, restore_remote_checkpoint
    from tests.autospire.test_storage import FakeS3Client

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

    client = FakeS3Client()
    s3_loc = parse_storage("s3://bucket")
    assert s3_loc is not None
    backend = S3Backend(s3_loc, client=client)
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
