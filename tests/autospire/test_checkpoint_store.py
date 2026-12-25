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


def _save(experiment: Path, completed_rounds: int) -> CheckpointMetadata:
    return save_checkpoint(
        experiment / "checkpoints", completed_rounds,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=completed_rounds,
        online_policy_id=f"sess:{completed_rounds}",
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

    curriculum: JSONObject = {"progress": {"Ironclad": {"ascension": 1, "consecutivePasses": 0}}}
    updated = update_checkpoint_progress(
        local / "checkpoints", 2, online_policy_id="sess:2", optimizer_updates=2,
        curriculum_state=curriculum, evaluated_round=2,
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
    assert restored.curriculum_state == curriculum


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
        local / "checkpoints", 1, online_policy_id="sess:1", optimizer_updates=1, curriculum_state=None, evaluated_round=1,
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


def test_resume_cli_recovers_safetensors_and_curriculum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.chdir(tmp_path)
    local, durable, recovered = (tmp_path / name for name in ("local", "store", "recovered"))
    store = CheckpointStore(durable, local, _TRAINING)
    curriculum: JSONObject = {"progress": {"Ironclad": 1}}

    for completed_rounds in (1, 2):
        saved = save_checkpoint(
            local / "checkpoints", completed_rounds,
            model_configuration={"width": 16},
            vocabulary=_VOCAB,
            optimizer_configuration=_OPTIMIZER,
            weights={"weight": torch.tensor([float(completed_rounds)])},
            optimizer_state={
                "step": torch.tensor(completed_rounds, dtype=torch.int64),
                "scene_encoder_ema.weight": torch.tensor([0.5]),
            },
            optimizer_updates=completed_rounds, curriculum_state=curriculum,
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
    assert restored.optimizer_state["scene_encoder_ema.weight"].tolist() == [0.5]
    assert restored.metadata.curriculum_state == curriculum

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
        assert restored is None
        assert directory == experiment and mirror is None
        calls.append((model, training))
        if len(calls) == 1:
            checkpoint_store.save_configuration(store, {"width": 16}, _TRAINING)
            _save(directory, 1)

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
        optimizer_configuration={}, curriculum_state=None, evaluated_round=0,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
        assert entered.wait(timeout=1.0)
        f2 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
        release.set()
        f1.result(timeout=2.0)
        f2.result(timeout=2.0)
    assert max_active == 1


def test_prune_rounds_preserves_complete_milestones_and_prunes_non_milestones_and_incomplete() -> None:
    complete = {0, 64, 512, 576, 1024, 1088, 1152}
    # 1536 is an incomplete milestone directory; 576 and 1088 are non-milestones; 1152 & 1216 are rolling last 2.
    rounds = sorted([0, 64, 512, 576, 1024, 1088, 1152, 1216, 1536], reverse=True)
    complete.add(1216)
    removed: list[int] = []
    checkpoint_store._prune_rounds(
        rounds,
        1216,
        is_complete=lambda index: index in complete,
        remove=removed.append,
        archive_every_rounds=512,
    )
    assert set(removed) == {0, 64, 576, 1088}

    # An incomplete milestone older than keep_from is still pruned.
    removed_incomplete: list[int] = []
    checkpoint_store._prune_rounds(
        sorted([512, 1024, 1536, 1600, 1664], reverse=True),
        1664,
        is_complete=lambda index: index in {512, 1600, 1664},
        remove=removed_incomplete.append,
        archive_every_rounds=512,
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
    with pytest.raises(ValueError, match="archive_every_rounds"):
        checkpoint_store.S3CheckpointStore(fake, "exp", _TRAINING, archive_every_rounds=-1)  # type: ignore[arg-type]

    local = tmp_path / "local"
    store = checkpoint_store.S3CheckpointStore(fake, "exp", _TRAINING)  # type: ignore[arg-type]
    assert store.archive_every_rounds == 512

    # Sync complete rounds: 512 (milestone), 576 (non-milestone), 1088, 1152; plus an incomplete round-1024.
    fake.files["experiments/exp/checkpoints/round-1024/model.pt"] = b"partial"
    for r in (512, 576, 1088, 1152):
        assert store.sync(_save(local, r))

    remaining = set(fake.list_prefixes("experiments/exp/checkpoints"))
    assert remaining == {"round-512", "round-1088", "round-1152"}


def test_checkpoint_publisher_publish_if_due_emits_milestone_and_does_not_coalesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from collections import deque

    from autospire.training._support import PolicyVersion
    from autospire.training.curriculum import CurriculumState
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
            curriculum=object.__new__(CurriculumState),
            ready=None,
            evaluated_round=0,
        )

    async def _run() -> None:
        await pub.publish_if_due(_state(64), final=False)
        await pub.publish_if_due(_state(512), final=False)
        await pub.publish_if_due(_state(100), final=False)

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
            optimizer_configuration={}, curriculum_state=None, evaluated_round=0,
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
    assert published == [(64, "periodic"), (512, "milestone")]
