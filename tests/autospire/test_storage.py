"""Unit tests for unified local/S3 storage, remote checkpoint sync, and dashboard snapshot publishing."""

from __future__ import annotations

import gzip
import json
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from autospire.config import MOONLIGHT_MUON_KIND
from autospire.storage import (
    DashboardPublisher,
    S3Backend,
    S3CheckpointStore,
    StorageError,
    archive_run_to_remote,
    dashboard_run_key,
    parse_storage,
    publish_benchmark_snapshot,
    remote_experiment_exists,
    resolve_dashboard_storage,
    restore_remote_checkpoint,
)
from autospire.training import checkpoint as checkpoint_mod
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    CheckpointError,
    CheckpointMetadata,
    save_checkpoint,
    update_checkpoint_progress,
)


class FakeS3Client:
    """In-memory S3 client stand-in supporting the boto3 calls used by S3Backend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[str] = []
        self.batch_deletes: list[list[str]] = []

    def get_paginator(self, operation: str) -> _FakePaginator:
        assert operation == "list_objects_v2"
        return _FakePaginator(self)

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str = "", Delimiter: str = "", MaxKeys: int = 1000,
    ) -> dict[str, Any]:
        with self._lock:
            keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        if not Delimiter:
            return {"Contents": [{"Key": k} for k in keys[:MaxKeys]]}
        dirs: list[dict[str, str]] = []
        seen_dirs: set[str] = set()
        contents: list[dict[str, str]] = []
        for k in keys:
            rest = k.removeprefix(Prefix)
            if Delimiter in rest:
                head = rest.split(Delimiter, 1)[0]
                cp = f"{Prefix}{head}{Delimiter}"
                if cp not in seen_dirs:
                    seen_dirs.add(cp)
                    dirs.append({"Prefix": cp})
            else:
                contents.append({"Key": k})
        return {"CommonPrefixes": dirs, "Contents": contents}

    def upload_file(self, Filename: str, Bucket: str, Key: str, Config: Any = None) -> None:
        del Config
        data = Path(Filename).read_bytes()
        with self._lock:
            self.objects[(Bucket, Key)] = data
            self.uploads.append(Key)

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> None:
        del ContentType
        with self._lock:
            self.objects[(Bucket, Key)] = bytes(Body)
            self.uploads.append(Key)

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, BytesIO]:
        with self._lock:
            return {"Body": BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, Bucket: str, Key: str, Filename: str, Config: Any = None) -> None:
        del Config
        with self._lock:
            data = self.objects[(Bucket, Key)]
        Path(Filename).write_bytes(data)

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        with self._lock:
            self.objects.pop((Bucket, Key), None)

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> None:
        keys = [str(obj["Key"]) for obj in Delete.get("Objects", ())]
        with self._lock:
            self.batch_deletes.append(keys)
            for key in keys:
                self.objects.pop((Bucket, key), None)


class _FakePaginator:
    def __init__(self, client: FakeS3Client) -> None:
        self._client = client

    def paginate(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [self._client.list_objects_v2(**kwargs)]


def _make_local_checkpoint(base: Path, round_number: int) -> CheckpointMetadata:
    return save_checkpoint(
        base,
        round_number,
        model_configuration={"width": 256, "layers": 12},
        vocabulary={"recipeVocabularyID": "vocab-1", "tableSize": 100},
        optimizer_configuration={"kind": MOONLIGHT_MUON_KIND, "learningRate": 0.0003},
        weights={},
        optimizer_state={},
        optimizer_updates=round_number,
        online_policy_id=f"sess:{round_number}",
    )


def test_parse_storage_distinguishes_local_and_s3() -> None:
    assert parse_storage(None) is None
    assert parse_storage("  ") is None
    local = parse_storage("/root/autodl-tmp/AutoSpire")
    assert local is not None and not local.is_remote and local.path == Path("/root/autodl-tmp/AutoSpire")
    drive = parse_storage("/content/drive/MyDrive/Team /")
    assert drive is not None and parse_storage(drive.display()) == drive

    bare = parse_storage("s3://autospire")
    assert bare is not None and bare.is_remote and bare.bucket == "autospire" and bare.prefix == ""
    assert bare.display() == "s3://autospire"

    prefixed = parse_storage("s3://autospire/sub/")
    assert prefixed is not None and prefixed.is_remote and prefixed.bucket == "autospire" and prefixed.prefix == "sub"
    assert prefixed.display() == "s3://autospire/sub"

    with pytest.raises(ValueError, match="Invalid S3 storage URI"):
        parse_storage("s3://")


def test_s3_checkpoint_sync_skips_initial_throttles_periodic_and_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write_arrays(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint_mod, "_write_arrays", write_arrays)
    fake = FakeS3Client()
    loc = parse_storage("s3://autospire")
    assert loc is not None
    backend = S3Backend(loc, client=fake)
    assert not remote_experiment_exists(backend, "R1")

    store = S3CheckpointStore(backend, "R1", {"rounds": 100}, min_interval_seconds=1800.0)
    local_ckpts = tmp_path / "local_ckpts"

    # An interruption before the first commit must not publish the random initialization.
    initial = _make_local_checkpoint(local_ckpts, 0)
    assert store.sync(initial, reason="initial") is False
    assert store.sync(initial, reason="interrupt") is False
    assert not fake.uploads
    assert not remote_experiment_exists(backend, "R1")

    # First periodic sync succeeds; immediate second periodic sync is throttled.
    ckpt2 = _make_local_checkpoint(local_ckpts, 2)
    assert store.sync(_make_local_checkpoint(local_ckpts, 1), reason="periodic") is True
    assert store.sync(ckpt2, reason="periodic") is False

    # Curriculum and final syncs always bypass periodic throttling.
    assert store.sync(ckpt2, reason="curriculum") is True
    assert store.sync(_make_local_checkpoint(local_ckpts, 3), reason="final") is True

    assert remote_experiment_exists(backend, "R1")
    # Retains only the newest 2 complete rounds (round-2, round-3); round-1 pruned.
    assert ("autospire", f"experiments/R1/checkpoints/round-1/{_MANIFEST}") not in fake.objects
    assert ("autospire", f"experiments/R1/checkpoints/round-2/{_MANIFEST}") in fake.objects
    assert ("autospire", f"experiments/R1/checkpoints/round-3/{_MANIFEST}") in fake.objects
    assert json.loads(fake.objects[("autospire", "experiments/R1/checkpoints/training.json")]) == {"rounds": 100}

    # Verify manifest is uploaded AFTER weights and optimizer for round-1.
    r1_uploads = [k for k in fake.uploads if "round-1/" in k]
    assert r1_uploads[-1] == f"experiments/R1/checkpoints/round-1/{_MANIFEST}"
    assert set(r1_uploads[:-1]) == {
        f"experiments/R1/checkpoints/round-1/{_WEIGHTS}",
        f"experiments/R1/checkpoints/round-1/{_OPTIMIZER}",
    }

    # Create an incomplete round-4 (missing checkpoint.json) and verify restore skips it.
    fake.objects[("autospire", f"experiments/R1/checkpoints/round-4/{_WEIGHTS}")] = b"partial"

    restored_dir = tmp_path / "restored"
    restored = restore_remote_checkpoint(backend, "R1", restored_dir)
    assert restored.metadata.completed_rounds == 3
    assert restored.model_path == restored_dir / "model.json" and restored.model_path.is_file()
    assert restored.training_path == restored_dir / "training.json" and restored.training_path.is_file()
    assert restored.metadata.directory == restored_dir / "checkpoints/round-3"
    assert (restored.metadata.directory / _WEIGHTS).read_bytes() == _WEIGHTS.encode()


@pytest.mark.parametrize("reopen", [False, True])
def test_s3_republishing_a_partial_round_invalidates_the_stale_manifest_before_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reopen: bool,
) -> None:
    fake = FakeS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)
    store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    assert store.sync(_make_local_checkpoint(tmp_path / "local", 1), reason="final")
    assert store.sync(_make_local_checkpoint(tmp_path / "local", 2), reason="final")
    prefix = "experiments/R1/checkpoints/round-2"
    del fake.objects[("bucket", f"{prefix}/{_OPTIMIZER}")]
    fake.objects[("bucket", f"{prefix}/{_WEIGHTS}")] = b"stale"
    fake.objects[("bucket", f"{prefix}/notes.txt")] = b"unrelated"
    restored = restore_remote_checkpoint(backend, "R1", tmp_path / "resume")
    assert restored.metadata.completed_rounds == 1
    if reopen:
        store = S3CheckpointStore(backend, "R1", {"rounds": 10}, restored=restored.metadata)
    retry = _make_local_checkpoint(restored.metadata.directory.parent, 2)
    upload = backend.upload_file

    def interrupt(path: Path, relpath: str) -> None:
        if path.name == _MANIFEST:
            raise StorageError("manifest interrupted")
        assert ("bucket", f"{prefix}/{_MANIFEST}") not in fake.objects
        upload(path, relpath)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "upload_file", interrupt)
        with pytest.raises(StorageError, match="manifest interrupted"):
            store.sync(retry, reason="final")
    fallback = restore_remote_checkpoint(backend, "R1", tmp_path / "fallback")
    assert fallback.metadata.completed_rounds == 1
    assert ("bucket", f"{prefix}/{_MANIFEST}") not in fake.objects
    assert store.sync(retry, reason="interrupt")
    final = restore_remote_checkpoint(backend, "R1", tmp_path / "verified").metadata
    assert final == replace(retry, directory=final.directory)
    for name in (_WEIGHTS, _OPTIMIZER):
        assert (final.directory / name).read_bytes() == (retry.directory / name).read_bytes()
    assert fake.objects[("bucket", f"{prefix}/notes.txt")] == b"unrelated"


@pytest.mark.parametrize("reopen", [False, True])
def test_s3_same_round_only_replaces_manifest_and_rejects_another_policy(
    tmp_path: Path, reopen: bool,
) -> None:
    fake = FakeS3Client()
    location = parse_storage("s3://bucket/sub")
    assert location is not None
    backend = S3Backend(location, client=fake)
    store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    directory = tmp_path / "local"
    initial = _make_local_checkpoint(directory, 5)
    assert store.sync(initial, reason="final")
    if reopen:
        store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    fake.uploads.clear()

    updated = update_checkpoint_progress(
        directory, 5, online_policy_id="sess:5", optimizer_updates=5, curriculum_state={"step": 2}, evaluated_round=5,
    )
    assert store.sync(updated, reason="curriculum")
    assert fake.uploads == [f"sub/experiments/R1/checkpoints/round-5/{_MANIFEST}"]
    persisted = fake.objects.copy()
    for invalid in (replace(updated, online_policy_id="another:5"), replace(updated, optimizer_updates=4), initial):
        with pytest.raises(CheckpointError):
            store.sync(invalid, reason="final")
    assert fake.objects == persisted
    assert len(fake.uploads) == 1


def test_s3_failed_progress_upload_preserves_the_restored_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)
    initial = _make_local_checkpoint(tmp_path / "local", 5)
    assert S3CheckpointStore(backend, "R1", {"rounds": 10}).sync(initial)
    restored = restore_remote_checkpoint(backend, "R1", tmp_path / "resume")
    store = S3CheckpointStore(backend, "R1", {"rounds": 10}, restored=restored.metadata)
    updated = update_checkpoint_progress(
        restored.metadata.directory.parent, 5, online_policy_id="sess:5", optimizer_updates=5,
        curriculum_state={"step": 2}, evaluated_round=5,
    )
    fake.uploads.clear()

    def interrupt(path: Path, relpath: str) -> None:
        assert path.name == _MANIFEST
        raise StorageError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "upload_file", interrupt)
        with pytest.raises(StorageError, match="interrupted"):
            store.sync(updated, reason="curriculum")
    recovered = restore_remote_checkpoint(backend, "R1", tmp_path / "recovered").metadata
    assert recovered == replace(initial, directory=recovered.directory)
    assert store.sync(updated, reason="final")
    assert fake.uploads == [f"experiments/R1/checkpoints/round-5/{_MANIFEST}"]
    final = restore_remote_checkpoint(backend, "R1", tmp_path / "final").metadata
    assert final == replace(updated, directory=final.directory)


def test_dashboard_publisher_and_archive_to_s3(tmp_path: Path) -> None:
    fake = FakeS3Client()
    loc = parse_storage("s3://autospire")
    assert loc is not None
    backend = S3Backend(loc, client=fake)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = [
        {"type": "rloo_started", "rounds": 64, "optimizer": "muon"},
        {
            "type": "rloo_round_committed",
            "round": 1,
            "committed_policy_decisions": 1000,
            "committed_policy_decisions_per_second": 500.0,
            "commit_interval_seconds": 2.0,
            "summary": {"mean_floors_reached": 12.5, "max_floors_reached": 20, "valid_runs": 8, "wins": 0, "act1_boss_wins": 2},
        },
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    (run_dir / "gpu-summary.json").write_text(json.dumps({"utilization_pct": 85.0}), encoding="utf-8")

    pub = DashboardPublisher(backend, "R1", "train-01", run_dir)
    assert pub.min_interval == 120.0
    pub.close()

    key = dashboard_run_key("R1", "train-01")
    meta = json.loads(fake.objects[("autospire", f"dashboard/meta/{key}.json")])
    assert meta["id"] == key and meta["latest_round"] == 1 and meta["experiment"] == "R1"
    series = json.loads(gzip.decompress(fake.objects[("autospire", f"dashboard/runs/{key}.json.gz")]))
    assert series["round_steps"] == [1]
    assert series["round_metrics"]["core/mean_floors"] == [12.5]
    assert series["round_metrics"]["sys/decisions"] == [1000]

    archive_run_to_remote(backend, "R1", "train-01", run_dir)
    archived_gz = fake.objects[("autospire", "experiments/R1/runs/train-01/events.jsonl.gz")]
    assert len(gzip.decompress(archived_gz).decode().splitlines()) == 2

    publish_benchmark_snapshot(backend, "trial-01", run_dir)
    bench_key = dashboard_run_key("bench", "trial-01")
    assert ("autospire", f"dashboard/meta/{bench_key}.json") in fake.objects
    assert ("autospire", f"dashboard/runs/{bench_key}.json.gz") in fake.objects


def test_storage_cli_lists_and_removes_remote_entries(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    fake = FakeS3Client()
    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://autospire")

    for fname in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
        fake.objects[("autospire", f"experiments/R1/checkpoints/round-2/{fname}")] = b"x"
    fake.objects[("autospire", "bench/b1/benchmark.json")] = b"{}"
    for key in ("R1--train-01", "bench--b1", "solo--01"):
        fake.objects[("autospire", f"dashboard/meta/{key}.json")] = b'{"experiment":"R1"}' if key == "R1--train-01" else b"{}"
        fake.objects[("autospire", f"dashboard/runs/{key}.json.gz")] = b"gz"

    assert cli_main(["storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["experiments"] == [{"name": "R1", "latest_round": 2}]
    assert listed["benchmarks"] == ["b1"]
    assert listed["panel"] == ["R1--train-01", "bench--b1", "solo--01"]

    # rm without --yes must fail safely.
    assert cli_main(["storage", "rm", "R1"]) == 1
    assert "without --yes" in capsys.readouterr().err

    assert cli_main(["storage", "rm-panel", "solo--01"]) == 0
    assert ("autospire", "dashboard/meta/solo--01.json") not in fake.objects
    assert ("autospire", "dashboard/runs/solo--01.json.gz") not in fake.objects

    assert cli_main(["storage", "rm-bench", "b1", "--yes"]) == 0
    assert ("autospire", "bench/b1/benchmark.json") not in fake.objects
    assert ("autospire", "dashboard/meta/bench--b1.json") not in fake.objects

    assert cli_main(["storage", "rm", "R1", "--yes"]) == 0
    assert ("autospire", f"experiments/R1/checkpoints/round-2/{_MANIFEST}") not in fake.objects
    assert ("autospire", "dashboard/meta/R1--train-01.json") not in fake.objects
    # remove_panel_entry uses batch delete_objects rather than 3 individual delete_object calls.
    assert any("dashboard/meta/solo--01.json" in batch and len(batch) == 3 for batch in fake.batch_deletes)


def test_storage_rm_only_deletes_panels_with_confirmed_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.cli import main

    fake = FakeS3Client()
    monkeypatch.setattr("autospire.storage._make_s3_client", lambda *, timeout: fake)

    def panel(key: str, meta: bytes) -> None:
        fake.objects[("bucket", f"sub/dashboard/meta/{key}.json")] = meta
        fake.objects[("bucket", f"sub/dashboard/runs/{key}.json.gz")] = b"series"
        fake.objects[("bucket", f"sub/dashboard/runs/{key}.json")] = b"series"

    for experiment in ("R1--test", "R10"):
        fake.objects[("bucket", f"sub/experiments/{experiment}/runs/train/events.jsonl.gz")] = b"events"
        panel(f"{experiment}--train", json.dumps({"experiment": experiment}).encode())
    panel("R1--unknown", b'{"name":"R1/train"}')
    panel("R1--mismatched", b'{"experiment":"R10"}')
    panel("R1--broken", b"{")
    panel("R1--invalid", b"[]")
    keep = fake.objects.copy()
    fake.objects[("bucket", "sub/experiments/R1/runs/train/events.jsonl.gz")] = b"events"
    panel("R1--train", b'{"experiment":"R1"}')
    panel("R1--unknown.json", b'{"experiment":"R1"}')

    assert main(["--storage", "s3://bucket/sub", "storage", "rm", "R1", "--yes"]) == 0
    assert fake.objects == keep


def test_storage_requires_a_target_and_examples_use_s3(capsys: pytest.CaptureFixture[str]) -> None:
    from autospire.cli import main

    assert main(["storage", "ls"]) == 1
    assert "s3://autospire" in capsys.readouterr().err


@pytest.mark.parametrize("selected", ["team/a/", "team /", " /"])
def test_storage_cleanup_is_confined_to_the_explicit_prefix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], selected: str,
) -> None:
    from autospire.cli import main

    fake = FakeS3Client()
    monkeypatch.setattr("autospire.storage._make_s3_client", lambda *, timeout: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://bucket")
    for prefix in ("", "team/", "team/ab/", selected):
        fake.objects[("bucket", f"{prefix}experiments/R1/events.json")] = b"{}"
        fake.objects[("bucket", f"{prefix}bench/trial/benchmark.json")] = b"{}"
        for key in ("bench--trial", "R1--train", "R2--train"):
            fake.objects[("bucket", f"{prefix}dashboard/meta/{key}.json")] = b'{"experiment":"R1"}'
            fake.objects[("bucket", f"{prefix}dashboard/runs/{key}.json.gz")] = b"series"
    expected = {key: value for key, value in fake.objects.items() if not key[1].startswith(selected)}
    assert main(["--storage", f"s3://bucket/{selected}", "storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    for action in (["rm", "R1", "--yes"], ["rm-bench", "trial", "--yes"], ["rm-panel", "R2--train"]):
        assert main(["--storage", listed["storage"], "storage", *action]) == 0
    assert fake.objects == expected
    assert all(key.startswith(selected) for batch in fake.batch_deletes for key in batch)


def test_s3_batch_upload_dir_and_delete_files(tmp_path: Path) -> None:
    fake = FakeS3Client()
    loc = parse_storage("s3://autospire")
    assert loc is not None
    backend = S3Backend(loc, client=fake)

    src_dir = tmp_path / "eval_out"
    (src_dir / "nested").mkdir(parents=True)
    for name in ("a.json", "b.json", "nested/c.json", "nested/d.json"):
        (src_dir / name).write_text(f"payload:{name}", encoding="utf-8")

    backend.upload_dir(src_dir, "experiments/R1/eval/run-1", max_workers=4)
    expected_keys = {
        "experiments/R1/eval/run-1/a.json",
        "experiments/R1/eval/run-1/b.json",
        "experiments/R1/eval/run-1/nested/c.json",
        "experiments/R1/eval/run-1/nested/d.json",
    }
    assert expected_keys.issubset({k for _, k in fake.objects})

    backend.delete_files(["experiments/R1/eval/run-1/a.json", "experiments/R1/eval/run-1/b.json"])
    assert ("autospire", "experiments/R1/eval/run-1/a.json") not in fake.objects
    assert ("autospire", "experiments/R1/eval/run-1/b.json") not in fake.objects
    assert len(fake.batch_deletes) == 1
    assert set(fake.batch_deletes[0]) == {
        "experiments/R1/eval/run-1/a.json",
        "experiments/R1/eval/run-1/b.json",
    }


def test_dashboard_publisher_debounces_burst_force_skips_unchanged_and_throttles(tmp_path: Path) -> None:
    fake = FakeS3Client()
    loc = parse_storage("s3://autospire")
    assert loc is not None
    backend = S3Backend(loc, client=fake)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events_path = run_dir / "events.jsonl"

    def append_event(ev: dict[str, Any]) -> None:
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(ev) + "\n")

    append_event({"type": "rloo_started", "rounds": 64, "optimizer": "muon"})

    pub = DashboardPublisher(backend, "R1", "burst-01", run_dir, min_interval_seconds=0.15, debounce_seconds=0.06)
    pub.start()
    try:
        # Simulate 6 back-to-back per-character evaluation events with force=True.
        for idx, char in enumerate(("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")):
            append_event({
                "type": "rloo_evaluation", "round": 128, "character": char,
                "verified_terminal_runs": 16, "wins": idx, "mean_floors_reached": 20.0 + idx,
            })
            pub.notify(force=True)
            time.sleep(0.005)

        # Wait past debounce window: all 6 events should coalesce into ONE publish (2 PUTs).
        deadline = time.monotonic() + 2.0
        while len(fake.uploads) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.08)
        assert len(fake.uploads) == 2

        # Another force notify with NO new bytes in events.jsonl must skip re-upload.
        pub.notify(force=True)
        time.sleep(0.10)
        assert len(fake.uploads) == 2

        # Normal periodic update should wait only remaining min_interval (~0.15s) and then flush.
        append_event({
            "type": "rloo_round_committed", "round": 129, "committed_policy_decisions": 1000,
            "summary": {"mean_floors_reached": 25.0, "max_floors_reached": 35, "valid_runs": 8, "wins": 1},
        })
        pub.notify(force=False)
        deadline = time.monotonic() + 1.0
        while len(fake.uploads) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(fake.uploads) == 4
    finally:
        pub.close()
    # close() after already up-to-date publish must not re-upload unchanged data.
    assert len(fake.uploads) == 4


def test_resolve_dashboard_storage_decouples_from_checkpoint_storage() -> None:
    local = parse_storage("/tmp/local-runs")
    remote = parse_storage("s3://autospire/team")
    other = parse_storage("s3://panel-bucket/live")
    assert local is not None and remote is not None and other is not None

    assert resolve_dashboard_storage(None, None) is None
    assert resolve_dashboard_storage(None, local) is None
    assert resolve_dashboard_storage(None, remote) == remote
    assert resolve_dashboard_storage("s3://panel-bucket/live", local) == other
    assert resolve_dashboard_storage("s3://panel-bucket/live", None) == other
    assert resolve_dashboard_storage("none", remote) is None
    assert resolve_dashboard_storage("OFF", remote) is None

    for bad in ("", "   ", "/local/dir", "s3://", "s3:///prefix"):
        with pytest.raises(ValueError, match="dashboard-storage|Invalid S3"):
            resolve_dashboard_storage(bad, local)


def test_dashboard_publisher_preserves_custom_display_path(tmp_path: Path) -> None:
    fake = FakeS3Client()
    loc = parse_storage("s3://autospire")
    assert loc is not None
    backend = S3Backend(loc, client=fake)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text(
        json.dumps({"type": "rloo_round_committed", "round": 1, "summary": {"valid_runs": 4}}) + "\n",
        encoding="utf-8",
    )
    pub = DashboardPublisher(backend, "R1", "train-local", run_dir, display_path="/data/AutoSpire/R1")
    pub.close()
    meta = json.loads(fake.objects[("autospire", "dashboard/meta/R1--train-local.json")].decode("utf-8"))
    assert meta["path"] == "/data/AutoSpire/R1"
