"""Unit tests for unified local/S3 storage, remote checkpoint sync, and dashboard snapshot publishing."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autospire.config import MOONLIGHT_MUON_KIND
from autospire.storage import (
    DashboardPublisher,
    S3Backend,
    S3CheckpointStore,
    archive_run_to_remote,
    dashboard_run_key,
    parse_storage,
    publish_benchmark_snapshot,
    remote_experiment_exists,
    restore_remote_checkpoint,
)
from autospire.training import checkpoint as checkpoint_mod
from autospire.training.checkpoint import _MANIFEST, _OPTIMIZER, _WEIGHTS, CheckpointMetadata, save_checkpoint


class FakeS3Client:
    """In-memory S3 client stand-in supporting the boto3 calls used by S3Backend."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[str] = []

    def get_paginator(self, operation: str) -> _FakePaginator:
        assert operation == "list_objects_v2"
        return _FakePaginator(self)

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str = "", Delimiter: str = "", MaxKeys: int = 1000,
    ) -> dict[str, Any]:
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
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.uploads.append(Key)

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> None:
        del ContentType
        self.objects[(Bucket, Key)] = bytes(Body)
        self.uploads.append(Key)

    def download_file(self, Bucket: str, Key: str, Filename: str, Config: Any = None) -> None:
        del Config
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> None:
        for obj in Delete.get("Objects", ()):
            self.objects.pop((Bucket, obj["Key"]), None)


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

    # Initial round-0 startup burst must be skipped remotely.
    assert store.sync(_make_local_checkpoint(local_ckpts, 0), reason="initial") is False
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
    assert r1_uploads == [
        f"experiments/R1/checkpoints/round-1/{_WEIGHTS}",
        f"experiments/R1/checkpoints/round-1/{_OPTIMIZER}",
        f"experiments/R1/checkpoints/round-1/{_MANIFEST}",
    ]

    # Create an incomplete round-4 (missing checkpoint.json) and verify restore skips it.
    fake.objects[("autospire", f"experiments/R1/checkpoints/round-4/{_WEIGHTS}")] = b"partial"

    restored_dir = tmp_path / "restored"
    restored = restore_remote_checkpoint(backend, "R1", restored_dir)
    assert restored.completed_rounds == 3
    assert (restored_dir / "model.json").is_file()
    assert (restored_dir / "training.json").is_file()
    assert (restored_dir / "checkpoints/round-3" / _WEIGHTS).read_bytes() == _WEIGHTS.encode()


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
    assert meta["id"] == key and meta["latest_round"] == 1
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
        fake.objects[("autospire", f"dashboard/meta/{key}.json")] = b"{}"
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
