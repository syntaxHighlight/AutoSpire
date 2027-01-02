"""Unit tests for unified local/S3 storage URI parsing, listing, deletion, and S3 checkpoint sync."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autospire.storage import (
    S3Backend,
    StorageError,
    StorageLocation,
    dashboard_run_key,
    list_storage,
    parse_storage,
    remove_benchmark,
    remove_experiment,
    validate_experiment_name,
)
from autospire.training import checkpoint as checkpoint_mod
from autospire.training.checkpoint import (
    _MANIFEST,
    _OPTIMIZER,
    _WEIGHTS,
    EMA_WEIGHTS_NAME,
    CheckpointError,
    save_checkpoint,
    update_checkpoint_progress,
)
from autospire.training.checkpoint_store import (
    S3CheckpointStore,
    remote_experiment_exists,
    restore_remote_checkpoint,
)
from autospire.training.dashboard_publish import DashboardPublisher, publish_benchmark_snapshot
from tests.autospire._builders import InMemoryS3Client, make_local_checkpoint, make_s3_backend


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


def test_in_memory_s3_client_supports_pagination_and_range_reads() -> None:
    client = InMemoryS3Client(page_size=2)
    backend, _ = make_s3_backend("s3://autospire", client=client)
    for idx in range(5):
        client.objects[("autospire", f"experiments/exp-{idx}/checkpoint.json")] = f"0123456789-{idx}".encode()

    assert backend.list_prefixes("experiments") == ["exp-0", "exp-1", "exp-2", "exp-3", "exp-4"]
    assert len(backend.list_all_keys("experiments")) == 5

    ranged = client.get_object(Bucket="autospire", Key="experiments/exp-0/checkpoint.json", Range="bytes=2-5")
    assert ranged["Body"].read() == b"2345"
    assert ranged["ContentRange"] == "bytes 2-5/12"
    suffix = client.get_object(Bucket="autospire", Key="experiments/exp-0/checkpoint.json", Range="bytes=-3")
    assert suffix["Body"].read() == b"9-0"


def test_s3_checkpoint_sync_skips_initial_throttles_periodic_and_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write_arrays(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint_mod, "_write_arrays", write_arrays)
    backend, fake = make_s3_backend("s3://autospire")
    assert not remote_experiment_exists(backend, "R1")

    store = S3CheckpointStore(backend, "R1", {"rounds": 100})
    local_ckpts = tmp_path / "local_ckpts"

    # An interruption before the first commit must not publish the random initialization.
    initial = make_local_checkpoint(local_ckpts, 0)
    assert store.sync(initial, reason="initial") is False
    assert store.sync(initial, reason="interrupt") is False
    assert not fake.uploads
    assert not remote_experiment_exists(backend, "R1")

    # Every completed periodic checkpoint syncs without wall-clock throttling.
    ckpt2 = make_local_checkpoint(local_ckpts, 2)
    assert store.sync(make_local_checkpoint(local_ckpts, 1), reason="periodic") is True
    assert store.sync(ckpt2, reason="periodic") is True
    assert store.sync(make_local_checkpoint(local_ckpts, 3), reason="final") is True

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
    backend, fake = make_s3_backend("s3://bucket")
    store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    assert store.sync(make_local_checkpoint(tmp_path / "local", 1), reason="final")
    assert store.sync(make_local_checkpoint(tmp_path / "local", 2), reason="final")
    prefix = "experiments/R1/checkpoints/round-2"
    del fake.objects[("bucket", f"{prefix}/{_OPTIMIZER}")]
    fake.objects[("bucket", f"{prefix}/{_WEIGHTS}")] = b"stale"
    fake.objects[("bucket", f"{prefix}/notes.txt")] = b"unrelated"
    restored = restore_remote_checkpoint(backend, "R1", tmp_path / "resume")
    assert restored.metadata.completed_rounds == 1
    if reopen:
        store = S3CheckpointStore(backend, "R1", {"rounds": 10}, restored=restored.metadata)
    retry = make_local_checkpoint(restored.metadata.directory.parent, 2)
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
    backend, fake = make_s3_backend("s3://bucket/sub")
    store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    directory = tmp_path / "local"
    initial = make_local_checkpoint(directory, 5)
    assert store.sync(initial, reason="final")
    if reopen:
        store = S3CheckpointStore(backend, "R1", {"rounds": 10})
    fake.uploads.clear()

    updated = update_checkpoint_progress(
        directory, 5, online_policy_id="sess:5", optimizer_updates=5, evaluated_round=5,
    )
    assert store.sync(updated, reason="evaluation")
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
    backend, fake = make_s3_backend("s3://bucket")
    initial = make_local_checkpoint(tmp_path / "local", 5)
    assert S3CheckpointStore(backend, "R1", {"rounds": 10}).sync(initial)
    restored = restore_remote_checkpoint(backend, "R1", tmp_path / "resume")
    store = S3CheckpointStore(backend, "R1", {"rounds": 10}, restored=restored.metadata)
    updated = update_checkpoint_progress(
        restored.metadata.directory.parent, 5, online_policy_id="sess:5", optimizer_updates=5,
        evaluated_round=5,
    )
    fake.uploads.clear()

    def interrupt(path: Path, relpath: str) -> None:
        assert path.name == _MANIFEST
        raise StorageError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "upload_file", interrupt)
        with pytest.raises(StorageError, match="interrupted"):
            store.sync(updated, reason="evaluation")
    recovered = restore_remote_checkpoint(backend, "R1", tmp_path / "recovered").metadata
    assert recovered == replace(initial, directory=recovered.directory)
    assert store.sync(updated, reason="final")
    assert fake.uploads == [f"experiments/R1/checkpoints/round-5/{_MANIFEST}"]
    final = restore_remote_checkpoint(backend, "R1", tmp_path / "final").metadata
    assert final == replace(updated, directory=final.directory)


def test_storage_cli_lists_and_removes_remote_entries(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    fake = InMemoryS3Client()
    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://autospire")

    for fname in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
        fake.objects[("autospire", f"experiments/R1/checkpoints/round-2/{fname}")] = (
            b"{}" if fname == _MANIFEST else b"x"
        )
    fake.objects[("autospire", "bench/b1/benchmark.json")] = b"{}"
    for key in ("R1", "bench--b1", "solo--01"):
        fake.objects[("autospire", f"dashboard/meta/{key}.json")] = b'{"experiment":"R1"}' if key == "R1" else b"{}"
        fake.objects[("autospire", f"dashboard/runs/{key}.json.gz")] = b"gz"

    assert cli_main(["storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["experiments"] == [{"name": "R1", "latest_round": 2}]
    assert listed["benchmarks"] == ["b1"]
    assert listed["panel"] == ["R1", "bench--b1", "solo--01"]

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
    assert ("autospire", "dashboard/meta/R1.json") not in fake.objects
    assert ("autospire", "dashboard/runs/R1.json.gz") not in fake.objects
    # remove_panel_entry uses batch delete_objects rather than individual delete_object calls.
    assert any("dashboard/meta/solo--01.json" in batch and len(batch) == 3 for batch in fake.batch_deletes)


def test_storage_rm_only_deletes_exact_experiment_panel_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.cli import main

    fake = InMemoryS3Client()
    monkeypatch.setattr("autospire.storage._make_s3_client", lambda *, timeout: fake)

    def panel(key: str, meta: bytes) -> None:
        fake.objects[("bucket", f"sub/dashboard/meta/{key}.json")] = meta
        fake.objects[("bucket", f"sub/dashboard/runs/{key}.json.gz")] = b"series"

    for experiment in ("R1--test", "R10"):
        fake.objects[("bucket", f"sub/experiments/{experiment}/runs/train/events.jsonl.gz")] = b"events"
        panel(experiment, json.dumps({"experiment": experiment}).encode())
    keep = fake.objects.copy()
    fake.objects[("bucket", "sub/experiments/R1/runs/train/events.jsonl.gz")] = b"events"
    panel("R1", b'{"experiment":"R1"}')

    assert main(["storage", "rm", "R1", "--yes", "--storage", "s3://bucket/sub"]) == 0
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

    fake = InMemoryS3Client()
    monkeypatch.setattr("autospire.storage._make_s3_client", lambda *, timeout: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://bucket")
    for prefix in ("", "team/", "team/ab/", selected):
        fake.objects[("bucket", f"{prefix}experiments/R1/events.json")] = b"{}"
        fake.objects[("bucket", f"{prefix}bench/trial/benchmark.json")] = b"{}"
        for key in ("bench--trial", "R1", "R2--train"):
            fake.objects[("bucket", f"{prefix}dashboard/meta/{key}.json")] = b'{"experiment":"R1"}'
            fake.objects[("bucket", f"{prefix}dashboard/runs/{key}.json.gz")] = b"series"
    expected = {key: value for key, value in fake.objects.items() if not key[1].startswith(selected)}
    assert main(["storage", "ls", "--json", "--storage", f"s3://bucket/{selected}"]) == 0
    listed = json.loads(capsys.readouterr().out)
    for action in (["rm", "R1", "--yes"], ["rm-bench", "trial", "--yes"], ["rm-panel", "R2--train"]):
        assert main(["storage", *action, "--storage", listed["storage"]]) == 0
    assert fake.objects == expected
    assert all(key.startswith(selected) for batch in fake.batch_deletes for key in batch)


def test_s3_batch_upload_dir_and_delete_files(tmp_path: Path) -> None:
    backend, fake = make_s3_backend("s3://autospire")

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


def test_remove_experiment_deletes_direct_panel_key_without_scanning() -> None:
    backend, fake = make_s3_backend("s3://bucket")
    fake.objects[("bucket", "experiments/exp1/checkpoints/round-1/checkpoint.json")] = b"{}"
    fake.objects[("bucket", "dashboard/meta/exp1.json")] = b"{}"
    fake.objects[("bucket", "dashboard/runs/exp1.json.gz")] = b"gz"
    fake.objects[("bucket", "dashboard/models/exp1.json")] = b"{}"

    loc = StorageLocation(kind="s3", raw="s3://bucket", bucket="bucket")
    removed = remove_experiment(loc, "exp1", backend=backend)
    assert removed == ["s3://bucket/experiments/exp1", "panel:exp1"]
    assert fake.objects == {}
    assert [
        "dashboard/meta/exp1.json",
        "dashboard/runs/exp1.json.gz",
        "dashboard/models/exp1.json",
    ] in fake.batch_deletes


def test_s3_exists_ignores_sibling_keys_with_shared_prefix() -> None:
    backend, fake = make_s3_backend("s3://bucket")

    fake.objects[("bucket", "bench/b1-a/x")] = b"1"
    assert backend.exists("bench/b1") is False

    fake.objects[("bucket", "bench/b1-b/x")] = b"2"
    fake.objects[("bucket", "bench/b1/y")] = b"3"
    assert backend.exists("bench/b1") is True


def test_validate_experiment_name_rejects_dotdot_and_reserved_names() -> None:
    assert validate_experiment_name("exp-1.0_a") == "exp-1.0_a"
    for bad in ("a..b", "..", "bench", "colab-cache", "dashboard", "a/b"):
        with pytest.raises(ValueError, match="Invalid experiment name"):
            validate_experiment_name(bad)
    loc = StorageLocation(kind="s3", raw="s3://bucket", bucket="bucket")
    with pytest.raises(ValueError, match="Invalid experiment name"):
        remove_experiment(loc, "a..b")
    with pytest.raises(ValueError, match="Invalid benchmark name"):
        remove_benchmark(loc, "a..b")


def test_s3_checkpoint_store_sync_training_reuploads_updated_rounds(tmp_path: Path) -> None:
    backend, fake = make_s3_backend("s3://bucket")

    ckpt1 = make_local_checkpoint(tmp_path / "run1", 64)
    store1 = S3CheckpointStore(backend, "exp1", {"rounds": 4096})
    assert store1.sync(ckpt1) is True
    assert json.loads(fake.objects[("bucket", "experiments/exp1/checkpoints/training.json")])["rounds"] == 4096

    ckpt2 = make_local_checkpoint(tmp_path / "run2", 128)
    store2 = S3CheckpointStore(backend, "exp1", {"rounds": 8192}, restored=ckpt1, sync_training=True)
    assert store2.sync(ckpt2) is True
    assert json.loads(fake.objects[("bucket", "experiments/exp1/checkpoints/training.json")])["rounds"] == 8192


def test_storage_rm_panel_uses_exact_listed_key_when_json_suffix_coexists(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    fake = InMemoryS3Client()
    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://autospire")

    r1_payloads = {
        ("autospire", "dashboard/meta/R1.json"): b'{"id":"R1","bytes":"keep-meta"}',
        ("autospire", "dashboard/runs/R1.json.gz"): b"keep-runs-r1",
        ("autospire", "dashboard/models/R1.json"): b'{"model":"keep-r1"}',
    }
    r1_json_payloads = {
        ("autospire", "dashboard/meta/R1.json.json"): b'{"id":"R1.json","bytes":"drop-meta"}',
        ("autospire", "dashboard/runs/R1.json.json.gz"): b"drop-runs-r1-json",
        ("autospire", "dashboard/models/R1.json.json"): b'{"model":"drop-r1-json"}',
    }
    fake.objects.update(r1_payloads)
    fake.objects.update(r1_json_payloads)

    assert cli_main(["storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["panel"] == ["R1", "R1.json"]

    assert cli_main(["storage", "rm-panel", "R1.json"]) == 0
    for key in r1_json_payloads:
        assert key not in fake.objects
    for key, expected_bytes in r1_payloads.items():
        assert fake.objects[key] == expected_bytes


def test_storage_isolates_training_and_benchmark_panel_namespaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    backend, fake = make_s3_backend("s3://autospire")
    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://autospire")

    bench_key = dashboard_run_key("bench", "trial")
    train_key = dashboard_run_key("bench--trial")
    nested_key = dashboard_run_key("exp--bench--trial")
    assert len({bench_key, train_key, nested_key}) == 3
    assert bench_key == "bench--trial"
    assert dashboard_run_key("R1") == "R1"

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text(
        json.dumps({"type": "rloo_round_committed", "round": 1, "summary": {"valid_runs": 4}}) + "\n",
        encoding="utf-8",
    )

    pub_train = DashboardPublisher(backend, "bench--trial", "run-1", run_dir)
    pub_train.close()
    pub_nested = DashboardPublisher(backend, "exp--bench--trial", "run-2", run_dir)
    pub_nested.close()
    publish_benchmark_snapshot(backend, "trial", run_dir)

    fake.objects[("autospire", "experiments/bench--trial/checkpoints/training.json")] = b'{"rounds":10}'
    fake.objects[("autospire", "experiments/exp--bench--trial/checkpoints/training.json")] = b'{"rounds":20}'
    fake.objects[("autospire", "bench/trial/benchmark.json")] = b'{"bench":true}'

    train_meta_before = fake.objects[("autospire", f"dashboard/meta/{train_key}.json")]
    train_runs_before = fake.objects[("autospire", f"dashboard/runs/{train_key}.json.gz")]
    nested_meta_before = fake.objects[("autospire", f"dashboard/meta/{nested_key}.json")]

    assert cli_main(["storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["panel"] == sorted([bench_key, train_key, nested_key])

    # Removing benchmark 'trial' must not touch training experiment 'bench--trial' or its panel.
    assert cli_main(["storage", "rm-bench", "trial", "--yes"]) == 0
    assert ("autospire", "bench/trial/benchmark.json") not in fake.objects
    assert ("autospire", f"dashboard/meta/{bench_key}.json") not in fake.objects
    assert ("autospire", f"dashboard/runs/{bench_key}.json.gz") not in fake.objects
    assert fake.objects[("autospire", f"dashboard/meta/{train_key}.json")] == train_meta_before
    assert fake.objects[("autospire", f"dashboard/runs/{train_key}.json.gz")] == train_runs_before
    assert fake.objects[("autospire", "experiments/bench--trial/checkpoints/training.json")] == b'{"rounds":10}'
    assert fake.objects[("autospire", f"dashboard/meta/{nested_key}.json")] == nested_meta_before

    # Removing training experiment 'bench--trial' removes its own escaped panel and preserves 'exp--bench--trial'.
    assert cli_main(["storage", "rm", "bench--trial", "--yes"]) == 0
    assert ("autospire", "experiments/bench--trial/checkpoints/training.json") not in fake.objects
    assert ("autospire", f"dashboard/meta/{train_key}.json") not in fake.objects
    assert fake.objects[("autospire", f"dashboard/meta/{nested_key}.json")] == nested_meta_before
    assert fake.objects[("autospire", "experiments/exp--bench--trial/checkpoints/training.json")] == b'{"rounds":20}'


def test_storage_rm_bench_preserves_sibling_when_json_suffix_coexists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    fake = InMemoryS3Client()
    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://autospire")

    keep = {
        ("autospire", "bench/b1/benchmark.json"): b'{"id":"b1"}',
        ("autospire", "dashboard/meta/bench--b1.json"): b'{"id":"bench--b1"}',
        ("autospire", "dashboard/runs/bench--b1.json.gz"): b"keep-b1",
    }
    drop = {
        ("autospire", "bench/b1.json/benchmark.json"): b'{"id":"b1.json"}',
        ("autospire", "dashboard/meta/bench--b1.json.json"): b'{"id":"bench--b1.json"}',
        ("autospire", "dashboard/runs/bench--b1.json.json.gz"): b"drop-b1-json",
    }
    fake.objects.update(keep)
    fake.objects.update(drop)

    assert cli_main(["storage", "rm-bench", "b1.json", "--yes"]) == 0
    for key in drop:
        assert key not in fake.objects
    for key, payload in keep.items():
        assert fake.objects[key] == payload


def test_s3_batch_delete_and_purge_raise_on_partial_errors() -> None:
    backend, fake = make_s3_backend("s3://autospire/sub")

    fake.objects[("autospire", "sub/dashboard/meta/R1.json")] = b"{}"
    fake.objects[("autospire", "sub/dashboard/runs/R1.json.gz")] = b"gz"
    fake.objects[("autospire", "sub/experiments/R1/checkpoints/round-1/model.pt")] = b"m"
    fake.objects[("autospire", "sub/experiments/R1/checkpoints/round-1/checkpoint.json")] = b"{}"

    fake.delete_errors["sub/dashboard/runs/R1.json.gz"] = {
        "Code": "AccessDenied",
        "Message": "Denied by bucket policy",
    }
    with pytest.raises(StorageError, match=r"sub/dashboard/runs/R1\.json\.gz.*AccessDenied"):
        backend.delete_files(["dashboard/meta/R1.json", "dashboard/runs/R1.json.gz"])
    assert ("autospire", "sub/dashboard/meta/R1.json") not in fake.objects
    assert ("autospire", "sub/dashboard/runs/R1.json.gz") in fake.objects

    fake.delete_errors["sub/experiments/R1/checkpoints/round-1/model.pt"] = {
        "Code": "InternalError",
        "Message": "Transient backend fault",
    }
    with pytest.raises(StorageError, match=r"sub/experiments/R1/checkpoints/round-1/model\.pt.*InternalError"):
        backend.purge("experiments/R1")
    assert ("autospire", "sub/experiments/R1/checkpoints/round-1/checkpoint.json") not in fake.objects
    assert ("autospire", "sub/experiments/R1/checkpoints/round-1/model.pt") in fake.objects


def test_list_storage_local_and_s3_agree_on_complete_checkpoint_rounds(tmp_path: Path) -> None:
    layout: dict[str, dict[int, tuple[str, ...]]] = {
        "exp-complete": {
            1: (_MANIFEST, _WEIGHTS, _OPTIMIZER),
            2: (_MANIFEST, _WEIGHTS),  # missing optimizer.pt
            3: (_MANIFEST,),  # manifest only
            4: (_WEIGHTS, _OPTIMIZER),  # missing checkpoint.json
            5: (),  # empty dir
        },
        "exp-empty": {},
        "exp-manifest-only": {
            7: (_MANIFEST,),
        },
        "exp-zero": {
            0: (_MANIFEST, _WEIGHTS, _OPTIMIZER),
        },
    }

    local_root = tmp_path / "local-storage"
    local_root.mkdir()
    backend, fake = make_s3_backend("s3://autospire")
    s3_loc = backend.location

    for exp_name, rounds in layout.items():
        exp_dir = local_root / exp_name
        exp_dir.mkdir()
        fake.objects[("autospire", f"experiments/{exp_name}/checkpoints/training.json")] = b"{}"
        if rounds:
            ckpts_dir = exp_dir / "checkpoints"
            ckpts_dir.mkdir()
            for round_num, files in rounds.items():
                rdir = ckpts_dir / f"round-{round_num}"
                rdir.mkdir()
                for fname in files:
                    payload = b"{}" if fname == _MANIFEST else b"x"
                    (rdir / fname).write_bytes(payload)
                    fake.objects[("autospire", f"experiments/{exp_name}/checkpoints/round-{round_num}/{fname}")] = payload

    local_loc = parse_storage(local_root)
    assert local_loc is not None
    local_listed = list_storage(local_loc)
    s3_listed = list_storage(s3_loc, backend=backend)

    expected = [
        {"name": "exp-complete", "latest_round": 1},
        {"name": "exp-empty", "latest_round": None},
        {"name": "exp-manifest-only", "latest_round": None},
        {"name": "exp-zero", "latest_round": 0},
    ]
    assert local_listed["experiments"] == expected
    assert s3_listed["experiments"] == expected


def test_s3_backend_wraps_boto3_and_s3transfer_errors_as_storage_error(tmp_path: Path) -> None:
    import boto3.exceptions
    import s3transfer.exceptions

    class FailingTransferClient(InMemoryS3Client):
        def upload_file(self, Filename: str, Bucket: str, Key: str, Config: Any = None) -> None:
            del Filename, Bucket, Key, Config
            raise boto3.exceptions.S3UploadFailedError("transfer upload aborted")

        def download_file(self, Bucket: str, Key: str, Filename: str, Config: Any = None) -> None:
            del Bucket, Key, Filename, Config
            raise s3transfer.exceptions.RetriesExceededError(RuntimeError("retries exhausted"))

    loc = parse_storage("s3://bucket")
    assert loc is not None
    backend = S3Backend(loc, client=FailingTransferClient())
    src = tmp_path / "payload.bin"
    src.write_bytes(b"data")

    with pytest.raises(StorageError, match="transfer upload aborted") as up_exc:
        backend.upload_file(src, "k/payload.bin")
    assert isinstance(up_exc.value.__cause__, boto3.exceptions.S3UploadFailedError)

    with pytest.raises(StorageError, match="S3 download failed") as down_exc:
        backend.download_file("k/payload.bin", tmp_path / "out.bin")
    assert isinstance(down_exc.value.__cause__, s3transfer.exceptions.RetriesExceededError)


def test_list_storage_requires_ema_weights_when_manifest_marks_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write_arrays(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint_mod, "_write_arrays", write_arrays)

    local_root = tmp_path / "local-storage"
    backend, fake = make_s3_backend("s3://autospire")
    s3_loc = backend.location

    def _mirror_round(exp_name: str, round_dir: Path, *, drop_ema: bool = False) -> None:
        dst_dir = local_root / exp_name / "checkpoints" / round_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in round_dir.iterdir():
            if drop_ema and src.name == EMA_WEIGHTS_NAME:
                continue
            data = src.read_bytes()
            (dst_dir / src.name).write_bytes(data)
            fake.objects[("autospire", f"experiments/{exp_name}/checkpoints/{round_dir.name}/{src.name}")] = data

    # exp-ema-fallback: round-1 complete (no EMA), round-2 has production EMA manifest but misses ema_model.pt.
    staging = tmp_path / "stage"
    r1 = make_local_checkpoint(staging, 1)
    r2_ema = save_checkpoint(
        staging,
        2,
        model_configuration={"width": 256, "layers": 12},
        vocabulary={"recipeVocabularyID": "vocab-1", "tableSize": 100},
        optimizer_configuration={"learningRate": 0.0003},
        weights={},
        optimizer_state={},
        ema_weights={},
        ema_step=2,
        optimizer_updates=2,
        online_policy_id="sess:2",
    )
    _mirror_round("exp-ema-fallback", r1.directory)
    _mirror_round("exp-ema-fallback", r2_ema.directory, drop_ema=True)

    # exp-ema-complete: round-2 has production EMA manifest AND ema_model.pt.
    _mirror_round("exp-ema-complete", r2_ema.directory, drop_ema=False)

    # exp-has-ema-flag: manifest marks explicit `"has_ema": true` without ema_model.pt -> None.
    flag_dir = local_root / "exp-has-ema-flag" / "checkpoints" / "round-3"
    flag_dir.mkdir(parents=True, exist_ok=True)
    for fname, payload in (
        (_WEIGHTS, b"w"),
        (_OPTIMIZER, b"o"),
        (_MANIFEST, json.dumps({"has_ema": True}).encode("utf-8")),
    ):
        (flag_dir / fname).write_bytes(payload)
        fake.objects[("autospire", f"experiments/exp-has-ema-flag/checkpoints/round-3/{fname}")] = payload

    # exp-corrupt-manifest: unparseable manifest without ema_model.pt -> None.
    corrupt_dir = local_root / "exp-corrupt-manifest" / "checkpoints" / "round-4"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    for fname, payload in ((_WEIGHTS, b"w"), (_OPTIMIZER, b"o"), (_MANIFEST, b"{corrupt")):
        (corrupt_dir / fname).write_bytes(payload)
        fake.objects[("autospire", f"experiments/exp-corrupt-manifest/checkpoints/round-4/{fname}")] = payload

    local_loc = parse_storage(local_root)
    assert local_loc is not None
    expected = [
        {"name": "exp-corrupt-manifest", "latest_round": None},
        {"name": "exp-ema-complete", "latest_round": 2},
        {"name": "exp-ema-fallback", "latest_round": 1},
        {"name": "exp-has-ema-flag", "latest_round": None},
    ]
    assert list_storage(local_loc)["experiments"] == expected
    assert list_storage(s3_loc, backend=backend)["experiments"] == expected

    # Once ema_model.pt arrives for exp-ema-fallback round-2 and exp-has-ema-flag round-3, both become complete.
    (local_root / "exp-ema-fallback/checkpoints/round-2" / EMA_WEIGHTS_NAME).write_bytes(b"ema")
    fake.objects[("autospire", f"experiments/exp-ema-fallback/checkpoints/round-2/{EMA_WEIGHTS_NAME}")] = b"ema"
    (flag_dir / EMA_WEIGHTS_NAME).write_bytes(b"ema")
    fake.objects[("autospire", f"experiments/exp-has-ema-flag/checkpoints/round-3/{EMA_WEIGHTS_NAME}")] = b"ema"

    expected_after = [
        {"name": "exp-corrupt-manifest", "latest_round": None},
        {"name": "exp-ema-complete", "latest_round": 2},
        {"name": "exp-ema-fallback", "latest_round": 2},
        {"name": "exp-has-ema-flag", "latest_round": 3},
    ]
    assert list_storage(local_loc)["experiments"] == expected_after
    assert list_storage(s3_loc, backend=backend)["experiments"] == expected_after


def test_list_storage_includes_bootstrap_namespace_and_list_all_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire.cli import main as cli_main

    # Local storage bootstrap listing
    local_root = tmp_path / "local-store"
    (local_root / "bootstrap" / "ds-alpha").mkdir(parents=True)
    (local_root / "bootstrap" / "ds-beta").mkdir(parents=True)
    (local_root / "bench" / "b1").mkdir(parents=True)
    local_loc = parse_storage(local_root)
    assert local_loc is not None
    local_listed = list_storage(local_loc)
    assert local_listed["bootstrap"] == ["ds-alpha", "ds-beta"]
    assert local_listed["experiments"] == []

    # Remote S3 bootstrap listing + list_all_keys encapsulation
    backend, fake = make_s3_backend("s3://autospire/sub")
    s3_loc = backend.location
    fake.objects[("autospire", "sub/bootstrap/ds-alpha/manifest.json")] = b"{}"
    fake.objects[("autospire", "sub/bootstrap/ds-beta/shard-0000.npz")] = b"npz"
    fake.objects[("autospire", "sub/experiments/R1/checkpoints/round-1/checkpoint.json")] = b"{}"
    fake.objects[("autospire", "sub/experiments/R1/checkpoints/round-1/model.pt")] = b"m"
    fake.objects[("autospire", "sub/experiments/R1/checkpoints/round-1/optimizer.pt")] = b"o"

    assert sorted(backend.list_all_keys("experiments")) == [
        "R1/checkpoints/round-1/checkpoint.json",
        "R1/checkpoints/round-1/model.pt",
        "R1/checkpoints/round-1/optimizer.pt",
    ]
    s3_listed = list_storage(s3_loc, backend=backend)
    assert s3_listed["bootstrap"] == ["ds-alpha", "ds-beta"]
    assert s3_listed["experiments"] == [{"name": "R1", "latest_round": 1}]

    monkeypatch.setattr(storage_mod, "_make_s3_client", lambda *, timeout=600.0: fake)
    assert cli_main(["storage", "ls", "--storage", "s3://autospire/sub"]) == 0
    out = capsys.readouterr().out
    assert "Bootstrap datasets (2):" in out
    assert "ds-alpha" in out and "ds-beta" in out
