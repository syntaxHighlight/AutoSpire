"""Unit tests for unified local/rclone storage, remote checkpoint sync, and dashboard snapshot publishing."""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from autospire.config import MOONLIGHT_MUON_KIND
from autospire.storage import (
    DashboardPublisher,
    RcloneBackend,
    RcloneCheckpointStore,
    archive_run_to_remote,
    dashboard_run_key,
    parse_storage,
    publish_benchmark_snapshot,
    remote_experiment_exists,
    restore_remote_checkpoint,
)
from autospire.training import checkpoint as checkpoint_mod
from autospire.training.checkpoint import _MANIFEST, _OPTIMIZER, _WEIGHTS, CheckpointMetadata, save_checkpoint


@pytest.fixture
def fake_rclone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Provide a local filesystem-backed `rclone` stand-in executable."""
    root = tmp_path / "r2_root"
    root.mkdir()
    log = tmp_path / "rclone.log"
    exe = tmp_path / "rclone"
    exe.write_text(
        f"#!{sys.executable}\n"
        + r'''
import json, os, shutil, sys
from pathlib import Path

root = Path(os.environ["FAKE_RCLONE_ROOT"])
log = Path(os.environ["FAKE_RCLONE_LOG"])
args = sys.argv[1:]
with log.open("a", encoding="utf-8") as out:
    out.write(json.dumps(args) + "\n")

def resolve_remote(spec: str) -> Path:
    remote, _, rest = spec.partition(":")
    return root / remote / rest.strip("/")

cmd = args[0]
if cmd == "copyto":
    # filter flags
    pos = [a for a in args[1:] if not a.startswith("-")]
    src, dst = pos[0], pos[1]
    src_path = resolve_remote(src) if ":" in src and not Path(src).exists() else Path(src)
    dst_path = resolve_remote(dst) if ":" in dst and not dst.startswith("/") else Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_path, dst_path)
elif cmd == "copy":
    pos = [a for a in args[1:] if not a.startswith("-")]
    src, dst = pos[0], pos[1]
    src_path = resolve_remote(src) if ":" in src and not Path(src).exists() else Path(src)
    dst_path = resolve_remote(dst) if ":" in dst and not dst.startswith("/") else Path(dst)
    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
elif cmd == "lsjson":
    dirs_only = "--dirs-only" in args
    files_only = "--files-only" in args
    spec = args[-1]
    target = resolve_remote(spec)
    if not target.exists():
        print("directory not found", file=sys.stderr)
        sys.exit(3)
    if target.is_file():
        print(json.dumps([{"Name": target.name, "IsDir": False}]))
        sys.exit(0)
    items = []
    for entry in sorted(target.iterdir()):
        if dirs_only and not entry.is_dir():
            continue
        if files_only and not entry.is_file():
            continue
        items.append({"Name": entry.name, "IsDir": entry.is_dir()})
    print(json.dumps(items))
elif cmd == "deletefile":
    target = resolve_remote(args[-1])
    if not target.is_file():
        print("file not found", file=sys.stderr)
        sys.exit(3)
    target.unlink()
elif cmd == "purge":
    target = resolve_remote(args[-1])
    if target.exists():
        shutil.rmtree(target)
else:
    print(f"unsupported command: {cmd}", file=sys.stderr)
    sys.exit(2)
''',
        encoding="utf-8",
    )
    exe.chmod(0o700)
    monkeypatch.setenv("FAKE_RCLONE_ROOT", str(root))
    monkeypatch.setenv("FAKE_RCLONE_LOG", str(log))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    return root, log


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


def test_parse_storage_distinguishes_local_and_rclone() -> None:
    assert parse_storage(None) is None
    assert parse_storage("  ") is None
    local = parse_storage("/root/autodl-tmp/AutoSpire")
    assert local is not None and not local.is_remote and local.path == Path("/root/autodl-tmp/AutoSpire")

    bare = parse_storage("r2:autospire/sub/")
    assert bare is not None and bare.is_remote and bare.remote == "r2" and bare.prefix == "autospire/sub"

    explicit = parse_storage("rclone:r2:autospire")
    assert explicit is not None and explicit.is_remote and explicit.remote == "r2" and explicit.prefix == "autospire"

    with pytest.raises(ValueError, match="Invalid rclone"):
        parse_storage("rclone:invalid")


def test_rclone_checkpoint_sync_order_pruning_and_restore(
    tmp_path: Path, fake_rclone: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write_arrays(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint_mod, "_write_arrays", write_arrays)
    r2_root, log_file = fake_rclone
    loc = parse_storage("r2:autospire")
    assert loc is not None
    backend = RcloneBackend(loc)
    assert not remote_experiment_exists(backend, "R1")

    store = RcloneCheckpointStore(backend, "R1", {"rounds": 100})
    local_ckpts = tmp_path / "local_ckpts"
    for r in (1, 2, 3):
        store.sync(_make_local_checkpoint(local_ckpts, r))

    assert remote_experiment_exists(backend, "R1")
    remote_ckpts = r2_root / "r2/autospire/experiments/R1/checkpoints"
    # Retains only the newest 2 complete rounds (round-2, round-3); round-1 pruned.
    assert not (remote_ckpts / "round-1").exists()
    assert (remote_ckpts / "round-2" / _MANIFEST).is_file()
    assert (remote_ckpts / "round-3" / _MANIFEST).is_file()
    assert json.loads((remote_ckpts / "training.json").read_text()) == {"rounds": 100}

    # Verify manifest is uploaded AFTER weights and optimizer for round-1.
    calls = [json.loads(line) for line in log_file.read_text().splitlines()]
    r1_uploads = [c[-1] for c in calls if c[0] == "copyto" and "round-1/" in c[-1]]
    assert r1_uploads == [
        f"r2:autospire/experiments/R1/checkpoints/round-1/{_WEIGHTS}",
        f"r2:autospire/experiments/R1/checkpoints/round-1/{_OPTIMIZER}",
        f"r2:autospire/experiments/R1/checkpoints/round-1/{_MANIFEST}",
    ]

    # Create an incomplete round-4 (missing checkpoint.json) and verify restore skips it.
    incomplete = remote_ckpts / "round-4"
    incomplete.mkdir()
    (incomplete / _WEIGHTS).write_bytes(b"partial")

    restored_dir = tmp_path / "restored"
    restored = restore_remote_checkpoint(backend, "R1", restored_dir)
    assert restored.completed_rounds == 3
    assert (restored_dir / "model.json").is_file()
    assert (restored_dir / "training.json").is_file()
    assert (restored_dir / "checkpoints/round-3" / _WEIGHTS).read_bytes() == _WEIGHTS.encode()


def test_dashboard_publisher_and_archive_to_r2(tmp_path: Path, fake_rclone: tuple[Path, Path]) -> None:
    r2_root, _ = fake_rclone
    loc = parse_storage("r2:autospire")
    assert loc is not None
    backend = RcloneBackend(loc)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = [
        {"type": "rloo_started", "rounds": 64, "optimizer": "muon"},
        {
            "type": "rloo_round_committed",
            "round": 1,
            "credit_mode": "rloo",
            "committed_policy_decisions": 1000,
            "committed_policy_decisions_per_second": 500.0,
            "commit_interval_seconds": 2.0,
            "summary": {"mean_floors_reached": 12.5, "max_floors_reached": 20, "valid_runs": 8, "wins": 0, "act1_boss_wins": 2},
        },
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    (run_dir / "gpu-summary.json").write_text(json.dumps({"utilization_pct": 85.0}), encoding="utf-8")

    pub = DashboardPublisher(backend, "R1", "train-01", run_dir, min_interval_seconds=1.0)
    pub.close()

    key = dashboard_run_key("R1", "train-01")
    meta_file = r2_root / f"r2/autospire/dashboard/meta/{key}.json"
    runs_file = r2_root / f"r2/autospire/dashboard/runs/{key}.json.gz"
    assert meta_file.is_file() and runs_file.is_file()
    meta = json.loads(meta_file.read_text())
    assert meta["id"] == key and meta["latest_round"] == 1
    series = json.loads(gzip.decompress(runs_file.read_bytes()))
    assert series["round_steps"] == [1]
    assert series["round_metrics"]["core/mean_floors"] == [12.5]

    archive_run_to_remote(backend, "R1", "train-01", run_dir)
    archived_gz = r2_root / "r2/autospire/experiments/R1/runs/train-01/events.jsonl.gz"
    assert archived_gz.is_file()
    assert len(gzip.decompress(archived_gz.read_bytes()).decode().splitlines()) == 2

    publish_benchmark_snapshot(backend, "trial-01", run_dir)
    bench_key = dashboard_run_key("bench", "trial-01")
    assert (r2_root / f"r2/autospire/dashboard/meta/{bench_key}.json").is_file()
    assert (r2_root / f"r2/autospire/dashboard/runs/{bench_key}.json.gz").is_file()


def test_storage_cli_lists_and_removes_remote_entries(
    tmp_path: Path, fake_rclone: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire.cli import main as cli_main

    r2_root, _ = fake_rclone
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "r2:autospire")
    # Seed one experiment checkpoint, one benchmark, and panel entries.
    (r2_root / "r2/autospire/experiments/R1/checkpoints/round-2").mkdir(parents=True)
    for fname in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
        (r2_root / f"r2/autospire/experiments/R1/checkpoints/round-2/{fname}").write_bytes(b"x")
    (r2_root / "r2/autospire/bench/b1").mkdir(parents=True)
    (r2_root / "r2/autospire/dashboard/meta").mkdir(parents=True)
    (r2_root / "r2/autospire/dashboard/runs").mkdir(parents=True)
    for key in ("R1--train-01", "bench--b1", "solo--01"):
        (r2_root / f"r2/autospire/dashboard/meta/{key}.json").write_text("{}")
        (r2_root / f"r2/autospire/dashboard/runs/{key}.json.gz").write_bytes(b"gz")

    assert cli_main(["storage", "ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["experiments"] == [{"name": "R1", "latest_round": 2}]
    assert listed["benchmarks"] == ["b1"]
    assert listed["panel"] == ["R1--train-01", "bench--b1", "solo--01"]

    # rm without --yes must fail safely.
    assert cli_main(["storage", "rm", "R1"]) == 1
    assert "without --yes" in capsys.readouterr().err

    assert cli_main(["storage", "rm-panel", "solo--01"]) == 0
    assert not (r2_root / "r2/autospire/dashboard/meta/solo--01.json").exists()
    assert not (r2_root / "r2/autospire/dashboard/runs/solo--01.json.gz").exists()

    assert cli_main(["storage", "rm-bench", "b1", "--yes"]) == 0
    assert not (r2_root / "r2/autospire/bench/b1").exists()
    assert not (r2_root / "r2/autospire/dashboard/meta/bench--b1.json").exists()

    assert cli_main(["storage", "rm", "R1", "--yes"]) == 0
    assert not (r2_root / "r2/autospire/experiments/R1").exists()
    assert not (r2_root / "r2/autospire/dashboard/meta/R1--train-01.json").exists()
