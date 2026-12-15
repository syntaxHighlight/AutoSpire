"""Unit tests for the modern Colab GPU benchmark runner without allocating any VM."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "colab_bench.py"


def _load_colab_bench() -> Any:
    spec = importlib.util.spec_from_file_location("colab_bench_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_build_rsync_preserves_remote_venv_and_native_target(tmp_path: Path) -> None:
    mod = _load_colab_bench()
    cmd = mod.build_rsync_command("l4-dev", tmp_path, "/content/autospire")
    assert cmd[0] == "rsync"
    assert "--delete" in cmd
    assert "--exclude" in cmd
    excluded = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--exclude"]
    for preserved in (".venv/", ".local/", "vendor/spire-sim/target/", ".git/", ".agents/"):
        assert preserved in excluded
    ssh_idx = cmd.index("-e") + 1
    assert "ProxyCommand=" in cmd[ssh_idx]
    assert "ssh --proxy-mode -s l4-dev" in cmd[ssh_idx]
    assert cmd[-1] == "root@colab-runtime:/content/autospire/"


def test_build_bench_command_streaming_and_round() -> None:
    mod = _load_colab_bench()
    streaming = mod.build_bench_command("/content/runs/smoke", mod.BenchSpec(rounds=10, diagnostics=True))
    assert streaming[:6] == ["uv", "run", "--no-sync", "python", "scripts/bench_gpu.py", "online"]
    assert "--schedule" in streaming and streaming[streaming.index("--schedule") + 1] == "streaming"
    assert "--lag" in streaming and streaming[streaming.index("--lag") + 1] == "4"
    assert "--microbatch" in streaming and streaming[streaming.index("--microbatch") + 1] == "4"
    assert "--objective" in streaming and streaming[streaming.index("--objective") + 1] == "cispo"
    assert "--diagnostics" in streaming

    round_cmd = mod.build_bench_command(
        "/content/runs/round0",
        mod.BenchSpec(schedule="round", lag=0, microbatch=None, diagnostics=False),
    )
    assert "--microbatch" not in round_cmd
    assert "--diagnostics" not in round_cmd


def test_parse_active_sessions_handles_table_and_empty_output() -> None:
    mod = _load_colab_bench()
    assert mod.parse_active_sessions("[colab] No active sessions found on server.\n") == set()
    table = (
        "╭──────────────┬─────┬─────────╮\n"
        "│ Name         │ GPU │ Status  │\n"
        "│ autospire-l4 │ L4  │ running │\n"
        "│ bench-a100   │ A100│ running │\n"
        "╰──────────────┴─────┴─────────╯\n"
    )
    assert mod.parse_active_sessions(table) == {"autospire-l4", "bench-a100"}


def test_format_ab_summary_computes_deltas_and_rejects_mismatched_openings() -> None:
    mod = _load_colab_bench()
    base = {
        "opening_sha256": "abcdef0123456789",
        "committed_policy_decisions_per_second": 400.0,
        "update_decisions_per_second": 800.0,
        "capture_decisions_per_second": 500.0,
        "commit_interval_seconds": 100.0,
        "update_seconds": 50.0,
        "capture_seconds": 80.0,
        "capture_update_overlap_seconds": 30.0,
    }
    cand = {
        **base,
        "committed_policy_decisions_per_second": 440.0,
        "update_decisions_per_second": 920.0,
        "commit_interval_seconds": 90.0,
        "update_seconds": 43.5,
    }
    text = mod.format_ab_summary(
        "base", base, "cand", cand,
        base_gpu={"window": {"utilization.gpu": 60.0}},
        cand_gpu={"window": {"utilization.gpu": 69.0}},
    )
    assert "+10.0%" in text
    assert "+15.0%" in text
    assert "gpu_util % (window)" in text

    with pytest.raises(ValueError, match="opening mismatch"):
        mod.format_ab_summary("base", base, "cand", {**cand, "opening_sha256": "different"})


def test_main_stops_new_session_on_failure_and_keeps_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_colab_bench()
    stopped: list[str] = []

    monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: ("sess-1", True))
    monkeypatch.setattr(mod, "ensure_drive_mounted", lambda s: True)
    monkeypatch.setattr(mod, "sync_source", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "prepare_remote", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "run_remote_pytest", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:2] == ["colab", "stop"]:
            stopped.append(cmd[3])

        class _R:
            returncode = 0
            stdout = ""
            stderr = ""

        return _R()

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="boom"):
        mod.main(["L4", "--suite", "pytest"])
    assert stopped == ["sess-1"]

    stopped.clear()
    with pytest.raises(RuntimeError, match="boom"):
        mod.main(["L4", "--suite", "pytest", "--keep"])
    assert stopped == []
