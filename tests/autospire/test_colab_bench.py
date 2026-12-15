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
    (tmp_path / "src").mkdir()
    (tmp_path / "vendor" / "spire-sim").mkdir(parents=True)
    (tmp_path / "vendor" / "sts2-cli").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("")
    cmd = mod.build_rsync_command("l4-dev", tmp_path, "/content/autospire")
    assert cmd[0] == "rsync"
    assert "-rlptzR" in cmd
    assert "--delete" in cmd
    excluded = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--exclude"]
    assert "vendor/spire-sim/target/" in excluded
    # Explicit allowlist excludes unrelated large directories like vendor/sts2-cli, .venv, .local, .git.
    assert "src" in cmd and "vendor/spire-sim" in cmd and "pyproject.toml" in cmd
    assert "vendor/sts2-cli" not in cmd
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


def test_parse_active_sessions_handles_bracket_table_and_empty_output() -> None:
    mod = _load_colab_bench()
    assert mod.parse_active_sessions("[colab] No active sessions found on server.\n") == set()
    bracket = (
        "[autospire-l4] gpu-l4-s-ass1a1-242xr7ulx83ua | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        "[?] gpu-t4-s-other | Hardware: T4 | Shape: Standard | Variant: GPU\n"
    )
    assert mod.parse_active_sessions(bracket) == {"autospire-l4"}
    table = (
        "╭──────────────┬─────┬─────────╮\n"
        "│ Name         │ GPU │ Status  │\n"
        "│ autospire-l4 │ L4  │ running │\n"
        "│ bench-a100   │ A100│ running │\n"
        "╰──────────────┴─────┴─────────╯\n"
    )
    assert mod.parse_active_sessions(table) == {"autospire-l4", "bench-a100"}


def test_ensure_drive_mounted_skips_in_non_tty_and_handles_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab_bench()
    calls: list[list[str]] = []

    class _NoMount:
        returncode = 0
        stdout = "NO\n"
        stderr = ""

    monkeypatch.setattr(mod, "ssh_exec", lambda *a, **kw: _NoMount())
    monkeypatch.setattr(mod.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(mod.sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    assert mod.ensure_drive_mounted("autospire-l4") is False
    assert calls == []

    monkeypatch.setattr(mod.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(mod.sys.stdout, "isatty", lambda: True)

    def raise_timeout(cmd: list[str], **kw: Any) -> Any:
        assert "capture_output" not in kw
        raise mod.subprocess.TimeoutExpired(cmd, 300)

    monkeypatch.setattr(mod.subprocess, "run", raise_timeout)
    assert mod.ensure_drive_mounted("autospire-l4") is False


def test_ssh_exec_quotes_bash_command_as_single_remote_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab_bench()
    seen: list[list[str]] = []

    class _Ok:
        returncode = 0
        stdout = "OK\n"
        stderr = ""

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        seen.append(cmd)
        return _Ok()

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    mod.ssh_exec("autospire-l4", "mkdir -p '/content/autospire' && echo 'a b'")
    assert len(seen) == 1
    # OpenSSH concatenates remote argv with spaces, so bash -lc <script> must be one quoted string.
    assert seen[0][-2] == "root@colab-runtime"
    assert seen[0][-1].startswith("bash -lc ")
    assert "'mkdir -p " in seen[0][-1]


def test_ssh_exec_retries_transient_eof_255(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab_bench()
    attempts = 0

    class _Res:
        def __init__(self, rc: int, out: str = "", err: str = "") -> None:
            self.returncode = rc
            self.stdout = out
            self.stderr = err

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _Res(255, "", "SSL: UNEXPECTED_EOF_WHILE_READING")
        return _Res(0, "OK\n", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    res = mod.ssh_exec("autospire-l4", "echo OK")
    assert res.stdout == "OK\n"
    assert attempts == 2


def test_run_detached_remote_uses_close_fds_spawner_and_streams_log(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab_bench()
    commands: list[str] = []

    class _Res:
        def __init__(self, out: str) -> None:
            self.returncode = 0
            self.stdout = out
            self.stderr = ""

    def fake_ssh(session: str, bash_cmd: str, **kw: Any) -> Any:
        commands.append(bash_cmd)
        if len(commands) == 1:
            assert "start_new_session=True, close_fds=True" in bash_cmd
            assert "nohup setsid" not in bash_cmd
            return _Res("4321\n")
        return _Res("__META__ alive=0 rc=0 size=6\nhello\n")

    monkeypatch.setattr(mod, "ssh_exec", fake_ssh)
    rc, log = mod.run_detached_remote("autospire-l4", "job-1", "echo hello", poll_interval=0)
    assert rc == 0
    assert log == "hello\n"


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
    monkeypatch.setattr(mod, "ensure_drive_mounted", lambda *a, **kw: True)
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
