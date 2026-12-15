"""Unit tests for the minimal local Colab CLI runner without allocating any VM."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "colab.py"


def _load_colab() -> Any:
    spec = importlib.util.spec_from_file_location("colab_runner_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_active_sessions_handles_ansi_and_bracket_format() -> None:
    mod = _load_colab()
    assert mod.parse_active_sessions("[colab] No active sessions found on server.\n") == set()
    raw = (
        "\x1b[1m[autospire-l4]\x1b[0m gpu-l4-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        "[?] gpu-t4-s-other | Hardware: T4\n"
    )
    assert mod.parse_active_sessions(raw) == {"autospire-l4"}


@pytest.mark.parametrize("argv", [
    ["smoke"],
    ["medium", "--rounds", "50"],
    ["pytest", "--pytest-args", "-k rloo"],
    ["ab", "--base", "88717486", "--ref", "main", "--diagnostics"],
    ["exec", "--cmd", "uv run --no-sync autospire model-info"],
])
def test_remote_script_compiles_cleanly_for_every_mode(argv: list[str]) -> None:
    mod = _load_colab()
    args = mod.build_parser().parse_args(argv)
    script = mod.build_remote_script(args)
    compile(script, f"colab-remote-{args.mode}.py", "exec")
    assert "autospire bench" in script
    assert "scripts/prepare_colab.sh" in script


def test_acquire_session_retries_on_oversubscription_and_reuses_active(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab()
    monkeypatch.setattr(mod, "list_active_sessions", lambda: {"warm-l4"})
    assert mod.acquire_session("L4", session="warm-l4", max_retries=3, retry_wait=1, max_wait=5, start_timeout=10) == (
        "warm-l4", False,
    )

    monkeypatch.setattr(mod, "list_active_sessions", lambda: set())
    attempts = 0
    sleeps: list[int] = []

    class _Res:
        def __init__(self, rc: int, out: str = "", err: str = "") -> None:
            self.returncode = rc
            self.stdout = out
            self.stderr = err

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        nonlocal attempts
        assert cmd[:2] == ["colab", "new"]
        attempts += 1
        if attempts < 3:
            return _Res(1, "", "No GPU available")
        return _Res(0, "Created session", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)
    name, created = mod.acquire_session("L4", session="retry-l4", max_retries=4, retry_wait=10, max_wait=30, start_timeout=60)
    assert (name, created) == ("retry-l4", True)
    assert attempts == 3
    assert sleeps == [10, 15]


def test_main_lifecycle_mounts_on_new_and_stops_unless_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab()
    mounted: list[str] = []
    stopped: list[str] = []

    monkeypatch.setattr(mod, "warn_if_local_ahead", lambda _: None)
    monkeypatch.setattr(mod, "mount_drive", mounted.append)

    class _Res:
        def __init__(self, rc: int) -> None:
            self.returncode = rc

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        if cmd[:2] == ["colab", "stop"]:
            stopped.append(cmd[3])
        return _Res(0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod, "run_colab_exec", lambda session, path: 1)
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: ("new-l4", True))

    with pytest.raises(SystemExit):
        mod.main(["pytest"])
    assert mounted == ["new-l4"]
    assert stopped == ["new-l4"]

    mounted.clear()
    stopped.clear()
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: ("warm-l4", False))
    with pytest.raises(SystemExit):
        mod.main(["pytest", "-s", "warm-l4"])
    assert mounted == []
    assert stopped == []


def test_run_colab_exec_retries_transient_ssl_eof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab()
    script = tmp_path / "run.py"
    script.write_text("print('ok')\n")
    attempts = 0

    class _FakeProc:
        def __init__(self, lines: list[str], rc: int) -> None:
            self.stdout = iter(lines)
            self._rc = rc

        def wait(self) -> int:
            return self._rc

    def fake_popen(cmd: list[str], **kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeProc(["SSLEOFError: [SSL: UNEXPECTED_EOF_WHILE_READING]\n"], 1)
        return _FakeProc(["done\n"], 0)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    assert mod.run_colab_exec("sess", script) == 0
    assert attempts == 2
