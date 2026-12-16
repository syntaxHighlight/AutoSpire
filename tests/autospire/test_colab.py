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
    name, created = mod.acquire_session("L4", session="retry-l4", max_retries=4, retry_wait=10, max_wait=20, start_timeout=60)
    assert (name, created) == ("retry-l4", True)
    assert attempts == 3
    first, second = sleeps
    assert 10 <= first < second <= 20


@pytest.mark.parametrize(("created", "flags", "should_mount", "should_stop"), [
    (True, [], False, True),
    (True, ["--mount-drive", "--keep"], True, False),
    (False, [], False, False),
    (False, ["--mount-drive", "--stop"], True, True),
    (True, ["--no-drive", "--mount-drive"], False, True),
])
def test_main_respects_drive_and_session_options_on_failure(
    monkeypatch: pytest.MonkeyPatch, created: bool, flags: list[str], should_mount: bool, should_stop: bool,
) -> None:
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
    monkeypatch.setattr(mod, "run_colab_exec", lambda session, path, **kwargs: 1)
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: ("test-l4", created))

    with pytest.raises(SystemExit) as error:
        mod.main(["pytest", "-s", "test-l4", *flags])
    assert error.value.code == 1
    assert mounted == (["test-l4"] if should_mount else [])
    assert stopped == (["test-l4"] if should_stop else [])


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


@pytest.mark.parametrize("argv", [
    ["train"], ["train", "--run", "../unsafe"], ["eval", "--run", "test", "--no-drive"],
    ["resume", "--run", "test", "--training", "x"], ["train", "--run", "test", "--rounds", "10"],
    ["eval", "--run", "test", "--count", "0"], ["smoke", "--tag", "../bad"],
])
def test_bad_experiment_options_fail_before_allocation(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab()
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: pytest.fail("unexpected GPU request"))
    with pytest.raises(SystemExit, match="2"):
        mod.main(argv)


@pytest.mark.parametrize("mode", ["train", "resume", "eval"])
def test_drive_experiment_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    import json
    import os
    import shlex
    import subprocess

    mod = _load_colab()
    extra = ["--character", "Regent", "--ascension", "0", "--count", "5"] if mode == "eval" else []
    opts = mod.build_parser().parse_args([mode, "--run", "test", *extra])
    script = mod.build_remote_script(opts, run_id="attempt").replace("/content/", f"{tmp_path}/")
    drive = tmp_path / "drive/MyDrive"
    store = drive / "AutoSpire/test/checkpoints"
    drive.mkdir(parents=True)
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    with pytest.raises(SystemExit, match="mounted Google Drive"):
        exec(script, {})
    monkeypatch.setattr(os.path, "ismount", lambda path: True)
    if mode == "train":
        store.mkdir(parents=True)
        with pytest.raises(SystemExit, match="store exists"):
            exec(script, {})
        store.rmdir()
    else:
        with pytest.raises(SystemExit, match="Missing checkpoint"):
            exec(script, {})
        store.mkdir(parents=True)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "abc123")
    calls = []
    output = tmp_path / "runs/attempt"

    class RemoteShell:
        stdout: tuple[str, ...] = ()

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            shell = cmd[-1]
            if "uv run --no-sync autospire " not in shell:
                return
            args = shlex.split(shell.split("uv run --no-sync autospire ")[1])
            calls.append(args)
            output.mkdir(parents=True, exist_ok=True)
            if args[0] == "train":
                assert "AUTOSPIRE_GPU_TELEMETRY=1" in shell
                assert args[1:4] == [str(output), "--checkpoint-store", str(store)]
                store.mkdir(parents=True, exist_ok=True)
                for name in ("training.json", "model.json"):
                    (store / name).write_text("{}")
            elif args[0] == "eval":
                (output / "summary.json").write_text("{}")
            (output / "events.jsonl").write_text("{}\n")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", RemoteShell)
    exec(script, {})
    archived = store.parent / "runs/attempt"
    assert (archived / "events.jsonl").read_text() == "{}\n"
    assert json.loads((archived / "version.json").read_text())["commit"] == "abc123"
    if mode == "eval":
        assert calls == [["eval", str(store), str(output), "--ascension", "0", "--count", "5", "--character", "Regent"]]
        assert (archived / "summary.json").exists()
    elif mode == "resume":
        assert calls[0] == ["restore-checkpoint", str(store), str(output)]
        assert calls[1][4:] == ["--model", str(output / "model.json"), "--training", str(output / "training.json")]
    else:
        assert len(calls) == 1 and len(calls[0]) == 4


def test_ab_download_preserves_side_and_live_log_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    mod = _load_colab()
    monkeypatch.setattr(mod, "REPO", tmp_path)
    root = tmp_path / ".local/colab/bench/run"
    live = root / "base/events.jsonl"
    live.parent.mkdir(parents=True)
    live.write_text("live")

    def download(cmd: list[str], **kwargs: Any) -> Any:
        remote = cmd[-2]
        Path(cmd[-1]).write_text(remote)
        return subprocess.CompletedProcess(cmd, int(remote.endswith("base/events.jsonl")), "", "")

    monkeypatch.setattr(subprocess, "run", download)
    mod.download_artifacts("session", "run", "ab")
    assert live.read_text() == "live"
    for name in ("cand/events.jsonl", "base/version.json", "cand/gpu-summary.json", "ab-summary.txt"):
        assert (root / name).read_text() == f"/content/runs/run/{name}"


def test_dashboard_routes_only_live_invocations_through_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    monkeypatch.syspath_prepend(str(SCRIPT_PATH.parent))
    mod = _load_colab()
    monitor = mod._monitor_module()
    actions = []
    monkeypatch.setattr(monitor, "dashboard", lambda: actions.append("local"))
    monkeypatch.setattr(mod, "warn_if_local_ahead", lambda _: None)
    monkeypatch.setattr(mod, "acquire_session", lambda *a, **kw: ("session", False))
    monkeypatch.setattr(mod, "download_artifacts", lambda session, run, mode: actions.append(mode))
    monkeypatch.setattr(monitor, "monitor", lambda run, mode: nullcontext(actions.append))

    def execute(session: str, path: Path, *, retries: int, consume: Any) -> int:
        assert session == "session" and retries == 1
        compile(path.read_text(), "<remote>", "exec")
        consume("stream")
        return 0

    monkeypatch.setattr(mod, "run_colab_exec", execute)
    mod.main(["dashboard"])
    mod.main(["resume", "--run", "existing", "--dashboard"])
    assert actions == ["local", "stream", "resume"]
