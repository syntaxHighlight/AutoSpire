"""Run the launcher against a local Colab CLI stand-in; never provision a real VM."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from autospire.training.dashboard import RunStore

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(Path(__file__).resolve().parents[2])
    import launch
    from scripts.colab_vm import run_vm


@pytest.fixture
def controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "sleep", lambda _: None)
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "8")
    executable = tmp_path / "colab"
    executable.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
from pathlib import Path
log = Path(__file__).with_name("commands")
cmd = sys.argv[1:]
with log.open("a") as out:
    print(json.dumps(cmd), file=out)
if cmd[0] == "new":
    assert os.environ["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert float(os.environ["COLAB_CLI_REQUEST_TIMEOUT"]) == float(os.getenv("EXPECTED_TIMEOUT", "8"))
    if os.getenv("TIMEOUT") and len(log.read_text().splitlines()) == 1:
        print(os.getenv("FAILURE", "Allocation timed out."), file=sys.stderr)
        sys.exit(1)
    if len(log.read_text().splitlines()) < int(os.getenv("GRANT", "1")):
        sys.exit(1)
if cmd[0] == "sessions":
    name = json.loads(log.read_text().splitlines()[0])[2]
    if os.getenv("TIMEOUT") == "empty":
        print("[colab] No active sessions found on server.")
    else:
        print(f"[{os.getenv('SESSION', name)}] test-endpoint | Hardware: G4 | Shape: STANDARD | Variant: GPU")
if cmd[0] == "exec" and not os.getenv("NO_EVENTS"):
    print("Setup done")
    print('{"type":"rloo_round_committed","round":1,"summary":{}}')
if cmd[0] == os.getenv("FAIL"):
    sys.exit(4)
''')
    executable.chmod(0o700)
    return tmp_path


def commands(root: Path) -> list[list[str]]:
    return [json.loads(line) for line in (root / "commands").read_text().splitlines()]


def test_gpu_cycle_forwards_argv_once_and_releases(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRANT", "5")
    monkeypatch.setenv("EXPECTED_TIMEOUT", "7.5")
    cmd = ["--config", "space file.yaml", "eval", "R1", "--character", "Fool", "--character", "Silent", "--greedy"]
    assert launch.main(["--gpu", "L4,A100:high-mem,A100", "--request-timeout", "7.5", "--ref", "x", "--", *cmd]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new"] * 5 + ["drivemount", "exec", "stop"]
    assert [c[3:] for c in calls[:5]] == [
        ["--gpu", "L4"], ["--gpu", "A100", "--high-mem"], ["--gpu", "A100"],
        ["--gpu", "L4"], ["--gpu", "A100", "--high-mem"],
    ]
    assert all(c[2] == calls[4][2] for c in calls[5:])
    execute = calls[6]
    assert execute[3:6] == ["--timeout", "0", "--env"]
    assert json.loads(execute[6].removeprefix("AUTOSPIRE_JOB=")) == ["x", cmd]
    journal, = (controller / ".local/runs/train").glob("*/events.jsonl")
    assert json.loads(journal.read_text())["round"] == 1
    row, = RunStore(journal.parent.parent).list_runs()
    assert row["latest_round"] == 1
    assert not (controller / ".venv").exists()


@pytest.mark.parametrize("action", ["drivemount", "exec"])
def test_failure_after_allocation_never_replays_the_command(
    controller: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    monkeypatch.setenv("FAIL", action)
    if action == "exec":
        assert launch.main(["--gpu", "L4,A100", "--", "resume", "R1"]) == 4
    else:
        with pytest.raises(subprocess.CalledProcessError):
            launch.main(["--gpu", "L4,A100", "--", "resume", "R1"])
    steps = [c[0] for c in commands(controller)]
    assert steps == ["new", "drivemount"] + (["exec"] if action == "exec" else []) + ["stop"]


def test_borrowed_session_is_never_stopped(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_EVENTS", "1")
    assert launch.main(["-s", "mine", "--", "model-info"]) == 0
    command, = commands(controller)
    assert command[:3] == ["exec", "-s", "mine"]
    assert not (controller / ".local/runs/train").exists()


@pytest.mark.parametrize("fail_exec", [False, True])
def test_keep_session_skips_release_after_mount(
    controller: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail_exec: bool,
) -> None:
    if fail_exec:
        monkeypatch.setenv("FAIL", "exec")
    code = launch.main(["--gpu", "G4", "--keep-session", "--", "bench", "online", "trial-01", "--rounds", "10"])
    assert code == (4 if fail_exec else 0)
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "drivemount", "exec"]
    session = calls[0][2]
    stderr = capsys.readouterr().err
    assert f"--session {session}" in stderr
    assert f"colab stop -s {session}" in stderr


def test_keep_session_still_releases_if_drivemount_fails(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAIL", "drivemount")
    with pytest.raises(subprocess.CalledProcessError):
        launch.main(["--gpu", "G4", "--keep-session", "--", "bench", "online", "trial-01"])
    assert [c[0] for c in commands(controller)] == ["new", "drivemount", "stop"]


def test_remote_storage_skips_drivemount_and_forwards_rclone_env(
    controller: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RCLONE_CONFIG_R2_TYPE", "s3")
    monkeypatch.setenv("RCLONE_CONFIG_R2_PROVIDER", "Cloudflare")
    assert launch.main(["--gpu", "L4", "--storage", "r2:autospire", "--", "resume", "R1"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "exec", "stop"]
    exec_call = calls[1]
    assert "AUTOSPIRE_STORAGE=r2:autospire" in exec_call
    assert "RCLONE_CONFIG_R2_TYPE=s3" in exec_call
    assert "RCLONE_CONFIG_R2_PROVIDER=Cloudflare" in exec_call


def test_dotenv_loaded_without_overriding_existing_env(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (controller / ".env").write_text(
        '# comment\nAUTOSPIRE_STORAGE=r2:autospire\nexport RCLONE_CONFIG_R2_TYPE="s3"\nRCLONE_CONFIG_R2_ACL=private\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("RCLONE_CONFIG_R2_TYPE", raising=False)
    monkeypatch.setenv("RCLONE_CONFIG_R2_ACL", "custom")
    try:
        assert launch.main(["--gpu", "L4", "--", "resume", "R1"]) == 0
        calls = commands(controller)
        assert [c[0] for c in calls] == ["new", "exec", "stop"]
        assert "AUTOSPIRE_STORAGE=r2:autospire" in calls[1]
        assert "RCLONE_CONFIG_R2_TYPE=s3" in calls[1]
        assert "RCLONE_CONFIG_R2_ACL=custom" in calls[1]
    finally:
        os.environ.pop("AUTOSPIRE_STORAGE", None)
        os.environ.pop("RCLONE_CONFIG_R2_TYPE", None)


def test_timeout_checks_only_the_requested_session(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIMEOUT", "yes")
    assert launch.main(["--gpu", "G4,L4", "--", "train", "R"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "sessions", "drivemount", "exec", "stop"]
    assert {c[2] for c in calls[2:]} == {calls[0][2]}


@pytest.mark.parametrize("failure", ["Allocation timed out.", "Backend returned HTTP 503 while allocating G4."])
def test_unnamed_assignment_never_starts_another_job(controller: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    monkeypatch.setenv("TIMEOUT", "yes")
    monkeypatch.setenv("FAILURE", failure)
    monkeypatch.setenv("SESSION", "?")
    with pytest.raises(SystemExit, match="Cannot confirm"):
        launch.main(["--gpu", "G4,L4", "--", "train", "R"])
    assert [c[0] for c in commands(controller)] == ["new", "sessions"]


@pytest.mark.parametrize("status", ["empty", "other"])
def test_timeout_without_our_session_rotates_safely(controller: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    monkeypatch.setenv("TIMEOUT", status)
    monkeypatch.setenv("SESSION", "someone-else")
    assert launch.main(["--gpu", "G4,L4", "--", "train", "R"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "sessions", "new", "drivemount", "exec", "stop"]
    assert [calls[0][-1], calls[2][-1]] == ["G4", "L4"]
    assert all(c[2] == calls[2][2] != "someone-else" for c in calls[3:])


def test_process_deadline_is_per_request_and_failed_lookup_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "colab")
    run = Mock(side_effect=[subprocess.TimeoutExpired("new", 27), subprocess.CompletedProcess([], 1, "", "unreachable")])
    monkeypatch.setattr(launch.subprocess, "run", run)
    with pytest.raises(SystemExit, match="Cannot confirm"):
        launch.main(["--gpu", "A100", "--request-timeout", "12", "--", "train", "demo"])
    assert run.call_count == 2 and run.call_args_list[0].kwargs["timeout"] == 27


def test_retry_delay_waits_only_between_full_rounds(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(launch, "sleep", sleeps.append)
    monkeypatch.setenv("GRANT", "5")
    assert launch.main(["--gpu", "G4,A100,L4", "--retry-delay", "2.5", "--", "train", "R"]) == 0
    assert sleeps == [2.5]

    sleeps.clear()
    (controller / "commands").unlink()
    assert launch.main(["--gpu", "G4,A100,L4", "--retry-delay", "0", "--", "train", "R"]) == 0
    assert sleeps == []


def test_timeout_skips_round_end_retry_delay(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(launch, "sleep", sleeps.append)
    monkeypatch.setenv("TIMEOUT", "empty")
    monkeypatch.setenv("GRANT", "2")
    assert launch.main(["--gpu", "G4", "--retry-delay", "5", "--", "train", "R"]) == 0
    assert sleeps == []


def test_exhausted_gpu_requests_exit_without_starting_locally(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRANT", "10")
    local = Mock(return_value=0)
    monkeypatch.setattr(launch, "local", local)
    with pytest.raises(SystemExit, match="3 requests"):
        launch.main(["--gpu", "A100,L4", "--max-retries", "3", "--", "train", "R"])
    local.assert_not_called()
    assert [c[-1] for c in commands(controller)] == ["A100", "L4", "A100"]


@pytest.mark.parametrize("args", [
    ["--gpu", "L4,local"], ["--gpu", "local,L4"], ["--gpu", "A100, LOCAL ,L4"],
    ["--gpu", "T4"], ["--gpu", "L4,L4"], ["--gpu", "local:high-mem"],
    ["--gpu", "A100:bad"], ["--gpu", "L4:high-mem"], ["--session", "s", "--gpu", "L4"], ["--session", ""],
    ["--session", "s", "--keep-session"], ["--gpu", "local", "--keep-session"],
    ["--request-timeout", "nan"], ["--max-retries", "0"], ["--retry-delay", "-1"], ["--retry-delay", "nan"],
])
def test_invalid_allocations_never_touch_colab(controller: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit):
        launch.main([*args, "--", "train", "R"])
    assert not (controller / "commands").exists()


def test_missing_colab_exits_without_starting_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    local = Mock(return_value=0)
    monkeypatch.setattr(launch, "local", local)
    with pytest.raises(SystemExit, match="uv tool install"):
        launch.main(["--", "train", "R"])
    local.assert_not_called()


def test_local_cli_takes_over_after_one_setup(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(controller)
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "unused")
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    run = Mock()
    execute = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(launch.subprocess, "run", run)
    monkeypatch.setattr(launch.os, "execv", execute)
    with pytest.raises(SystemExit) as result:
        launch.main(["--gpu", "local", "--", "resume", "R"])
    assert result.value.code == 0
    run.assert_called_once_with(["bash", "scripts/prepare_colab.sh", "local"], cwd=controller, check=True)
    execute.assert_called_once_with(".venv/bin/autospire", ["autospire", "resume", "R"])


def test_vm_requires_drive_and_uses_checked_out_cli_without_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "f00\n")
    cmd = ["train", "R1", "--training", "a b; $USER.yaml"]
    with pytest.raises(RuntimeError, match="Mount Drive"):
        run_vm("main", cmd, tmp_path)
    run.assert_not_called()
    (tmp_path / "drive/MyDrive").mkdir(parents=True)
    repo = tmp_path / "autospire"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/prepare_colab.sh").write_text('test "$1" = cuda\n')
    trainer = repo / ".venv/bin/autospire"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        'print(json.dumps([sys.argv[1:],os.environ["AUTOSPIRE_REVISION"],os.environ["AUTOSPIRE_DEVICE"]]))\n'
        'sys.exit(9)\n'
    )
    trainer.chmod(0o700)
    with pytest.raises(SystemExit) as result:
        run_vm("main", cmd, tmp_path)
    assert result.value.code == 9
    assert run.call_args_list[-2].args[0][-1] == "main"
    assert run.call_args.args[0] == ["git", "checkout", "--detach", "FETCH_HEAD"]
    args, commit, device = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert args == ["--storage", str(tmp_path / "drive/MyDrive/AutoSpire"), *cmd]
    assert commit == "f00" and device == "cuda"


def test_uv_launcher_does_not_install_the_training_project_for_help(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    shutil.copyfile(launch.__file__, tmp_path / "launch.py")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "test-launcher"\nversion = "0"\ndependencies = ["unavailable-training-package"]\n'
    )
    result = subprocess.run(
        [uv, "run", "--offline", "launch.py", "--help"], cwd=tmp_path, text=True, capture_output=True,
        env={"HOME": str(tmp_path), "PATH": os.defpath, "UV_CACHE_DIR": str(tmp_path / "cache"), "UV_PYTHON": sys.executable},
    )
    assert result.returncode == 0, result.stderr
    assert "--gpu" in result.stdout
    assert not (tmp_path / ".venv").exists() and not (tmp_path / "uv.lock").exists()
