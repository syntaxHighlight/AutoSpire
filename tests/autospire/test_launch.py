"""Run the launcher against a local Colab CLI stand-in; never provision a real VM."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from autospire import cli, launcher
from autospire.training.run_metrics import RunStore

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(Path(__file__).resolve().parents[2])
    from scripts.colab_vm import run_vm


@pytest.fixture
def controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "sleep", lambda _: None)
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
assert not any(key.startswith(("AUTOSPIRE_S3_", "AWS_")) for key in os.environ)
assert "AUTOSPIRE_STORAGE" not in os.environ
vm = log.parent / "vm"
vm.mkdir(exist_ok=True)
if cmd[0] == "exec" and "-f" not in cmd:
    source = sys.stdin.read()
    with (log.parent / "history").open("a") as out:
        print(source, file=out)
    exec(source.replace("/content/", f"{vm}/"))
    sys.exit(0)
if cmd[0] == "upload":
    source = Path(cmd[-2])
    target = vm / Path(cmd[-1]).relative_to("/content")
    assert source.stat().st_mode & 0o777 == 0o600
    assert target.parent.stat().st_mode & 0o777 == 0o700
    target.write_bytes(source.read_bytes())
    if os.getenv("FAIL") == "upload":
        print("Upload failed: https://example.invalid?colab-runtime-proxy-token=fake-stdout-token")
        print("Upload failed: https://example.invalid?colab-runtime-proxy-token=fake-stderr-token", file=sys.stderr)
if cmd[0] == "exec" and os.getenv("FAIL") != "exec":
    job = json.loads(cmd[6].removeprefix("AUTOSPIRE_JOB="))
    if "settings_id" in job:
        path = vm / f"autospire-s3-{job['settings_id']}" / "settings.json"
        path.rename(log.parent / "received")
        path.parent.rmdir()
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
    print(os.getenv("EVENTS", '{"type":"rloo_round_committed","round":1,"summary":{}}'))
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
    cmd = ["eval", "R1", "--character", "Fool", "--character", "Silent", "--greedy"]
    assert cli.main([*cmd, "--gpu", "L4,A100:high-mem,A100", "--request-timeout", "7.5", "--ref", "x"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new"] * 5 + ["drivemount", "exec", "stop"]
    assert [c[3:] for c in calls[:5]] == [
        ["--gpu", "L4"], ["--gpu", "A100", "--high-mem"], ["--gpu", "A100"],
        ["--gpu", "L4"], ["--gpu", "A100", "--high-mem"],
    ]
    assert all(c[2] == calls[4][2] for c in calls[5:])
    execute = calls[6]
    assert execute[3:6] == ["--timeout", "0", "--env"]
    assert json.loads(execute[6].removeprefix("AUTOSPIRE_JOB=")) == {"ref": "x", "command": cmd, "storage": None}
    journal, = (controller / ".local/runs/train").glob("*/events.jsonl")
    assert json.loads(journal.read_text())["round"] == 1
    row, = RunStore(journal.parent.parent).list_runs()
    assert row["latest_round"] == 1
    assert not (controller / ".venv").exists()


def test_streamed_evaluations_ignore_field_order_and_pass_other_output_through(
    controller: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    restored = json.dumps({
        "type": "rloo_evaluation_restored", "round": 32, "character": "Ironclad", "verified_terminal_runs": 4, "wins": 1,
    }, sort_keys=True, separators=(",", ":"))
    completed = json.dumps({
        "type": "rloo_evaluation", "round": 32, "character": "Silent", "verified_terminal_runs": 2, "wins": 2,
    }, separators=(",", ":"))
    lines = [restored, '{"type":"rloo_evaluation",', '{"message":"rloo_evaluation"}', "still running", completed]
    monkeypatch.setenv("EVENTS", "\n".join(lines))
    assert cli.main(["resume", "R1", "--session", "mine"]) == 0
    assert capsys.readouterr().out.splitlines() == ["Setup done", *lines]
    journal, = (controller / ".local/runs/train").glob("*/events.jsonl")
    assert journal.read_text().splitlines() == [restored, completed]
    key = journal.parent.name
    series = RunStore(journal.parent.parent).get_series([key])[key]
    assert series["eval_steps"] == [32]
    assert series["eval_metrics"]["eval/outcome_win_rate"] == [0.5]


@pytest.mark.parametrize("action", ["drivemount", "exec"])
def test_failure_after_allocation_never_replays_the_command(
    controller: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    monkeypatch.setenv("FAIL", action)
    if action == "exec":
        assert cli.main(["resume", "R1", "--gpu", "L4,A100"]) == 4
    else:
        with pytest.raises(subprocess.CalledProcessError):
            cli.main(["resume", "R1", "--gpu", "L4,A100"])
    steps = [c[0] for c in commands(controller)]
    assert steps == ["new", "drivemount"] + (["exec"] if action == "exec" else []) + ["stop"]


def test_borrowed_session_is_never_stopped(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_EVENTS", "1")
    assert cli.main(["model-info", "-s", "mine"]) == 0
    command, = commands(controller)
    assert command[:3] == ["exec", "-s", "mine"]
    assert not (controller / ".local/runs/train").exists()


@pytest.mark.parametrize("fail_exec", [False, True])
def test_keep_session_skips_release_after_mount(
    controller: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail_exec: bool,
) -> None:
    if fail_exec:
        monkeypatch.setenv("FAIL", "exec")
    code = cli.main(["bench", "online", "trial-01", "--rounds", "10", "--gpu", "G4", "--keep-session"])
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
        cli.main(["bench", "online", "trial-01", "--gpu", "G4", "--keep-session"])
    assert [c[0] for c in commands(controller)] == ["new", "drivemount", "stop"]


@pytest.mark.parametrize("storage", ["/content/drive/MyDrive/Team A's archive", "s3://bucket/team /", "s3://bucket/ /"])
def test_keep_session_reuse_hint_preserves_the_selected_storage(
    controller: Path, capsys: pytest.CaptureFixture[str], storage: str,
) -> None:
    assert cli.main(["storage", "ls", "--gpu", "L4", "--keep-session", "--storage", storage]) == 0
    hint, = (line for line in capsys.readouterr().err.splitlines() if line.startswith("Reuse:"))
    tokens = shlex.split(hint)[1:]
    idx = tokens.index("<command>")
    assert tokens[:idx] == ["autospire"]
    assert tokens[idx + 1:] == ["--session", commands(controller)[0][2], "--storage", storage]
    assert cli.main(["storage", "rm", "R1", "--yes", *tokens[idx + 1:]]) == 0
    jobs = [json.loads(c[6].removeprefix("AUTOSPIRE_JOB=")) for c in commands(controller) if c[0] == "exec"]
    assert [job["storage"] for job in jobs] == [storage, storage]


@pytest.mark.parametrize("device", [["--session", "mine"], ["--gpu", "L4"]])
@pytest.mark.parametrize("source", ["environment", "explicit", "forwarded"])
def test_drive_storage_preserves_the_delete_target(
    controller: Path, monkeypatch: pytest.MonkeyPatch, device: list[str], source: str,
) -> None:
    storage = "/content/drive/MyDrive/Team A"
    monkeypatch.setenv("AUTOSPIRE_STORAGE", storage if source == "environment" else "s3://other-bucket")
    monkeypatch.setenv("AUTOSPIRE_S3_SECRET_ACCESS_KEY", "placeholder-secret")
    action = ["storage", "rm", "R1", "--yes"]
    if source == "environment":
        full_action = action
        argv = [*full_action, *device]
    elif source == "explicit":
        full_action = [*action, "--storage", storage]
        argv = [*full_action, *device]
    else:
        full_action = [*action, f"--storage={storage}"]
        argv = [*full_action, *device]
    assert cli.main(argv) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == (["exec"] if device[0] == "--session" else ["new", "drivemount", "exec", "stop"])
    execute = next(call for call in calls if call[0] == "exec")
    job = json.loads(execute[6].removeprefix("AUTOSPIRE_JOB="))
    assert job["storage"] == storage
    assert job["command"] == full_action
    assert "placeholder-secret" not in str(calls)


@pytest.mark.parametrize("device", [["-s", "mine"], ["--gpu", "L4"]])
def test_remote_storage_skips_drivemount_and_forwards_s3_settings_privately(
    controller: Path, monkeypatch: pytest.MonkeyPatch, device: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    settings = {
        "AUTOSPIRE_S3_ENDPOINT": "https://example.invalid",
        "AUTOSPIRE_S3_REGION": "us-east-1",
        "AUTOSPIRE_S3_ACCESS_KEY_ID": "placeholder-id",
        "AUTOSPIRE_S3_SECRET_ACCESS_KEY": "placeholder-secret; $HOME '",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("AUTOSPIRE_S3_UNRELATED", "private")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ambient")
    storage = "s3://autospire/team/training /"
    assert cli.main(["resume", "R1", *device, "--storage", storage]) == 0
    calls = commands(controller)
    steps = ["exec", "upload", "exec"]
    assert [c[0] for c in calls] == (steps if device[0] == "-s" else ["new", *steps, "stop"])
    setup, upload, execute = [call for call in calls if call[0] in ("exec", "upload")]
    assert setup[2] == upload[2] == execute[2]
    assert not Path(upload[-2]).exists()
    assert not list((controller / "vm").iterdir())
    assert json.loads((controller / "received").read_text()) == settings
    job = json.loads(execute[6].removeprefix("AUTOSPIRE_JOB="))
    assert job["storage"] == storage and job["command"] == ["resume", "R1", "--storage", storage]
    history = (controller / "history").read_text()
    captured = capsys.readouterr()
    for value in settings.values():
        assert value not in str(calls) + history + captured.out + captured.err


@pytest.mark.parametrize("fail", ["upload", "exec"])
def test_failure_removes_staged_settings_on_borrowed_vm(
    controller: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], fail: str,
) -> None:
    monkeypatch.setenv("FAIL", fail)
    monkeypatch.setenv("AUTOSPIRE_S3_SECRET_ACCESS_KEY", "placeholder-secret")
    args = ["train", "R1", "--session", "mine", "--storage", "s3://bucket"]
    assert cli.main(args) == 4
    output = capfd.readouterr()
    assert "fake-stdout-token" not in output.out + output.err
    assert "fake-stderr-token" not in output.out + output.err
    if fail == "upload":
        assert output.err.strip() == "colab upload failed (exit 4)"
    calls = commands(controller)
    assert not any(c[0] == "stop" for c in calls)
    assert not Path(next(c for c in calls if c[0] == "upload")[-2]).exists()
    assert not list((controller / "vm").iterdir())
    assert "placeholder-secret" not in str(calls) + (controller / "history").read_text()


def test_dotenv_loaded_without_overriding_existing_env(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(controller)
    (controller / ".env").write_text(
        '# comment\nAUTOSPIRE_STORAGE=s3://autospire\nexport AUTOSPIRE_S3_ENDPOINT="https://example.r2.cloudflarestorage.com"\nAUTOSPIRE_S3_REGION=auto\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_S3_ENDPOINT", raising=False)
    monkeypatch.setenv("AUTOSPIRE_S3_REGION", "us-east-1")
    try:
        assert cli.main(["resume", "R1", "--gpu", "L4"]) == 0
        calls = commands(controller)
        assert [c[0] for c in calls] == ["new", "exec", "upload", "exec", "stop"]
        assert json.loads(calls[3][6].removeprefix("AUTOSPIRE_JOB="))["storage"] == "s3://autospire"
        assert json.loads((controller / "received").read_text()) == {
            "AUTOSPIRE_S3_ENDPOINT": "https://example.r2.cloudflarestorage.com",
            "AUTOSPIRE_S3_REGION": "us-east-1",
        }
    finally:
        os.environ.pop("AUTOSPIRE_STORAGE", None)
        os.environ.pop("AUTOSPIRE_S3_ENDPOINT", None)


def test_timeout_checks_only_the_requested_session(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIMEOUT", "yes")
    assert cli.main(["train", "R", "--gpu", "G4,L4"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "sessions", "drivemount", "exec", "stop"]
    assert {c[2] for c in calls[2:]} == {calls[0][2]}


@pytest.mark.parametrize("failure", ["Allocation timed out.", "Backend returned HTTP 503 while allocating G4."])
def test_unnamed_assignment_never_starts_another_job(controller: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    monkeypatch.setenv("TIMEOUT", "yes")
    monkeypatch.setenv("FAILURE", failure)
    monkeypatch.setenv("SESSION", "?")
    with pytest.raises(SystemExit, match="Cannot confirm"):
        cli.main(["train", "R", "--gpu", "G4,L4"])
    assert [c[0] for c in commands(controller)] == ["new", "sessions"]


@pytest.mark.parametrize("status", ["empty", "other"])
def test_timeout_without_our_session_rotates_safely(controller: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    monkeypatch.setenv("TIMEOUT", status)
    monkeypatch.setenv("SESSION", "someone-else")
    assert cli.main(["train", "R", "--gpu", "G4,L4"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "sessions", "new", "drivemount", "exec", "stop"]
    assert [calls[0][-1], calls[2][-1]] == ["G4", "L4"]
    assert all(c[2] == calls[2][2] != "someone-else" for c in calls[3:])


def test_process_deadline_is_per_request_and_failed_lookup_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "colab")
    run = Mock(side_effect=[subprocess.TimeoutExpired("new", 27), subprocess.CompletedProcess([], 1, "", "unreachable")])
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(SystemExit, match="Cannot confirm"):
        cli.main(["train", "demo", "--gpu", "A100", "--request-timeout", "12"])
    assert run.call_count == 2 and run.call_args_list[0].kwargs["timeout"] == 27


def test_retry_delay_waits_only_between_full_rounds(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(launcher, "sleep", sleeps.append)
    monkeypatch.setenv("GRANT", "5")
    assert cli.main(["train", "R", "--gpu", "G4,A100,L4", "--retry-delay", "2.5"]) == 0
    assert sleeps == [2.5]

    sleeps.clear()
    (controller / "commands").unlink()
    assert cli.main(["train", "R", "--gpu", "G4,A100,L4", "--retry-delay", "0"]) == 0
    assert sleeps == []


def test_timeout_skips_round_end_retry_delay(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(launcher, "sleep", sleeps.append)
    monkeypatch.setenv("TIMEOUT", "empty")
    monkeypatch.setenv("GRANT", "2")
    assert cli.main(["train", "R", "--gpu", "G4", "--retry-delay", "5"]) == 0
    assert sleeps == []


def test_exhausted_gpu_requests_exit_without_starting_locally(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRANT", "10")
    local = Mock(return_value=0)
    monkeypatch.setattr(launcher, "run_local", local)
    with pytest.raises(SystemExit, match="3 requests"):
        cli.main(["train", "R", "--gpu", "A100,L4", "--max-retries", "3"])
    local.assert_not_called()
    assert [c[-1] for c in commands(controller)] == ["A100", "L4", "A100"]


@pytest.mark.parametrize(("args", "expected_error"), [
    (["--gpu", "L4,local"], "use --gpu local on its own"),
    (["--gpu", "local,L4"], "use --gpu local on its own"),
    (["--gpu", "A100, LOCAL ,L4"], "use --gpu local on its own"),
    (["--gpu", "T4"], "invalid GPU 't4'"),
    (["--gpu", "L4,L4"], "use distinct GPUs"),
    (["--gpu", "local:high-mem"], "invalid GPU 'local:high-mem'"),
    (["--gpu", "A100:bad"], "invalid GPU 'a100:bad'"),
    (["--gpu", "L4:high-mem"], "invalid GPU 'l4:high-mem'"),
    (["--session", "s", "--gpu", "L4"], "not allowed with argument -s/--session"),
    (["--session", ""], "non-empty session name"),
    (["--session", "s", "--keep-session"], "--keep-session cannot be used with --session"),
    (["--gpu", "local", "--keep-session"], "--keep-session requires a Colab GPU"),
    (["--gpu", "L4", "--request-timeout", "nan"], "request count and timeout must be positive and finite"),
    (["--gpu", "L4", "--max-retries", "0"], "request count and timeout must be positive and finite"),
    (["--gpu", "L4", "--retry-delay", "-1"], "retry delay must be non-negative and finite"),
    (["--gpu", "L4", "--retry-delay", "nan"], "retry delay must be non-negative and finite"),
    (["--gpu", "L4", "--storage", "s3://"], "Invalid S3 storage URI: 's3://'"),
    (["--gpu", "L4", "--storage", "s3:///prefix"], "Invalid S3 storage URI: 's3:///prefix'"),
    (["--gpu", "L4", "--storage", ""], "--storage requires a non-empty directory or S3 URI"),
    (["--session", "mine", "--storage", "   "], "--storage requires a non-empty directory or S3 URI"),
    (["--gpu", "L4", "--dashboard-storage", ""], "--dashboard-storage requires an S3 URI"),
    (["--gpu", "L4", "--dashboard-storage", "/local/dir"], "Invalid --dashboard-storage: '/local/dir'"),
    (["--gpu", "L4", "--dashboard-storage", "s3://"], "Invalid S3 storage URI: 's3://'"),
])
def test_invalid_allocations_never_touch_colab(
    controller: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    expected_error: str,
) -> None:
    run_local = Mock(side_effect=AssertionError("unexpected local dispatch"))
    acquire = Mock(side_effect=AssertionError("unexpected colab acquire"))
    execute_colab = Mock(side_effect=AssertionError("unexpected colab exec"))
    sub_run = Mock(side_effect=AssertionError("unexpected subprocess call"))
    monkeypatch.setattr(launcher, "run_local", run_local)
    monkeypatch.setattr(launcher, "acquire", acquire)
    monkeypatch.setattr(launcher, "execute_colab", execute_colab)
    monkeypatch.setattr(launcher.subprocess, "run", sub_run)
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "R", *args])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert expected_error in stderr
    run_local.assert_not_called()
    acquire.assert_not_called()
    execute_colab.assert_not_called()
    sub_run.assert_not_called()
    assert not (controller / "commands").exists()


def test_missing_colab_exits_without_starting_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    local = Mock(return_value=0)
    monkeypatch.setattr(launcher, "run_local", local)
    with pytest.raises(SystemExit, match="uv tool install"):
        cli.main(["train", "R", "--gpu", "L4"])
    local.assert_not_called()


@pytest.mark.parametrize("storage", [None, "s3://bucket/team", "s3://bucket/team /", "s3://bucket/ /", "/mnt/team drive"])
def test_local_cli_takes_over_after_one_setup(controller: Path, monkeypatch: pytest.MonkeyPatch, storage: str | None) -> None:
    monkeypatch.chdir(controller)
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "unused")
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.setenv("AUTOSPIRE_S3_SECRET_ACCESS_KEY", "placeholder-secret")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "placeholder-id")
    run = Mock()
    execute = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher.os, "execv", execute)
    action = ["storage", "rm", "R", "--yes"] if storage else ["resume", "R"]
    args = [*action, "--storage", storage] if storage else action
    with pytest.raises(SystemExit) as result:
        cli.main([*args, "--gpu", "local"])
    assert result.value.code == 0
    run.assert_called_once()
    assert run.call_args.args[0] == ["bash", "scripts/prepare_colab.sh", "local"]
    assert run.call_args.kwargs["cwd"] == controller and run.call_args.kwargs["check"]
    assert "AUTOSPIRE_S3_SECRET_ACCESS_KEY" not in run.call_args.kwargs["env"]
    assert "AWS_ACCESS_KEY_ID" not in run.call_args.kwargs["env"]
    assert os.environ["AUTOSPIRE_S3_SECRET_ACCESS_KEY"] == "placeholder-secret"
    execute.assert_called_once_with(".venv/bin/autospire", ["autospire", *args])


@pytest.mark.parametrize("storage", [None, "/content/drive/MyDrive/Team A", "s3://bucket/team /", "s3://bucket/ /"])
def test_vm_settings_only_reach_the_checked_out_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], storage: str | None,
) -> None:
    monkeypatch.setenv("AUTOSPIRE_STORAGE", "s3://stale")
    monkeypatch.setenv("AUTOSPIRE_S3_SECRET_ACCESS_KEY", "stale")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "stale")
    remote = bool(storage and storage.startswith("s3://"))
    settings_id = str(uuid4()) if remote else None
    directory = tmp_path / f"autospire-s3-{settings_id}"
    if remote:
        directory.mkdir()
        (directory / "settings.json").write_text(json.dumps({"AUTOSPIRE_S3_SECRET_ACCESS_KEY": "placeholder-secret"}))

    def git(cmd: list[str], *, env: dict[str, str], **kwargs: object) -> str:
        assert cmd[0] == "git"
        assert not directory.exists()
        assert not {"AUTOSPIRE_STORAGE", "AUTOSPIRE_S3_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}.intersection(env)
        return "f00\n"

    run = Mock(side_effect=git)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", git)
    cmd = ["train", "R1", "--training", "a b; $USER.yaml"]
    if not remote:
        with pytest.raises(RuntimeError, match="Mount Drive"):
            run_vm("main", cmd, tmp_path, storage=storage)
        run.assert_not_called()
        (tmp_path / "drive/MyDrive").mkdir(parents=True)
    repo = tmp_path / "autospire"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/prepare_colab.sh").write_text(
        'set -e\ntest "$1" = cuda\ntest -z "$AUTOSPIRE_S3_SECRET_ACCESS_KEY$AUTOSPIRE_STORAGE$AWS_SESSION_TOKEN"\n'
    )
    trainer = repo / ".venv/bin/autospire"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f'assert os.environ.get("AUTOSPIRE_S3_SECRET_ACCESS_KEY") == {("placeholder-secret" if remote else None)!r}\n'
        'assert "AWS_SESSION_TOKEN" not in os.environ\n'
        'print(json.dumps([sys.argv[1:],os.environ["AUTOSPIRE_STORAGE"],os.environ["AUTOSPIRE_REVISION"],os.environ["AUTOSPIRE_DEVICE"]]))\n'
        'sys.exit(9)\n'
    )
    trainer.chmod(0o700)
    with pytest.raises(SystemExit) as result:
        run_vm("main", cmd, tmp_path, storage=storage, settings_id=settings_id)
    assert result.value.code == 9
    assert run.call_args_list[-2].args[0][-1] == "main"
    assert run.call_args.args[0] == ["git", "checkout", "--detach", "FETCH_HEAD"]
    args, storage_env, commit, device = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert args == cmd
    assert storage_env == (storage or str(tmp_path / "drive/MyDrive/AutoSpire"))
    assert commit == "f00" and device == "cuda"


def test_controller_cli_runs_without_torch_installed() -> None:
    repo = Path(__file__).resolve().parents[2]
    for argv, expected in ((["--help"], ("acquire", "storage")), (["acquire", "--help"], ("--gpu", "--mount-drive"))):
        code = (
            "import sys; sys.modules['torch'] = None; "
            f"from autospire.cli import main; raise SystemExit(main({argv!r}))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo,
            env={**os.environ, "PYTHONPATH": str(repo / "src")},
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        for token in expected:
            assert token in result.stdout


def test_colab_drive_storage_with_remote_dashboard_mounts_drive_and_forwards_s3(
    controller: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AUTOSPIRE_S3_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AUTOSPIRE_S3_SECRET_ACCESS_KEY", "placeholder-secret")
    assert cli.main([
        "train", "R1",
        "--gpu", "L4", "--keep-session",
        "--storage", "/content/drive/MyDrive/AutoSpire",
        "--dashboard-storage", "s3://autospire",
    ]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new", "drivemount", "exec", "upload", "exec"]
    job = json.loads(calls[-1][6].removeprefix("AUTOSPIRE_JOB="))
    assert job["storage"] == "/content/drive/MyDrive/AutoSpire"
    assert job["dashboard_storage"] == "s3://autospire"
    assert json.loads((controller / "received").read_text()) == {
        "AUTOSPIRE_S3_ENDPOINT": "https://example.invalid",
        "AUTOSPIRE_S3_SECRET_ACCESS_KEY": "placeholder-secret",
    }
    hint, = (line for line in capsys.readouterr().err.splitlines() if line.startswith("Reuse:"))
    assert "--dashboard-storage s3://autospire" in hint


def test_local_gpu_forwards_dashboard_storage(controller: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(controller)
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    run = Mock()
    execute = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher.os, "execv", execute)
    with pytest.raises(SystemExit) as result:
        cli.main(["train", "R1", "--gpu", "local", "--dashboard-storage", "s3://panel"])
    assert result.value.code == 0
    execute.assert_called_once_with(
        ".venv/bin/autospire",
        ["autospire", "train", "R1", "--dashboard-storage", "s3://panel"],
    )


def test_run_vm_forwards_dashboard_storage_and_strips_stale_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AUTOSPIRE_DASHBOARD_STORAGE", "s3://stale")
    (tmp_path / "drive/MyDrive").mkdir(parents=True)
    repo = tmp_path / "autospire"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/prepare_colab.sh").write_text('set -e\ntest -z "${AUTOSPIRE_DASHBOARD_STORAGE:-}"\n')
    trainer = repo / ".venv/bin/autospire"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        'print(json.dumps([sys.argv[1:], os.environ.get("AUTOSPIRE_STORAGE"), os.environ.get("AUTOSPIRE_DASHBOARD_STORAGE")]))\n'
        "sys.exit(7)\n"
    )
    trainer.chmod(0o700)
    monkeypatch.setattr(subprocess, "run", Mock())
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value="abc\n"))
    with pytest.raises(SystemExit) as result:
        run_vm("main", ["train", "R1"], tmp_path, dashboard_storage="s3://panel")
    assert result.value.code == 7
    args, storage_env, dashboard_env = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert args == ["train", "R1"]
    assert storage_env == str(tmp_path / "drive/MyDrive/AutoSpire")
    assert dashboard_env == "s3://panel"


def test_acquire_allocates_gpu_without_running_command_or_stopping(
    controller: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["acquire", "--gpu", "L4,A100"]) == 0
    calls = commands(controller)
    assert [c[0] for c in calls] == ["new"]
    session = calls[0][2]
    out = capsys.readouterr()
    assert out.out.strip() == session
    assert f"autospire <command> --session {session}" in out.err
    assert f"colab stop -s {session}" in out.err


def test_acquire_mount_drive_and_release_on_mount_failure(
    controller: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cli.main(["acquire", "--gpu", "L4", "--mount-drive"]) == 0
    assert [c[0] for c in commands(controller)] == ["new", "drivemount"]

    (controller / "commands").unlink()
    monkeypatch.setenv("FAIL", "drivemount")
    with pytest.raises(subprocess.CalledProcessError):
        cli.main(["acquire", "--gpu", "L4", "--mount-drive"])
    assert [c[0] for c in commands(controller)] == ["new", "drivemount", "stop"]


def test_acquire_rejects_local_gpu(controller: Path) -> None:
    assert cli.main(["acquire", "--gpu", "local"]) == 1
    assert not (controller / "commands").exists()


def test_session_endpoint_id_resolves_alias_or_explains_unnamed_orphan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(launcher, "_list_sessions", lambda: [("my-l4", "gpu-l4-abc123")])
    assert launcher._resolve_session_alias("gpu-l4-abc123") == "my-l4"

    monkeypatch.setattr(launcher, "_list_sessions", lambda: [("?", "gpu-l4-orphan99")])
    with pytest.raises(SystemExit, match="colab stop -s gpu-l4-orphan99"):
        launcher._resolve_session_alias("gpu-l4-orphan99")


def test_abbreviated_gpu_option_is_rejected_without_dispatching(
    controller: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = Mock(return_value=0)
    monkeypatch.setattr(launcher, "run_local", local)
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "R", "--gp", "local"])
    assert exc.value.code == 2
    local.assert_not_called()
    assert not (controller / "commands").exists()


def _load_build_campaign_module():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "vendor/spire-sim/tools/build_campaign.py"
    spec = importlib.util.spec_from_file_location("test_build_campaign_isolated", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_campaign_atomic_publish_a_b_a_interrupted_and_container_prebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse

    bc = _load_build_campaign_module()
    sim_root = tmp_path / "vendor/spire-sim"
    for folder in ("tools", "campaign", "spire_native", "versions"):
        (sim_root / folder).mkdir(parents=True)
    source_file = sim_root / "spire_native/src.rs"
    (sim_root / "spire_native/Cargo.toml").write_text('[package]\nname = "spire-native"\n', encoding="utf-8")
    target_dir = tmp_path / "target/campaign"
    release_dir = target_dir / "release"
    lib_name = "libspire_native.dylib" if os.uname().sysname == "Darwin" else "libspire_native.so"
    rulesets = {"A": "a" * 64, "B": "b" * 64}
    state = {"variant": "A", "builds": [], "fail_mode": None}

    def set_variant(variant: str) -> None:
        state["variant"] = variant
        source_file.write_text(f"// variant {variant}\n", encoding="utf-8")

    def fake_prepare(_source: Path, _build: Path) -> str:
        return rulesets[state["variant"]]

    def fake_run(*cmd: object, env: dict[str, str] | None = None, **_kwargs: object) -> None:
        assert env is not None
        assert not (release_dir / bc.STAMP_NAME).exists(), "old stamp must be invalidated before build writes"
        state["builds"].append((state["variant"], env["SPIRE_RULESET_SHA256"]))
        release_dir.mkdir(parents=True, exist_ok=True)
        if state["fail_mode"] == "interrupt":
            (release_dir / lib_name).write_text("partial-corrupt-binary", encoding="utf-8")
            raise KeyboardInterrupt("simulated build interruption")
        written_rules = "0" * 64 if state["fail_mode"] == "wrong_rules" else env["SPIRE_RULESET_SHA256"]
        payload = {"variant": state["variant"], "rules": written_rules}
        (release_dir / lib_name).write_text(json.dumps(payload), encoding="utf-8")

    def fake_verify(_py_bin: Path, directory: Path, *, expected_ruleset: str | None = None) -> bool:
        ext_path = directory / "_spire_native.so"
        if not ext_path.exists():
            return False
        try:
            payload = json.loads(ext_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        rules = payload.get("rules")
        if not isinstance(rules, str) or len(rules) != 64 or not all(c in "0123456789abcdef" for c in rules):
            return False
        return not expected_ruleset or rules == expected_ruleset

    monkeypatch.setattr(bc, "ROOT", sim_root)
    monkeypatch.setattr(bc, "prepare", fake_prepare)
    monkeypatch.setattr(bc, "run", fake_run)
    monkeypatch.setattr(bc, "_verify_native", fake_verify)
    monkeypatch.setattr(bc, "_ensure_cargo", lambda _rt: dict(os.environ))
    monkeypatch.setattr(bc.shutil, "which", lambda _tool, **_kw: "/usr/bin/fake")

    def make_args(*, allow_unstamped: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            source=tmp_path / "upstream",
            offline=True,
            target_dir=target_dir,
            test=False,
            python=Path(sys.executable),
            no_python=False,
            release_base="https://example.invalid",
            no_prebuilt=True,
            runtime_dir=None,
            allow_unstamped=allow_unstamped,
        )

    # Scenario 1: A -> B (plain build) -> A (ensure_native must rebuild A, not reuse B).
    set_variant("A")
    key_a = bc.native_key(portable=False)
    bc.ensure_native(make_args())
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "A", "rules": rulesets["A"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a

    set_variant("B")
    key_b = bc.native_key(portable=False)
    assert key_b != key_a
    bc._build_native(make_args())
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "B", "rules": rulesets["B"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_b

    set_variant("A")
    bc.ensure_native(make_args())
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "A", "rules": rulesets["A"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a
    assert [variant for variant, _ in state["builds"]] == ["A", "B", "A"]

    # Scenario 2: Build interruption invalidates old stamp and forces rebuild on next ensure_native.
    set_variant("B")
    state["fail_mode"] = "interrupt"
    with pytest.raises(KeyboardInterrupt):
        bc._build_native(make_args())
    assert not (release_dir / bc.STAMP_NAME).exists()

    state["fail_mode"] = None
    set_variant("A")
    bc.ensure_native(make_args())
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "A", "rules": rulesets["A"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a
    assert [variant for variant, _ in state["builds"]] == ["A", "B", "A", "B", "A"]

    # Scenario 2b: Ruleset verification mismatch rejects build and leaves no stamp.
    state["fail_mode"] = "wrong_rules"
    with pytest.raises(SystemExit, match="failed verification"):
        bc._build_native(make_args())
    assert not (release_dir / bc.STAMP_NAME).exists()

    # Scenario 3: Valid unstamped container preinstalled library is reused without building.
    state["fail_mode"] = None
    (sim_root / "spire_native/Cargo.toml").unlink()
    (release_dir / lib_name).write_text(json.dumps({"variant": "container", "rules": "c" * 64}), encoding="utf-8")
    builds_before = len(state["builds"])
    bc.ensure_native(make_args(allow_unstamped=True))
    assert len(state["builds"]) == builds_before
    assert not (release_dir / bc.STAMP_NAME).exists()


def test_build_campaign_verify_native_checks_real_ruleset_identity(tmp_path: Path) -> None:
    repo_so = Path(__file__).resolve().parents[2] / "vendor/spire-sim/target/campaign/release/_spire_native.so"
    if not repo_so.exists():
        pytest.skip("prebuilt _spire_native.so not present in workspace")
    bc = _load_build_campaign_module()
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    resolved = repo_so.resolve()
    (release_dir / resolved.name).symlink_to(resolved)
    (release_dir / "_spire_native.so").symlink_to(resolved.name)

    actual_rules = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, json, sys; "
                "spec = importlib.util.spec_from_file_location('_spire_native', sys.argv[1]); "
                "mod = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(mod); "
                "print(json.loads(mod.training_catalog())['rules'])"
            ),
            str(release_dir / "_spire_native.so"),
        ],
        text=True,
    ).strip()
    assert bc._verify_native(Path(sys.executable), release_dir)
    assert bc._verify_native(Path(sys.executable), release_dir, expected_ruleset=actual_rules)
    assert not bc._verify_native(Path(sys.executable), release_dir, expected_ruleset="0" * 64)


def test_build_campaign_mid_build_source_drift_staging_interrupt_and_slim_image_offline_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse
    import shutil

    bc = _load_build_campaign_module()
    sim_root = tmp_path / "vendor/spire-sim"
    for folder in ("tools", "campaign", "spire_native/src/sim", "versions"):
        (sim_root / folder).mkdir(parents=True)
    source_file = sim_root / "spire_native/src/sim/mod.rs"
    (sim_root / "spire_native/Cargo.toml").write_text('[package]\nname = "spire-native"\n', encoding="utf-8")
    (sim_root / "campaign/patch.txt").write_text("patch-a\n", encoding="utf-8")
    (sim_root / "versions/v1.json").write_text("{}\n", encoding="utf-8")
    target_dir = tmp_path / "target/campaign"
    release_dir = target_dir / "release"
    lib_name = "libspire_native.dylib" if os.uname().sysname == "Darwin" else "libspire_native.so"
    rulesets = {"A": "a" * 64, "B": "b" * 64}
    state: dict[str, object] = {"variant": "A", "switch_mid_compile": False, "builds": []}

    def set_variant(variant: str) -> None:
        state["variant"] = variant
        source_file.write_text(f"// variant {variant}\n", encoding="utf-8")

    def fake_prepare(_source: Path, _build: Path) -> str:
        return rulesets[str(state["variant"])]

    def fake_run(*_cmd: object, env: dict[str, str] | None = None, **_kwargs: object) -> None:
        assert env is not None
        state["builds"].append((state["variant"], env["SPIRE_RULESET_SHA256"]))  # type: ignore[union-attr]
        release_dir.mkdir(parents=True, exist_ok=True)
        payload = {"variant": state["variant"], "rules": env["SPIRE_RULESET_SHA256"]}
        (release_dir / lib_name).write_text(json.dumps(payload), encoding="utf-8")
        if state["switch_mid_compile"]:
            # Simulate workspace changing from A to B while cargo was compiling A.
            set_variant("B")

    def fake_probe(_py_bin: Path, directory: Path) -> str | None:
        ext_path = directory / "_spire_native.so"
        if not ext_path.exists():
            return None
        try:
            payload = json.loads(ext_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        rules = payload.get("rules")
        return rules if bc._is_valid_ruleset(rules) else None

    monkeypatch.setattr(bc, "ROOT", sim_root)
    monkeypatch.setattr(bc, "prepare", fake_prepare)
    monkeypatch.setattr(bc, "run", fake_run)
    monkeypatch.setattr(bc, "_probe_native_ruleset", fake_probe)
    monkeypatch.setattr(bc, "_ensure_cargo", lambda _rt: dict(os.environ))
    monkeypatch.setattr(bc.shutil, "which", lambda _tool, **_kw: "/usr/bin/fake")

    def make_args(
        *,
        publish_staging: Path | None = None,
        expected_key: str | None = None,
        no_prebuilt: bool = True,
    ) -> argparse.Namespace:
        return argparse.Namespace(
            source=tmp_path / "upstream",
            offline=True,
            target_dir=target_dir,
            test=False,
            python=Path(sys.executable),
            no_python=False,
            release_base="https://example.invalid",
            no_prebuilt=no_prebuilt,
            runtime_dir=None,
            allow_unstamped=False,
            publish_staging=publish_staging,
            expected_key=expected_key,
        )

    # 1. Mid-build source change (prepare A, compile A, workspace switches to B mid-compile):
    #    must refuse to publish B's stamp onto A's binary!
    set_variant("A")
    state["switch_mid_compile"] = True
    with pytest.raises(SystemExit, match="changed during build"):
        bc._build_native(make_args())
    assert not (release_dir / bc.STAMP_NAME).exists()
    assert not (release_dir / bc.IDENTITY_NAME).exists()
    state["switch_mid_compile"] = False

    # 2. Clean build for A, then verify interrupted/corrupt cache staging leaves live A untouched.
    set_variant("A")
    key_a = bc.native_key(portable=False)
    bc.ensure_native(make_args())
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a
    identity_a = json.loads((release_dir / bc.IDENTITY_NAME).read_text())
    assert identity_a["key"] == key_a
    assert identity_a["ruleset"] == rulesets["A"]

    corrupt_staging = tmp_path / "staging-corrupt"
    corrupt_staging.mkdir()
    (corrupt_staging / lib_name).write_text("truncated-tar-extract", encoding="utf-8")
    (corrupt_staging / "_spire_native.so").symlink_to(lib_name)
    with pytest.raises(SystemExit, match="failed pre-publish verification"):
        bc.publish_staging(make_args(publish_staging=corrupt_staging, expected_key=key_a))
    # Live release directory must remain intact with A's binary and stamp.
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "A", "rules": rulesets["A"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a

    # 3. Valid staged archive atomically replaces release and publishes stamp + identity.
    set_variant("B")
    key_b = bc.native_key(portable=False)
    assert key_b != key_a
    good_staging = tmp_path / "staging-good"
    good_staging.mkdir()
    (good_staging / lib_name).write_text(json.dumps({"variant": "B", "rules": rulesets["B"]}), encoding="utf-8")
    (good_staging / "_spire_native.so").symlink_to(lib_name)
    bc.publish_staging(make_args(publish_staging=good_staging, expected_key=key_b))
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "B", "rules": rulesets["B"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_b
    assert json.loads((release_dir / bc.IDENTITY_NAME).read_text())["ruleset"] == rulesets["B"]

    # 4. A -> B -> A transition in full source tree rebuilds A cleanly.
    set_variant("A")
    builds_before_a = len(state["builds"])  # type: ignore[arg-type]
    bc.ensure_native(make_args())
    assert len(state["builds"]) == builds_before_a + 1  # type: ignore[arg-type]
    assert json.loads((release_dir / "_spire_native.so").read_text()) == {"variant": "A", "rules": rulesets["A"]}
    assert (release_dir / bc.STAMP_NAME).read_text().strip() == key_a

    # 5. Slim runtime image offline reuse (#32):
    #    Strip full source tree to match Dockerfile runtime layer (no Cargo.toml, no campaign/).
    (sim_root / "spire_native/Cargo.toml").unlink()
    shutil.rmtree(sim_root / "campaign")
    assert bc.native_key(portable=False) != key_a, "recomputing key on stripped tree differs from build key"
    assert bc._resolved_print_native_key(target_dir) == key_a

    # Disable download AND remove all build tools to prove offline reuse never touches network or compiler.
    download_mock = Mock(side_effect=AssertionError("slim image must not download prebuilt"))
    monkeypatch.setattr(bc, "_download_prebuilt", download_mock)
    monkeypatch.setattr(bc.shutil, "which", lambda _tool, **_kw: None)
    builds_before_slim = len(state["builds"])  # type: ignore[arg-type]
    bc.ensure_native(make_args(no_prebuilt=False))
    assert len(state["builds"]) == builds_before_slim  # type: ignore[arg-type]
    download_mock.assert_not_called()

    # If the binary's ruleset is tampered with in the slim image, reuse must fail rather than trust the stamp.
    (release_dir / lib_name).write_text(json.dumps({"variant": "tampered", "rules": "f" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="Missing build tool"):
        bc.ensure_native(make_args(no_prebuilt=True))

    # Verify prepare_colab.sh stages cache extraction before publishing via build_campaign.py.
    prepare_script = (Path(__file__).resolve().parents[2] / "scripts/prepare_colab.sh").read_text(encoding="utf-8")
    assert "restore_to" in prepare_script
    assert "--publish-staging" in prepare_script


def test_list_sessions_returns_none_on_timeout_and_oserror() -> None:
    with patch("autospire.launcher.subprocess.run", side_effect=subprocess.TimeoutExpired(["colab", "sessions"], 30)):
        assert launcher._list_sessions() is None
    with patch("autospire.launcher.subprocess.run", side_effect=OSError("missing colab")):
        assert launcher._list_sessions() is None


def test_list_sessions_returns_none_on_unrecognized_nonempty_output() -> None:
    proc = subprocess.CompletedProcess(["colab", "sessions"], 0, stdout="Unexpected CLI banner\n", stderr="")
    with patch("autospire.launcher.subprocess.run", return_value=proc):
        assert launcher._list_sessions() is None


def test_list_sessions_parses_empty_and_active_sessions() -> None:
    empty = subprocess.CompletedProcess(
        ["colab", "sessions"], 0, stdout="No active sessions found on server.\n", stderr="",
    )
    with patch("autospire.launcher.subprocess.run", return_value=empty):
        assert launcher._list_sessions() == []

    active = subprocess.CompletedProcess(
        ["colab", "sessions"], 0, stdout="[my-gpu] gpu-12345 | Hardware: L4\n", stderr="",
    )
    with patch("autospire.launcher.subprocess.run", return_value=active):
        assert launcher._list_sessions() == [("my-gpu", "gpu-12345")]
