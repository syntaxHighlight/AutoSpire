"""Device selection and remote Colab execution for the unified `autospire` CLI.

Uses only the Python standard library so controller-only installs (`uv run --no-default-groups`)
can dispatch Colab jobs without installing PyTorch or building the Rust simulator.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from itertools import cycle
from pathlib import Path
from time import sleep
from typing import Never
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


def parse_gpu_targets(value: str) -> tuple[str, ...]:
    items = tuple(item.strip().lower() for item in value.split(","))
    if "local" in items:
        if len(items) != 1:
            raise argparse.ArgumentTypeError("use --gpu local on its own")
        return items
    for item in items:
        if not re.fullmatch(r"l4|(?:a100|h100|g4)(?::high-mem)?", item):
            raise argparse.ArgumentTypeError(f"invalid GPU {item!r}, use local, L4, A100[:high-mem], H100 or G4")
    if len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("use distinct GPUs")
    return items


def is_remote_storage(value: str | None) -> bool:
    if not value:
        return False
    raw = value.strip()
    if raw.startswith("rclone:"):
        return True
    return not raw.startswith(("/", ".", "~")) and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,}:.*", raw))


def allocated(name: str) -> bool:
    """A timeout can leave a server-side assignment without a local name ([?])."""
    result = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        names = re.findall(r"^\[([^\]]+)\] .* \| Hardware:", result.stdout, re.MULTILINE)
        if name in names:
            return True
        if (names and "?" not in names) or "No active sessions found on server." in result.stdout:
            return False
    raise SystemExit(f"Cannot confirm allocation of {name}. Check 'colab sessions' before retrying.")


def acquire(devices: tuple[str, ...], attempts: int, timeout: float, retry_delay: float = 5.0) -> str:
    """Retry only GPU allocation. Never replay a job."""
    if not shutil.which("colab"):
        raise SystemExit("Install with 'uv tool install google-colab-cli==0.8.1' and sign in with 'colab sessions'.")
    env = {**os.environ, "COLAB_CLI_REQUEST_TIMEOUT": str(timeout), "COLAB_CLI_ASSIGN_RETRIES": "0"}
    candidates = cycle(devices)
    for attempt in range(1, attempts + 1):
        target = next(candidates)
        gpu, _, high_mem = target.partition(":")
        name = f"autospire-{gpu}-{uuid4().hex[:10]}"
        command = ["colab", "new", "-s", name, "--gpu", gpu.upper()]
        if high_mem:
            command.append("--high-mem")
        print(f"[{attempt}/{attempts}] {target} → {name} ({timeout:g}s)", file=sys.stderr, flush=True)
        timed_out = False
        try:
            result = subprocess.run(command, env=env, timeout=timeout + 15, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if result.returncode == 0:
                return name
            failure = (result.stdout + result.stderr).strip()
            print(failure, file=sys.stderr)
            lowered = failure.lower()
            if "authorization code" in lowered:
                raise SystemExit("Sign in with 'colab sessions' before requesting a GPU.")
            timed_out = "timed out" in lowered
            uncertain = timed_out or any(marker in lowered for marker in ("http 502", "http 503", "http 504"))
        except subprocess.TimeoutExpired:
            timed_out = True
            uncertain = True
        except KeyboardInterrupt:
            if allocated(name):
                release(name)
            raise
        if uncertain and allocated(name):
            return name
        if attempt < attempts and attempt % len(devices) == 0 and retry_delay > 0 and not timed_out:
            sleep(retry_delay)
    raise SystemExit(f"No GPU available after {attempts} requests.")


def release(session: str) -> None:
    try:
        if subprocess.run(["colab", "stop", "-s", session], timeout=60).returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    print(f"Check GPU release manually: colab stop -s {session}", file=sys.stderr)


def run_local(command: list[str]) -> Never:
    # Serialize shared builds, then give the trainer direct ownership of Ctrl+C.
    lock = ROOT / ".local/runtime/prepare.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        subprocess.run(["bash", "scripts/prepare_colab.sh", "local"], cwd=ROOT, check=True)
    os.chdir(ROOT)
    os.execv(".venv/bin/autospire", ["autospire", *command])


def execute_colab(session: str, ref: str, command: list[str], *, storage: str | None = None) -> int:
    # The CLI transports data as JSON. No shell interpolation or generated program.
    job = json.dumps([ref, command])
    argv = ["colab", "exec", "-s", session, "--timeout", "0", "--env", f"AUTOSPIRE_JOB={job}"]
    if storage:
        argv.extend(["--env", f"AUTOSPIRE_STORAGE={storage}"])
        for key, value in sorted(os.environ.items()):
            if key.startswith("RCLONE_CONFIG_"):
                argv.extend(["--env", f"{key}={value}"])
    argv.extend(["-f", str(ROOT / "scripts/colab_vm.py")])
    directory = ROOT / ".local/runs/train" / f"colab-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
    with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) as process, ExitStack() as files:
        assert process.stdout is not None
        log = None
        for line in process.stdout:
            if line.startswith('{"type":"rloo_'):
                if log is None:
                    directory.mkdir(parents=True)
                    log = files.enter_context((directory / "events.jsonl").open("x", buffering=1))
                    print(f"Live events: {directory}", file=sys.stderr, flush=True)
                log.write(line)
            print(line, end="", flush=True)
        return process.wait()


def dispatch(
    *,
    gpu: tuple[str, ...] | None,
    session: str | None,
    keep_session: bool,
    ref: str,
    max_retries: int,
    retry_delay: float,
    request_timeout: float | None,
    storage: str | None,
    command: list[str],
) -> int:
    if not command:
        raise ValueError("expected a command to run (e.g. train, resume, eval, bench)")
    remote_storage = storage if is_remote_storage(storage) else None
    if session is not None:
        if gpu is not None:
            raise ValueError("--session cannot be used with --gpu")
        if keep_session:
            raise ValueError("--keep-session cannot be used with --session")
        if not session.strip():
            raise ValueError("expected a non-empty session name")
        return execute_colab(session, ref, command, storage=remote_storage)
    assert gpu is not None
    if gpu == ("local",):
        if keep_session:
            raise ValueError("--keep-session requires a Colab GPU")
        return run_local(command)
    try:
        timeout = request_timeout if request_timeout is not None else float(os.getenv("COLAB_CLI_REQUEST_TIMEOUT") or 180)
    except ValueError as error:
        raise ValueError("COLAB_CLI_REQUEST_TIMEOUT must be numeric") from error
    if max_retries < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("request count and timeout must be positive and finite")
    if not math.isfinite(retry_delay) or retry_delay < 0:
        raise ValueError("retry delay must be non-negative and finite")
    allocated_session = acquire(gpu, max_retries, timeout, retry_delay)
    ready = False
    try:
        if remote_storage is None:
            subprocess.run(["colab", "drivemount", "-s", allocated_session, "/content/drive"], check=True)
        ready = True
        return execute_colab(allocated_session, ref, command, storage=remote_storage)
    finally:
        if keep_session and ready:
            print(
                f"Keeping session {allocated_session}.\n"
                f"Reuse:   autospire --session {allocated_session} <command>\n"
                f"Release: colab stop -s {allocated_session}",
                file=sys.stderr,
                flush=True,
            )
        else:
            release(allocated_session)
