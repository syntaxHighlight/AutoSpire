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
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import ExitStack
from itertools import cycle
from pathlib import Path
from time import sleep
from typing import Never
from uuid import uuid4

from autospire.json_types import load_json
from autospire.storage import StorageLocation, parse_storage, resolve_dashboard_storage
from autospire.training import DASHBOARD_EVENT_TYPES

ROOT = Path(__file__).resolve().parents[2]
_S3_SETTINGS = (
    "AUTOSPIRE_S3_ENDPOINT", "AUTOSPIRE_S3_REGION",
    "AUTOSPIRE_S3_ACCESS_KEY_ID", "AUTOSPIRE_S3_SECRET_ACCESS_KEY",
)
RUNTIME_ENV_DEFAULTS: dict[str, str] = {
    "PYTHON_GIL": "0",
    "TRITON_DEFAULT_FP_FUSION": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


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


def clean_runtime_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a copy of the environment stripped of S3/AWS credentials and storage targets."""
    source = os.environ if base_env is None else base_env
    cleaned = {
        key: value for key, value in source.items()
        if key not in ("AUTOSPIRE_STORAGE", "AUTOSPIRE_DASHBOARD_STORAGE")
        and not key.startswith(("AUTOSPIRE_S3_", "AWS_"))
    }
    if extra:
        cleaned.update(extra)
    return cleaned


def _setup_env() -> dict[str, str]:
    return clean_runtime_env()


def _list_sessions() -> list[tuple[str, str]] | None:
    try:
        result = subprocess.run(
            ["colab", "sessions"], env=_setup_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    if "No active sessions found on server." in result.stdout:
        return []
    entries = re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware:", result.stdout, re.MULTILINE)
    if result.stdout.strip() and not entries:
        return None
    return entries


def _resolve_session_alias(session: str) -> str:
    """Resolve a raw Colab endpoint ID to its local colab-cli alias when available."""
    if not session.startswith(("gpu-", "tpu-", "m-")):
        return session
    entries = _list_sessions()
    if entries is None:
        return session
    for alias, endpoint in entries:
        if endpoint == session:
            if alias != "?":
                return alias
            raise SystemExit(
                f"Colab endpoint {session!r} has no local alias ([?]), so 'colab exec' cannot attach to it. "
                f"Release it with: colab stop -s {shlex.quote(session)}"
            )
    return session


def allocated(name: str) -> bool:
    """A timeout can leave a server-side assignment without a local name ([?])."""
    entries = _list_sessions()
    if entries is not None:
        names = [alias for alias, _ in entries]
        if name in names:
            return True
        unnamed = [ep for alias, ep in entries if alias == "?"]
        if not unnamed:
            return False
        stops = "; ".join(f"colab stop -s {shlex.quote(ep)}" for ep in unnamed)
        raise SystemExit(
            f"Cannot confirm allocation of {name}: Colab left unnamed assignment(s) ({', '.join(unnamed)}) "
            f"that 'colab exec' cannot target. Release with: {stops}"
        )
    raise SystemExit(f"Cannot confirm allocation of {name}. Check 'colab sessions' before retrying.")


def acquire(devices: tuple[str, ...], attempts: int, timeout: float, retry_delay: float = 5.0) -> str:
    """Retry only GPU allocation. Never replay a job."""
    if not shutil.which("colab"):
        raise SystemExit("Install with 'uv tool install google-colab-cli==0.8.1' and sign in with 'colab sessions'.")
    env = {**_setup_env(), "COLAB_CLI_REQUEST_TIMEOUT": str(timeout), "COLAB_CLI_ASSIGN_RETRIES": "0"}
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
        if subprocess.run(["colab", "stop", "-s", session], env=_setup_env(), timeout=60).returncode == 0:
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
        subprocess.run(["bash", "scripts/prepare_colab.sh", "local"], cwd=ROOT, env=_setup_env(), check=True)
    os.chdir(ROOT)
    os.execv(".venv/bin/autospire", ["autospire", *command])


def execute_colab(
    session: str,
    ref: str,
    command: list[str],
    *,
    storage: StorageLocation | None,
    dashboard_storage: str | None = None,
    dashboard_location: StorageLocation | None = None,
) -> int:
    session = _resolve_session_alias(session)
    job: dict[str, object] = {"ref": ref, "command": command, "storage": storage.raw if storage else None}
    if dashboard_storage is not None:
        job["dashboard_storage"] = dashboard_storage
    needs_s3 = bool((storage and storage.is_remote) or (dashboard_location and dashboard_location.is_remote))
    settings = {key: os.environ[key] for key in _S3_SETTINGS if key in os.environ} if needs_s3 else {}
    if not settings:
        return _stream_job(session, job)

    # colab exec logs both --env and stdin as notebook code. Upload data separately
    # into a private VM directory outside Drive and the checkout.
    job["settings_id"] = str(uuid4())
    directory = f"/content/autospire-s3-{job['settings_id']}"
    setup = ["colab", "exec", "-s", session]
    subprocess.run(setup, input=f"import os\nos.mkdir({directory!r}, 0o700)\n", text=True, env=_setup_env(), check=True)
    succeeded = False
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as stream:
            json.dump(settings, stream)
            stream.flush()
            # An HTTP failure can include the runtime's proxy token in the URL.
            upload = subprocess.run(
                ["colab", "upload", "-s", session, stream.name, f"{directory}/settings.json"],
                env=_setup_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if upload.returncode:
                print(f"colab upload failed (exit {upload.returncode})", file=sys.stderr)
                return upload.returncode
        code = _stream_job(session, job)
        succeeded = code == 0
        return code
    finally:
        # The VM consumes and removes the file before checkout. A failed upload
        # or a disconnect before the VM script starts can leave it behind.
        if not succeeded:
            cleanup = f"import os, shutil\nif os.path.isdir({directory!r}): shutil.rmtree({directory!r})\n"
            try:
                subprocess.run(setup, input=cleanup, text=True, env=_setup_env(), check=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                print(f"Check temporary directory {directory} in Colab session {session}.", file=sys.stderr)


def _is_dashboard_event(line: str) -> bool:
    if not line.lstrip().startswith("{"):
        return False
    try:
        event = load_json(line)
    except ValueError:
        return False
    return isinstance(event, dict) and event.get("type") in DASHBOARD_EVENT_TYPES


def _stream_job(session: str, job: dict[str, object]) -> int:
    argv = [
        "colab", "exec", "-s", session, "--timeout", "0", "--env", f"AUTOSPIRE_JOB={json.dumps(job)}",
        "-f", str(ROOT / "scripts/colab_vm.py"),
    ]
    directory = ROOT / ".local/runs/train" / f"colab-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
    with subprocess.Popen(argv, env=_setup_env(), stdout=subprocess.PIPE, text=True) as process, ExitStack() as files:
        assert process.stdout is not None
        log = None
        for line in process.stdout:
            if _is_dashboard_event(line):
                if log is None:
                    directory.mkdir(parents=True)
                    log = files.enter_context((directory / "events.jsonl").open("x", buffering=1))
                    print(f"Live events: {directory}", file=sys.stderr, flush=True)
                log.write(line)
            print(line, end="", flush=True)
        return process.wait()


def _resolve_acquire_params(max_retries: int, retry_delay: float, request_timeout: float | None) -> float:
    try:
        timeout = request_timeout if request_timeout is not None else float(os.getenv("COLAB_CLI_REQUEST_TIMEOUT") or 180)
    except ValueError as error:
        raise ValueError("COLAB_CLI_REQUEST_TIMEOUT must be numeric") from error
    if max_retries < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("request count and timeout must be positive and finite")
    if not math.isfinite(retry_delay) or retry_delay < 0:
        raise ValueError("retry delay must be non-negative and finite")
    return timeout


def acquire_session(
    *,
    gpu: tuple[str, ...],
    max_retries: int = 15,
    retry_delay: float = 5.0,
    request_timeout: float | None = None,
    mount_drive: bool = False,
) -> str:
    if gpu == ("local",):
        raise ValueError("acquire requires a Colab GPU target (not local)")
    timeout = _resolve_acquire_params(max_retries, retry_delay, request_timeout)
    allocated_session = acquire(gpu, max_retries, timeout, retry_delay)
    if mount_drive:
        try:
            subprocess.run(["colab", "drivemount", "-s", allocated_session, "/content/drive"], env=_setup_env(), check=True)
        except BaseException:
            release(allocated_session)
            raise
    print(
        f"Acquired session {allocated_session}.\n"
        f"Reuse:   autospire <command> --session {shlex.quote(allocated_session)}\n"
        f"Release: colab stop -s {shlex.quote(allocated_session)}",
        file=sys.stderr,
        flush=True,
    )
    return allocated_session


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
    dashboard_storage: str | None = None,
    command: list[str],
) -> int:
    if not command:
        raise ValueError("expected a command to run (e.g. train, resume, eval, bench)")
    location = parse_storage(storage)
    if storage is not None and location is None:
        raise ValueError("--storage requires a non-empty directory or S3 URI")
    dashboard_location = resolve_dashboard_storage(dashboard_storage, location)
    if session is not None:
        if gpu is not None:
            raise ValueError("--session cannot be used with --gpu")
        if keep_session:
            raise ValueError("--keep-session cannot be used with --session")
        if not session.strip():
            raise ValueError("expected a non-empty session name")
        return execute_colab(
            session, ref, command,
            storage=location, dashboard_storage=dashboard_storage, dashboard_location=dashboard_location,
        )
    assert gpu is not None
    if gpu == ("local",):
        if keep_session:
            raise ValueError("--keep-session requires a Colab GPU")
        return run_local(command)
    timeout = _resolve_acquire_params(max_retries, retry_delay, request_timeout)
    allocated_session = acquire(gpu, max_retries, timeout, retry_delay)
    ready = False
    try:
        if not location or not location.is_remote:
            subprocess.run(["colab", "drivemount", "-s", allocated_session, "/content/drive"], env=_setup_env(), check=True)
        ready = True
        return execute_colab(
            allocated_session, ref, command,
            storage=location, dashboard_storage=dashboard_storage, dashboard_location=dashboard_location,
        )
    finally:
        if keep_session and ready:
            reuse_suffix = ["--session", allocated_session]
            if location:
                reuse_suffix.extend(["--storage", location.raw])
            if dashboard_storage is not None:
                reuse_suffix.extend(["--dashboard-storage", dashboard_storage])
            print(
                f"Keeping session {allocated_session}.\n"
                f"Reuse:   autospire <command> {shlex.join(reuse_suffix)}\n"
                f"Release: colab stop -s {shlex.quote(allocated_session)}",
                file=sys.stderr,
                flush=True,
            )
        else:
            release(allocated_session)
