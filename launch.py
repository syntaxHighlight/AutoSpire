# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Run one AutoSpire command locally or on Colab.

    uv run launch.py --gpu local -- train R1
    uv run launch.py --gpu A100:high-mem,A100,L4 --max-retries 6 -- train R1
    uv run launch.py --session my-vm -- resume R1
    uv run launch.py --gpu L4 -- bench online sample --rounds 10
    uv run launch.py --gpu G4 --keep-session -- bench online sample --rounds 10

Install the official CLI and sign in once with 'colab sessions'. New sessions
mount Drive and are released on exit unless --keep-session is passed. An explicit
session stays under your control.
"""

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

ROOT = Path(__file__).resolve().parent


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
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


def targets(value: str) -> tuple[str, ...]:
    items = tuple(item.strip().lower() for item in value.split(","))
    if "local" in items:
        if len(items) != 1:
            raise argparse.ArgumentTypeError("use --gpu local on its own")
        return items
    for item in items:
        if not re.fullmatch(r"l4|(?:a100|h100|g4)(?::high-mem)?", item):
            raise argparse.ArgumentTypeError(f"invalid GPU {item!r}, use L4, A100[:high-mem], H100 or G4")
    if len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("use distinct GPUs")
    return items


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


def local(command: list[str]) -> Never:
    # Serialize shared builds, then give the trainer direct ownership of Ctrl+C.
    lock = ROOT / ".local/runtime/prepare.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        subprocess.run(["bash", "scripts/prepare_colab.sh", "local"], cwd=ROOT, check=True)
    os.chdir(ROOT)
    os.execv(".venv/bin/autospire", ["autospire", *command])


def _is_remote_storage(value: str | None) -> bool:
    if not value:
        return False
    raw = value.strip()
    if raw.startswith("rclone:"):
        return True
    return not raw.startswith(("/", ".", "~")) and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,}:.*", raw))


def execute(session: str, ref: str, command: list[str], *, storage: str | None = None) -> int:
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


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=targets, default=("l4",), help="local or an ordered list of Colab GPUs, default L4")
    device.add_argument("-s", "--session", help="use an existing session with Drive mounted, without stopping it")
    parser.add_argument("--ref", default="main", help="pushed Git ref for Colab, default main")
    parser.add_argument(
        "--storage",
        default=os.environ.get("AUTOSPIRE_STORAGE") or None,
        help="remote storage target for Colab (e.g. r2:autospire); skips Google Drive mount when set",
    )
    parser.add_argument("--keep-session", action="store_true", help="keep the newly allocated Colab session running after exit")
    parser.add_argument("--max-retries", type=int, default=15, help="total GPU request limit, default 15")
    parser.add_argument("--retry-delay", type=float, default=5.0, help="seconds to wait after a full GPU round fails, default 5")
    parser.add_argument("--request-timeout", type=float, help="seconds per allocation request, default COLAB_CLI_REQUEST_TIMEOUT or 180")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by the autospire command and all its arguments")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("expected -- COMMAND [ARGS...]")
    remote_storage = args.storage if _is_remote_storage(args.storage) else None
    if args.session is not None:
        if args.keep_session:
            parser.error("--keep-session cannot be used with --session")
        if not args.session.strip():
            parser.error("expected a non-empty session name")
        return execute(args.session, args.ref, command, storage=remote_storage)
    if args.gpu == ("local",):
        if args.keep_session:
            parser.error("--keep-session requires a Colab GPU")
        return local(command)
    try:
        timeout = args.request_timeout if args.request_timeout is not None else float(os.getenv("COLAB_CLI_REQUEST_TIMEOUT") or 180)
    except ValueError:
        parser.error("COLAB_CLI_REQUEST_TIMEOUT must be numeric")
    if args.max_retries < 1 or not math.isfinite(timeout) or timeout <= 0:
        parser.error("request count and timeout must be positive and finite")
    if not math.isfinite(args.retry_delay) or args.retry_delay < 0:
        parser.error("retry delay must be non-negative and finite")
    session = acquire(args.gpu, args.max_retries, timeout, args.retry_delay)
    ready = False
    try:
        if remote_storage is None:
            subprocess.run(["colab", "drivemount", "-s", session, "/content/drive"], check=True)
        ready = True
        return execute(session, args.ref, command, storage=remote_storage)
    finally:
        if args.keep_session and ready:
            print(
                f"Keeping session {session}.\n"
                f"Reuse:   uv run launch.py --session {session} -- <command>\n"
                f"Release: colab stop -s {session}",
                file=sys.stderr,
                flush=True,
            )
        else:
            release(session)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
