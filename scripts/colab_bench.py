"""Colab GPU test & benchmark runner with SSH/rsync sync, Drive caching, and session reuse.

Usage examples:
    python3 scripts/colab_bench.py L4 --suite smoke --keep
    python3 scripts/colab_bench.py L4 --session autospire-l4 --suite smoke --keep
    python3 scripts/colab_bench.py L4 --session autospire-l4 --suite medium
    python3 scripts/colab_bench.py L4 --session autospire-l4 --suite ab --base-ref 88717486
    python3 scripts/colab_bench.py L4 --session autospire-l4 --suite pytest
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / ".local" / "colab" / "bench"
REMOTE_ROOT = "/content/autospire"
REMOTE_RUNS = "/content/runs"
REMOTE_DRIVE = "/content/drive"
DRIVE_ROOT = f"{REMOTE_DRIVE}/MyDrive/AutoSpire"
DRIVE_CACHE_DIR = f"{DRIVE_ROOT}/colab-cache"
DRIVE_BENCH_DIR = f"{DRIVE_ROOT}/bench"
REMOTE_HOST = "root@colab-runtime"

DEFAULT_MODEL = "configs/models/scene-20m-mingru-critic.yaml"
DEFAULT_TRAINING = "configs/training/rloo-l4-50.yaml"
DEFAULT_SEED = 76314850

DEFAULT_CUDA_PYTEST_TARGETS = (
    "tests/kernels/",
    "tests/autospire/test_frozen_weights.py",
    "tests/autospire/test_rloo.py",
    "tests/autospire/test_visible_round.py",
    "tests/autospire/test_cuda_graph.py",
    "tests/autospire/test_native_rollout.py",
    "tests/autospire/test_native_ext.py",
    "tests/autospire/test_static_packing.py",
)

SYNC_PATHS = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "README.md",
    "src",
    "tests",
    "configs",
    "data",
    "scripts",
    "vendor/spire-sim",
)

SYNC_EXCLUDES = (
    "vendor/spire-sim/target/",
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    "*.pyc",
    "._*",
    ".DS_Store",
)

_TRANSIENT_SSH_MARKERS = (
    "429",
    "UNEXPECTED_EOF_WHILE_READING",
    "Connection was lost",
    "Connection reset",
    "Connection closed",
    "Broken pipe",
    "closed by remote host",
    "WebSocket connection failed",
)


@dataclass(frozen=True, slots=True)
class BenchSpec:
    model: str = DEFAULT_MODEL
    training: str = DEFAULT_TRAINING
    seed: int = DEFAULT_SEED
    schedule: str = "streaming"
    lag: int = 4
    groups: int = 16
    concurrency: int = 96
    batch: int = 32
    microbatch: int | None = 4
    objective: str = "cispo"
    rounds: int = 10
    warmup: int = 3
    drain: int = 1
    fixed_openings: bool = True
    diagnostics: bool = False


def build_proxy_command(session: str, *, force: bool = False) -> str:
    colab_bin = shutil.which("colab") or "colab"
    parts = [colab_bin, "ssh", "--proxy-mode"]
    if force:
        parts.append("--force")
    parts.extend(["-s", session])
    return shlex.join(parts)


def build_ssh_base_args(session: str, *, force: bool = False) -> list[str]:
    return [
        "ssh",
        "-o", f"ProxyCommand={build_proxy_command(session, force=force)}",
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={os.devnull}",
        "-o", "LogLevel=ERROR",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=6",
    ]


def _existing_sync_paths(src: Path, paths: tuple[str, ...] = SYNC_PATHS) -> list[str]:
    selected = [rel for rel in paths if (src / rel).exists()]
    if not selected:
        raise ValueError(f"No sync paths found under {src}")
    return selected


def _tar_create_cmd(
    src: Path,
    dest: str,
    *,
    paths: tuple[str, ...] = SYNC_PATHS,
    excludes: tuple[str, ...] = SYNC_EXCLUDES,
) -> list[str]:
    cmd = ["tar"]
    if sys.platform == "darwin":
        cmd.extend(["--no-xattrs", "--no-mac-metadata"])
    for pattern in excludes:
        cmd.append(f"--exclude={pattern.rstrip('/')}")
    cmd.extend(["-czf", dest, *_existing_sync_paths(src, paths)])
    return cmd


def build_rsync_command(
    session: str,
    src: Path,
    remote_dest: str,
    *,
    delete: bool = True,
    paths: tuple[str, ...] = SYNC_PATHS,
    excludes: tuple[str, ...] = SYNC_EXCLUDES,
    force: bool = False,
) -> list[str]:
    ssh_cmd = shlex.join(build_ssh_base_args(session, force=force))
    cmd = ["rsync", "-rlptzR"]
    if delete:
        cmd.append("--delete")
    for pattern in excludes:
        cmd.extend(["--exclude", pattern])
    cmd.extend(["-e", ssh_cmd, *_existing_sync_paths(src, paths), f"{REMOTE_HOST}:{remote_dest.rstrip('/')}/"])
    return cmd


def build_rsync_download_command(
    session: str,
    remote_src: str,
    local_dest: Path,
    *,
    force: bool = False,
) -> list[str]:
    ssh_cmd = shlex.join(build_ssh_base_args(session, force=force))
    return [
        "rsync", "-az",
        "-e", ssh_cmd,
        f"{REMOTE_HOST}:{remote_src}",
        str(local_dest),
    ]


def build_bench_command(remote_out: str, spec: BenchSpec) -> list[str]:
    cmd = [
        "uv", "run", "--no-sync", "python", "scripts/bench_gpu.py", "online", remote_out,
        "--model", spec.model,
        "--training", spec.training,
        "--seed", str(spec.seed),
        "--schedule", spec.schedule,
        "--lag", str(spec.lag),
        "--groups", str(spec.groups),
        "--concurrency", str(spec.concurrency),
        "--batch", str(spec.batch),
        "--rounds", str(spec.rounds),
        "--warmup", str(spec.warmup),
        "--drain", str(spec.drain),
        "--objective", spec.objective,
    ]
    if spec.microbatch is not None:
        cmd.extend(["--microbatch", str(spec.microbatch)])
    if spec.fixed_openings:
        cmd.append("--fixed-openings")
    if spec.diagnostics:
        cmd.append("--diagnostics")
    return cmd


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_active_sessions(output: str) -> set[str]:
    sessions: set[str] = set()
    for raw in _ANSI_RE.sub("", output).splitlines():
        line = raw.strip()
        if not line or line.startswith("─") or line.startswith("╭") or line.startswith("╰"):
            continue
        if line.startswith("["):
            end = line.find("]")
            if end > 1:
                name = line[1:end].strip()
                if name and name.lower() not in {"colab", "?"}:
                    sessions.add(name)
            continue
        if line.startswith("│"):
            cells = [c.strip() for c in line.strip("│").split("│")]
            if cells and cells[0] and cells[0].lower() not in {"name", "session"}:
                sessions.add(cells[0])
            continue
        token = line.split()[0]
        if token.lower() not in {"name", "session", "no", "active"} and not token.startswith("-"):
            sessions.add(token)
    return sessions


def list_active_sessions() -> set[str]:
    for attempt in range(3):
        try:
            proc = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                return parse_active_sessions(proc.stdout + "\n" + proc.stderr)
        except subprocess.TimeoutExpired:
            pass
        if attempt < 2:
            time.sleep(1)
    return set()


def acquire_session(
    gpu: str,
    *,
    session_name: str,
    max_retries: int,
    retry_wait: int,
    max_wait: int,
    start_timeout: int,
) -> tuple[str, bool]:
    """Return (session_name, created_new)."""
    if session_name:
        active = list_active_sessions()
        if session_name in active:
            print(f"[colab-bench] Reusing active session: {session_name}", flush=True)
            return session_name, False

    wait = retry_wait
    gpu_lc = gpu.lower()
    for attempt in range(1, max_retries + 1):
        name = session_name or f"bench-{gpu_lc}-{time.strftime('%H%M%S')}"
        print(f"[colab-bench] [{attempt}/{max_retries}] Requesting {gpu} session {name}...", flush=True)
        try:
            proc = subprocess.run(
                ["colab", "new", "-s", name, "--gpu", gpu],
                capture_output=True,
                text=True,
                timeout=start_timeout,
            )
            if proc.returncode == 0:
                if proc.stdout.strip():
                    print(proc.stdout.strip(), flush=True)
                return name, True
            msg = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
            print(f"[colab-bench] Allocation failed (rc={proc.returncode}): {' | '.join(msg)}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[colab-bench] Allocation timed out after {start_timeout}s", flush=True)
            subprocess.run(["colab", "stop", "-s", name], check=False, capture_output=True, timeout=30)

        if attempt < max_retries:
            print(f"[colab-bench] Backing off {wait}s before retry {attempt + 1}/{max_retries}...", flush=True)
            time.sleep(wait)
            wait = min(max_wait, int(wait * 1.5))
    raise RuntimeError(f"Failed to acquire {gpu} after {max_retries} attempts")


def _is_transient_ssh_error(returncode: int, text: str) -> bool:
    return returncode == 255 or any(marker in text for marker in _TRANSIENT_SSH_MARKERS)


def ssh_exec(
    session: str,
    bash_cmd: str,
    *,
    timeout: int = 120,
    check: bool = True,
    stream: bool = False,
    retries: int = 4,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command on the Colab session over SSH with transient retries."""
    last_proc: subprocess.CompletedProcess[str] | None = None
    last_err = ""
    remote_cmd = f"bash -lc {shlex.quote(bash_cmd)}"
    force_next = False
    for attempt in range(1, retries + 1):
        cmd = [*build_ssh_base_args(session, force=force_next), REMOTE_HOST, remote_cmd]
        try:
            if stream:
                proc = subprocess.run(cmd, timeout=timeout, text=True)
                last_proc = proc
                if proc.returncode == 0:
                    return proc
                if attempt < retries and proc.returncode == 255:
                    time.sleep(2 * attempt)
                    continue
                if check:
                    raise RuntimeError(f"Remote command failed (rc={proc.returncode}): {bash_cmd}")
                return proc
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            last_err = f"timeout after {timeout}s"
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            if check:
                raise RuntimeError(f"Remote command timed out after {retries} attempts: {bash_cmd}") from exc
            return subprocess.CompletedProcess(cmd, 124, "", last_err)
        last_proc = proc
        if proc.returncode == 0:
            return proc
        combined = proc.stdout + "\n" + proc.stderr
        last_err = combined.strip()[-600:]
        if attempt < retries and _is_transient_ssh_error(proc.returncode, combined):
            force_next = "429" in combined
            time.sleep(2 * attempt)
            continue
        if check:
            raise RuntimeError(f"Remote command failed (rc={proc.returncode}): {last_err}")
        return proc
    assert last_proc is not None
    return last_proc


def run_detached_remote(
    session: str,
    job_name: str,
    script_body: str,
    *,
    poll_interval: int = 5,
    max_minutes: int = 180,
) -> tuple[int, str]:
    """Launch a disconnect-proof detached bash script on Colab and stream its log."""
    job_dir = f"/content/bench-jobs/{job_name}"
    script_path = f"{job_dir}/run.sh"
    log_path = f"{job_dir}/run.log"
    rc_path = f"{job_dir}/run.rc"
    pid_path = f"{job_dir}/run.pid"
    wrapped = (
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        f"{script_body}\n"
        "status=$?\n"
        f"printf '%s\\n' \"$status\" > {shlex.quote(rc_path)}\n"
        "exit \"$status\"\n"
    )
    py_spawn = (
        "import os, pathlib, subprocess\n"
        f"pid_file = pathlib.Path({pid_path!r})\n"
        f"rc_file = pathlib.Path({rc_path!r})\n"
        "if pid_file.is_file():\n"
        "    try:\n"
        "        existing = int(pid_file.read_text().strip())\n"
        "        os.kill(existing, 0)\n"
        "        print(existing)\n"
        "        raise SystemExit(0)\n"
        "    except (OSError, ValueError):\n"
        "        pass\n"
        "rc_file.unlink(missing_ok=True)\n"
        f"with open({log_path!r}, 'wb') as log:\n"
        f"    proc = subprocess.Popen(['bash', {script_path!r}], stdin=subprocess.DEVNULL, "
        "stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        "pid_file.write_text(f'{proc.pid}\\n')\n"
        "print(proc.pid)\n"
    )
    launch = (
        f"mkdir -p {shlex.quote(job_dir)} && "
        f"cat <<'__AUTOSPIRE_JOB_EOF__' > {shlex.quote(script_path)}\n{wrapped}__AUTOSPIRE_JOB_EOF__\n"
        f"chmod +x {shlex.quote(script_path)} && "
        f"python3 -c {shlex.quote(py_spawn)}"
    )
    started = ssh_exec(session, launch, timeout=60)
    pid = started.stdout.strip().splitlines()[-1]
    print(f"[colab-bench] Launched remote job {job_name} (pid={pid})", flush=True)

    offset = 0
    deadline = time.monotonic() + max_minutes * 60
    collected: list[str] = []
    while time.monotonic() < deadline:
        check_cmd = (
            f"rc=''; if [ -f {shlex.quote(rc_path)} ]; then rc=$(cat {shlex.quote(rc_path)}); fi; "
            f"alive=0; if kill -0 {shlex.quote(pid)} 2>/dev/null; then alive=1; fi; "
            f"size=$(wc -c < {shlex.quote(log_path)} 2>/dev/null || echo 0); "
            f"printf '__META__ alive=%s rc=%s size=%s\\n' \"$alive\" \"$rc\" \"$size\"; "
            f"if [ \"$size\" -gt {offset} ]; then head -c \"$size\" {shlex.quote(log_path)} | tail -c +{offset + 1}; fi"
        )
        try:
            proc = ssh_exec(session, check_cmd, timeout=45, check=False)
        except subprocess.TimeoutExpired:
            print(f"[colab-bench] Transient SSH timeout polling {job_name}; retrying...", flush=True)
            time.sleep(poll_interval)
            continue
        if proc.returncode != 0 or not proc.stdout.startswith("__META__ "):
            time.sleep(poll_interval)
            continue
        header, _, chunk = proc.stdout.partition("\n")
        meta = dict(item.split("=", 1) for item in header.removeprefix("__META__ ").split() if "=" in item)
        if chunk:
            print(chunk, end="", flush=True)
            collected.append(chunk)
        if "size" in meta and meta["size"].isdigit():
            offset = max(offset, int(meta["size"]))
        rc_str = meta.get("rc", "")
        if rc_str != "":
            return int(rc_str), "".join(collected)
        if meta.get("alive") == "0":
            # One final read in case rc file landed right after kill -0.
            final = ssh_exec(
                session,
                f"cat {shlex.quote(rc_path)} 2>/dev/null || echo 1",
                timeout=30,
                check=False,
            )
            return int((final.stdout.strip() or "1").splitlines()[-1]), "".join(collected)
        time.sleep(poll_interval)
    raise RuntimeError(f"Remote job {job_name} exceeded {max_minutes} minutes")


def ensure_drive_mounted(session: str, *, force_mount: bool = False) -> bool:
    check = ssh_exec(session, f"test -d {shlex.quote(REMOTE_DRIVE)}/MyDrive && echo OK || echo NO", timeout=30, check=False)
    if "OK" in check.stdout:
        print(f"[colab-bench] Google Drive already mounted at {REMOTE_DRIVE}", flush=True)
        return True
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not interactive and not force_mount:
        print(
            f"[colab-bench] Google Drive not mounted (non-TTY); skipping drivemount. "
            f"Run 'colab drivemount -s {session} {REMOTE_DRIVE}' in a terminal once to enable Drive cache.",
            flush=True,
        )
        return False
    print(f"[colab-bench] Mounting Google Drive at {REMOTE_DRIVE} (follow prompt if first-time auth)...", flush=True)
    try:
        # Inherit stdio so first-time DriveFS OAuth URL and Enter prompt remain visible to the user.
        proc = subprocess.run(
            ["colab", "drivemount", "-s", session, REMOTE_DRIVE],
            timeout=300 if interactive else 45,
        )
    except subprocess.TimeoutExpired:
        print("[colab-bench] Warning: drivemount timed out; continuing without Drive cache", flush=True)
        return False
    if proc.returncode != 0:
        print(f"[colab-bench] Warning: drivemount failed (rc={proc.returncode}); continuing without Drive cache", flush=True)
        return False
    verify = ssh_exec(session, f"test -d {shlex.quote(REMOTE_DRIVE)}/MyDrive && echo OK || echo NO", timeout=30, check=False)
    if "OK" in verify.stdout:
        print(f"[colab-bench] Google Drive mounted at {REMOTE_DRIVE}", flush=True)
        return True
    print("[colab-bench] Warning: Drive mount directory not visible; continuing without Drive cache", flush=True)
    return False


def build_source_tarball(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["COPYFILE_DISABLE"] = "1"
    subprocess.run(_tar_create_cmd(src, str(dest)), cwd=str(src), env=env, check=True)
    return dest


def _gdrive_retry(args: list[str], *, timeout: int = 120) -> str:
    last_err = ""
    for attempt in range(1, 4):
        proc = subprocess.run(["gdrive", *args], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return proc.stdout
        last_err = (proc.stdout + "\n" + proc.stderr).strip()[-400:]
        if attempt < 3:
            time.sleep(2 * attempt)
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {last_err}")


def _gdrive_ensure_folder(name: str, parent_id: str | None = None) -> str:
    search = ["readonly", "search", "--json", "--name-exact", name, "--type", "folder"]
    if parent_id is not None:
        search.extend(["--parent-id", parent_id])
    raw = _gdrive_retry(search)
    entries = json.loads(raw) if raw.strip() else []
    if isinstance(entries, dict):
        entries = entries.get("files", [])
    if entries:
        return str(entries[0]["id"])
    mkdir = ["mutate", "mkdir", "--json", name]
    if parent_id is not None:
        mkdir.extend(["--parent", parent_id])
    created = json.loads(_gdrive_retry(mkdir))
    return str(created["id"])


def sync_via_drive(session: str, src: Path, remote_dest: str) -> None:
    """Upload a clean source bundle to MyDrive/AutoSpire/bench/sync and extract on Colab."""
    tarball = OUT_DIR / "autospire-sync.tar.gz"
    build_source_tarball(src, tarball)
    print(f"[colab-bench] Uploading {tarball.stat().st_size / 1024:.0f} KiB bundle via gdrive...", flush=True)
    autospire_id = _gdrive_ensure_folder("AutoSpire")
    bench_id = _gdrive_ensure_folder("bench", autospire_id)
    sync_id = _gdrive_ensure_folder("sync", bench_id)
    search_raw = _gdrive_retry(
        ["readonly", "search", "--json", "--name-exact", tarball.name, "--parent-id", sync_id]
    )
    existing = json.loads(search_raw) if search_raw.strip() else []
    if isinstance(existing, dict):
        existing = existing.get("files", [])
    if existing:
        _gdrive_retry(["mutate", "update", str(existing[0]["id"]), str(tarball)], timeout=240)
    else:
        _gdrive_retry(["mutate", "upload", str(tarball), "--parent", sync_id], timeout=240)
    remote_tar = f"{DRIVE_BENCH_DIR}/sync/{tarball.name}"
    # Wait briefly for Drive FUSE to observe the updated upload, then extract over remote_dest.
    extract_cmd = (
        f"for i in $(seq 1 15); do [ -f {shlex.quote(remote_tar)} ] && break; sleep 1; done; "
        f"test -f {shlex.quote(remote_tar)} && mkdir -p {shlex.quote(remote_dest)} && "
        f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dest)}"
    )
    ssh_exec(session, extract_cmd, timeout=120)


def sync_via_ssh(session: str, src: Path, remote_dest: str) -> None:
    """Incrementally sync allowlisted local source paths to Colab over SSH ProxyCommand."""
    ssh_exec(session, f"mkdir -p {shlex.quote(remote_dest)}", timeout=45)
    t0 = time.perf_counter()
    if shutil.which("rsync"):
        force_next = False
        for attempt in range(1, 4):
            cmd = build_rsync_command(session, src, remote_dest, force=force_next)
            proc = subprocess.run(cmd, cwd=str(src), capture_output=True, text=True, timeout=240)
            if proc.returncode == 0:
                print(
                    f"[colab-bench] Synced {src.name} -> {remote_dest} via rsync in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                return
            if proc.returncode == 127 or "rsync: command not found" in proc.stderr:
                break
            err_tail = (proc.stderr or proc.stdout).strip()[-240:]
            if attempt < 3 and _is_transient_ssh_error(proc.returncode, proc.stderr):
                force_next = "429" in proc.stderr
                print(
                    f"[colab-bench] Transient rsync error (rc={proc.returncode}, attempt {attempt}/3): {err_tail}",
                    flush=True,
                )
                time.sleep(2 * attempt)
                continue
            print(
                f"[colab-bench] rsync failed (rc={proc.returncode}: {err_tail}), falling back to SSH tar stream",
                flush=True,
            )
            break

    # Fallback: stream compressed tar of allowlisted paths directly over SSH.
    env = os.environ.copy()
    env["COPYFILE_DISABLE"] = "1"
    tar_cmd = _tar_create_cmd(src, "-")
    remote_unpack = f"mkdir -p {shlex.quote(remote_dest)} && tar -xzf - -C {shlex.quote(remote_dest)}"
    last_err = ""
    for attempt in range(1, 4):
        ssh_cmd = [
            *build_ssh_base_args(session, force=attempt > 1),
            REMOTE_HOST,
            f"bash -lc {shlex.quote(remote_unpack)}",
        ]
        with subprocess.Popen(tar_cmd, cwd=str(src), env=env, stdout=subprocess.PIPE) as producer:
            assert producer.stdout is not None
            consumer = subprocess.run(ssh_cmd, stdin=producer.stdout, capture_output=True, text=True, timeout=240)
            producer.stdout.close()
            rc_tar = producer.wait()
            if rc_tar == 0 and consumer.returncode == 0:
                print(
                    f"[colab-bench] Synced {src.name} -> {remote_dest} via SSH tar in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                return
            last_err = f"tar={rc_tar}, ssh={consumer.returncode}: {consumer.stderr.strip()[-300:]}"
            if attempt < 3 and _is_transient_ssh_error(consumer.returncode, consumer.stderr):
                time.sleep(2 * attempt)
                continue
            break
    raise RuntimeError(f"SSH tar sync failed ({last_err})")


def sync_via_upload(session: str, src: Path, remote_dest: str) -> None:
    tarball = OUT_DIR / "autospire-upload.tar.gz"
    build_source_tarball(src, tarball)
    print(f"[colab-bench] Uploading {tarball.stat().st_size / 1024:.0f} KiB via colab upload...", flush=True)
    remote_tar = "/content/autospire-upload.tar.gz"
    for attempt in range(1, 5):
        proc = subprocess.run(
            ["colab", "upload", "-s", session, str(tarball), remote_tar],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0:
            break
        if attempt == 4:
            raise RuntimeError(f"colab upload failed: {(proc.stdout + proc.stderr)[-400:]}")
        time.sleep(2 * attempt)
    ssh_exec(
        session,
        f"mkdir -p {shlex.quote(remote_dest)} && tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dest)} && rm -f {shlex.quote(remote_tar)}",
        timeout=120,
    )


def sync_source(session: str, src: Path, remote_dest: str, *, mode: str) -> None:
    if mode == "ssh":
        sync_via_ssh(session, src, remote_dest)
    elif mode == "drive":
        sync_via_drive(session, src, remote_dest)
    elif mode == "upload":
        sync_via_upload(session, src, remote_dest)
    else:
        raise ValueError(f"Unknown sync mode: {mode}")


def download_remote_file(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        cmd = build_rsync_download_command(session, remote_path, local_path)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0:
            return True
    proc = subprocess.run(
        ["colab", "download", "-s", session, remote_path, str(local_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode == 0


def mirror_to_drive(session: str, remote_dir: str, run_id: str, *, job_log: str | None = None) -> None:
    dst = f"{DRIVE_BENCH_DIR}/{run_id}"
    copy_log = f"[ -f {shlex.quote(job_log)} ] && cp -f {shlex.quote(job_log)} {shlex.quote(dst)}/run.log; " if job_log else ""
    cmd = (
        f"mkdir -p {shlex.quote(dst)} && "
        f"for f in benchmark.json gpu-summary.json setup.json; do "
        f"  [ -f {shlex.quote(remote_dir)}/\"$f\" ] && cp -f {shlex.quote(remote_dir)}/\"$f\" {shlex.quote(dst)}/; "
        f"done; {copy_log}true"
    )
    ssh_exec(session, cmd, timeout=60, check=False)


def export_git_ref(ref: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        ["git", "archive", "--format=tar", ref],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
    ) as archiver:
        assert archiver.stdout is not None
        extractor = subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=archiver.stdout, check=True)
        archiver.stdout.close()
        if archiver.wait() != 0 or extractor.returncode != 0:
            raise RuntimeError(f"Failed to export git ref {ref!r}")


def format_run_summary(label: str, bench: dict[str, Any], gpu_summary: dict[str, Any] | None = None) -> str:
    env = bench.get("environment") or {}
    mem = bench.get("memory") or {}
    vis = bench.get("critic_visible")
    win = (gpu_summary or {}).get("window") or {}
    upd_gpu = (gpu_summary or {}).get("updates") or {}
    gib = 1024**3
    lines = [
        f"=== {label} ===",
        f"  GPU: {env.get('accelerator', 'unknown')} | rounds={bench.get('measured_rounds')} "
        f"(warmup={bench.get('warmup_rounds')}, drain={bench.get('drain_rounds')}) | "
        f"opening={str(bench.get('opening_sha256', ''))[:12]}",
        f"  Throughput: {bench['committed_policy_decisions_per_second']:.1f} dec/s "
        f"(update={bench['update_decisions_per_second']:.1f}/s, capture={bench['capture_decisions_per_second']:.1f}/s)",
        f"  Timing (sum): interval={bench['commit_interval_seconds']:.2f}s "
        f"capture={bench['capture_seconds']:.2f}s update={bench['update_seconds']:.2f}s "
        f"overlap={bench['capture_update_overlap_seconds']:.2f}s",
    ]
    if "mean_group_lag" in bench:
        lines.append(
            f"  Streaming: mean_lag={bench['mean_group_lag']:.2f} max_lag={bench['max_group_lag']} "
            f"vtrace_eps={bench.get('vtrace_episodes', 0)}"
        )
    if isinstance(vis, dict):
        lines.append(
            f"  VisibleRound: reused_rows={vis.get('reused_rows', 0)} "
            f"max_stored={vis.get('max_stored_rows', 0)} rounds_with_reuse={vis.get('rounds_with_reuse', 0)}"
        )
    if win:
        gpu_part = f"window_gpu={win.get('utilization.gpu'):.1f}%" if win.get("utilization.gpu") is not None else "window_gpu=n/a"
        upd_part = f" update_gpu={upd_gpu.get('utilization.gpu'):.1f}%" if upd_gpu.get("utilization.gpu") is not None else ""
        pwr_part = f" power={win.get('power.draw'):.1f}W" if win.get("power.draw") is not None else ""
        vram_part = f" vram={win.get('memory.used'):.0f}MiB" if win.get("memory.used") is not None else ""
        lines.append(f"  Telemetry: {gpu_part}{upd_part}{pwr_part}{vram_part}")
    lines.append(
        f"  Memory: peak_vram_alloc={mem.get('round_peak_active_bytes', 0) / gib:.2f}GiB "
        f"peak_rss={bench.get('process_peak_rss_bytes', 0) / gib:.2f}GiB"
    )
    return "\n".join(lines)


def format_ab_summary(
    base_label: str,
    base_bench: dict[str, Any],
    cand_label: str,
    cand_bench: dict[str, Any],
    base_gpu: dict[str, Any] | None = None,
    cand_gpu: dict[str, Any] | None = None,
) -> str:
    if base_bench.get("opening_sha256") != cand_bench.get("opening_sha256"):
        raise ValueError(
            f"A/B opening mismatch: base={base_bench.get('opening_sha256')} != cand={cand_bench.get('opening_sha256')}"
        )

    def pct(old: float, new: float) -> str:
        return f"{((new - old) / old) * 100:+.1f}%" if old else "n/a"

    rows = [
        ("dec/s (committed)", base_bench["committed_policy_decisions_per_second"], cand_bench["committed_policy_decisions_per_second"]),
        ("dec/s (update)", base_bench["update_decisions_per_second"], cand_bench["update_decisions_per_second"]),
        ("dec/s (capture)", base_bench["capture_decisions_per_second"], cand_bench["capture_decisions_per_second"]),
        ("interval_s (sum)", base_bench["commit_interval_seconds"], cand_bench["commit_interval_seconds"]),
        ("update_s (sum)", base_bench["update_seconds"], cand_bench["update_seconds"]),
        ("capture_s (sum)", base_bench["capture_seconds"], cand_bench["capture_seconds"]),
        ("overlap_s (sum)", base_bench["capture_update_overlap_seconds"], cand_bench["capture_update_overlap_seconds"]),
    ]
    b_gpu = ((base_gpu or {}).get("window") or {}).get("utilization.gpu")
    c_gpu = ((cand_gpu or {}).get("window") or {}).get("utilization.gpu")
    if b_gpu is not None and c_gpu is not None:
        rows.append(("gpu_util % (window)", float(b_gpu), float(c_gpu)))

    lines = [
        f"=== A/B Comparison ({base_label} -> {cand_label}) | opening={str(cand_bench['opening_sha256'])[:12]} ===",
        f"  {'Metric':<22} {'Base':>10} {'Cand':>10} {'Delta':>9}",
    ]
    for name, b_val, c_val in rows:
        lines.append(f"  {name:<22} {b_val:>10.2f} {c_val:>10.2f} {pct(b_val, c_val):>9}")
    return "\n".join(lines)


def prepare_remote(session: str, *, with_dev: bool, use_drive_cache: bool, run_id: str) -> None:
    flags = ["cuda"]
    if with_dev:
        flags.append("--with-dev")
    if use_drive_cache:
        flags.extend(["--cache-dir", DRIVE_CACHE_DIR])
    else:
        flags.append("--no-cache")
    script = (
        f"cd {shlex.quote(REMOTE_ROOT)}\n"
        f"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
        f"bash scripts/prepare_colab.sh {shlex.join(flags)}\n"
    )
    rc, _ = run_detached_remote(session, f"{run_id}-prepare", script, poll_interval=4, max_minutes=20)
    if rc != 0:
        raise RuntimeError(f"prepare_colab.sh failed on {session} (rc={rc})")


def run_remote_pytest(session: str, *, targets: tuple[str, ...], extra_args: str, run_id: str) -> None:
    cmd = ["uv", "run", "--no-sync", "python", "-m", "pytest", "-q", *targets]
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    script = (
        f"cd {shlex.quote(REMOTE_ROOT)}\n"
        "source .local/runtime/colab-env.sh\n"
        f"AUTOSPIRE_DEVICE=cuda {shlex.join(cmd)}\n"
    )
    rc, _ = run_detached_remote(session, f"{run_id}-pytest", script, poll_interval=3, max_minutes=20)
    if rc != 0:
        raise RuntimeError(f"Remote CUDA pytest failed (rc={rc})")


def run_remote_bench(
    session: str,
    *,
    run_id: str,
    tag: str,
    spec: BenchSpec,
    local_out_dir: Path,
    use_drive: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    remote_out = f"{REMOTE_RUNS}/{run_id}-{tag}"
    bench_cmd = build_bench_command(remote_out, spec)
    script = (
        f"cd {shlex.quote(REMOTE_ROOT)}\n"
        "source .local/runtime/colab-env.sh\n"
        f"rm -rf {shlex.quote(remote_out)}\n"
        "export AUTOSPIRE_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"{shlex.join(bench_cmd)}\n"
    )
    rc, log_text = run_detached_remote(session, f"{run_id}-{tag}", script, poll_interval=5, max_minutes=120)
    local_out_dir.mkdir(parents=True, exist_ok=True)
    (local_out_dir / f"{tag}.log").write_text(log_text, encoding="utf-8")
    if rc != 0:
        raise RuntimeError(f"Remote benchmark {tag} failed (rc={rc}); log saved to {local_out_dir / f'{tag}.log'}")

    bench_local = local_out_dir / f"{tag}-benchmark.json"
    gpu_local = local_out_dir / f"{tag}-gpu-summary.json"
    setup_local = local_out_dir / f"{tag}-setup.json"
    if not download_remote_file(session, f"{remote_out}/benchmark.json", bench_local):
        raise RuntimeError(f"Failed to download {remote_out}/benchmark.json")
    has_gpu = download_remote_file(session, f"{remote_out}/gpu-summary.json", gpu_local)
    download_remote_file(session, f"{remote_out}/setup.json", setup_local)

    if use_drive:
        mirror_to_drive(session, remote_out, f"{run_id}-{tag}", job_log=f"/content/bench-jobs/{run_id}-{tag}/run.log")

    bench_data = json.loads(bench_local.read_text(encoding="utf-8"))
    if setup_local.is_file() and "environment" not in bench_data:
        bench_data["environment"] = json.loads(setup_local.read_text(encoding="utf-8")).get("environment")
    gpu_data = json.loads(gpu_local.read_text(encoding="utf-8")) if has_gpu and gpu_local.is_file() else None
    return bench_data, gpu_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gpu", nargs="?", default="L4", help="GPU type: L4, A100, H100, G4, T4 (default: L4)")
    parser.add_argument(
        "--suite", choices=("smoke", "medium", "ab", "pytest", "custom"), default="smoke",
        help="Test/benchmark preset to run (default: smoke)",
    )
    parser.add_argument("--session", default="", help="Session name to reuse or create")
    parser.add_argument("--keep", action="store_true", help="Keep a newly created session running after exit")
    parser.add_argument("--stop", action="store_true", help="Stop even an existing reused session on exit")
    parser.add_argument("--sync", choices=("ssh", "drive", "upload", "none"), default="ssh", help="Source sync transport")
    parser.add_argument("--no-drive", action="store_true", help="Skip colab drivemount and Drive cache/mirror")
    parser.add_argument("--mount-drive", action="store_true", help="Attempt colab drivemount even without an interactive TTY")
    parser.add_argument("--skip-prepare", action="store_true", help="Skip prepare_colab.sh on an already prepared session")
    parser.add_argument("--no-pytest", action="store_true", help="Skip CUDA pytest in smoke suite")
    parser.add_argument("--pytest-args", default="", help="Extra arguments passed to pytest")
    parser.add_argument("--base-ref", default="origin/main", help="Git ref for --suite ab baseline (default: origin/main)")
    parser.add_argument("--cmd", default="", help="Custom remote bash command for --suite custom")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--training", default=DEFAULT_TRAINING)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--schedule", choices=("round", "streaming"), default="streaming")
    parser.add_argument("--lag", type=int, default=4)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--objective", choices=("ppo", "cispo"), default="cispo")
    parser.add_argument("--rounds", type=int, default=0, help="Override round count (default: 10 smoke/ab, 50 medium)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--drain", type=int, default=1)
    parser.add_argument("--diagnostics", action="store_true", help="Enable bench_gpu.py --diagnostics instrumentation")
    parser.add_argument("--max-retries", type=int, default=10, help="Max GPU allocation retries (default: 10)")
    parser.add_argument("--retry-wait", type=int, default=30, help="Initial allocation backoff seconds (default: 30)")
    parser.add_argument("--max-wait", type=int, default=180, help="Max allocation backoff seconds (default: 180)")
    parser.add_argument("--start-timeout", type=int, default=120, help="Per-attempt colab new timeout (default: 120)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.suite == "custom" and not args.cmd:
        parser.error("--suite custom requires --cmd")
    if args.sync == "drive" and args.no_drive:
        parser.error("--sync drive cannot be combined with --no-drive")

    gpu = args.gpu.upper()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{gpu.lower()}-{args.suite}-{stamp}"
    local_out_dir = OUT_DIR / run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)

    rounds = args.rounds or (50 if args.suite == "medium" else 10)
    spec = BenchSpec(
        model=args.model,
        training=args.training,
        seed=args.seed,
        schedule=args.schedule,
        lag=args.lag,
        groups=args.groups,
        concurrency=args.concurrency,
        batch=args.batch,
        microbatch=None if args.schedule == "round" or args.microbatch <= 0 else args.microbatch,
        objective=args.objective,
        rounds=rounds,
        warmup=args.warmup,
        drain=args.drain,
        fixed_openings=True,
        diagnostics=args.diagnostics,
    )

    session, created_new = acquire_session(
        gpu,
        session_name=args.session,
        max_retries=args.max_retries,
        retry_wait=args.retry_wait,
        max_wait=args.max_wait,
        start_timeout=args.start_timeout,
    )
    should_stop = args.stop or (created_new and not args.keep)

    try:
        use_drive = False if args.no_drive else ensure_drive_mounted(session, force_mount=args.mount_drive)
        needs_dev = args.suite == "pytest" or (args.suite == "smoke" and not args.no_pytest)

        if args.suite == "ab":
            with tempfile.TemporaryDirectory(prefix="autospire-ab-base-") as tmp:
                base_dir = Path(tmp)
                print(f"[colab-bench] Exporting baseline {args.base_ref}...", flush=True)
                export_git_ref(args.base_ref, base_dir)
                sync_source(session, base_dir, REMOTE_ROOT, mode="ssh" if args.sync == "none" else args.sync)
                prepare_remote(session, with_dev=False, use_drive_cache=use_drive, run_id=f"{run_id}-base")
                base_bench, base_gpu = run_remote_bench(
                    session, run_id=run_id, tag="base", spec=spec, local_out_dir=local_out_dir, use_drive=use_drive,
                )
            sync_source(session, REPO, REMOTE_ROOT, mode="ssh" if args.sync == "none" else args.sync)
            prepare_remote(session, with_dev=False, use_drive_cache=use_drive, run_id=f"{run_id}-cand")
            cand_bench, cand_gpu = run_remote_bench(
                session, run_id=run_id, tag="cand", spec=spec, local_out_dir=local_out_dir, use_drive=use_drive,
            )
            print("\n" + format_run_summary(f"BASE ({args.base_ref})", base_bench, base_gpu), flush=True)
            print("\n" + format_run_summary("CAND (working tree)", cand_bench, cand_gpu), flush=True)
            report = format_ab_summary(args.base_ref, base_bench, "HEAD", cand_bench, base_gpu, cand_gpu)
            print("\n" + report, flush=True)
            (local_out_dir / "ab-summary.txt").write_text(report + "\n", encoding="utf-8")
        else:
            if args.sync != "none":
                sync_source(session, REPO, REMOTE_ROOT, mode=args.sync)
            if not args.skip_prepare:
                prepare_remote(session, with_dev=needs_dev, use_drive_cache=use_drive, run_id=run_id)
            if args.suite == "pytest":
                run_remote_pytest(session, targets=DEFAULT_CUDA_PYTEST_TARGETS, extra_args=args.pytest_args, run_id=run_id)
            elif args.suite == "custom":
                script = (
                    f"cd {shlex.quote(REMOTE_ROOT)}\n"
                    "source .local/runtime/colab-env.sh\n"
                    f"{args.cmd}\n"
                )
                rc, log_text = run_detached_remote(session, f"{run_id}-custom", script)
                (local_out_dir / "custom.log").write_text(log_text, encoding="utf-8")
                if rc != 0:
                    raise RuntimeError(f"Custom command failed (rc={rc})")
            else:
                if args.suite == "smoke" and not args.no_pytest:
                    run_remote_pytest(
                        session, targets=DEFAULT_CUDA_PYTEST_TARGETS, extra_args=args.pytest_args, run_id=run_id,
                    )
                bench_data, gpu_data = run_remote_bench(
                    session, run_id=run_id, tag=args.suite, spec=spec, local_out_dir=local_out_dir, use_drive=use_drive,
                )
                print("\n" + format_run_summary(run_id, bench_data, gpu_data), flush=True)

        print(f"\n[colab-bench] Local outputs: {local_out_dir}", flush=True)
        if not should_stop:
            print(
                f"[colab-bench] Session {session!r} kept alive. Reuse with:\n"
                f"  python3 scripts/colab_bench.py {gpu} --session {session} --suite {args.suite} --keep\n"
                f"  colab stop -s {session}",
                flush=True,
            )
    finally:
        if should_stop:
            print(f"[colab-bench] Stopping session {session}...", flush=True)
            subprocess.run(["colab", "stop", "-s", session], check=False, timeout=60)
            subprocess.run(["colab", "usage"], check=False, timeout=30)


if __name__ == "__main__":
    main()
