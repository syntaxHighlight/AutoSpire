"""Hang-proof Colab GPU benchmark runner with multi-round allocation retry/backoff and guaranteed cleanup.

Usage:
    python3 scripts/colab_bench.py A100 --max-retries 20 --retry-wait 60
    python3 scripts/colab_bench.py G4 --max-retries 20 --retry-wait 45
    python3 scripts/colab_bench.py L4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REMOTE_RUNNER = REPO / "scripts" / "colab_bench_remote.py"
OUT_DIR = REPO / ".local" / "colab" / "bench"


def run_retry(cmd: list[str], *, timeout: int = 45, retries: int = 4) -> str:
    last_err = ""
    for _ in range(1, retries + 1):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            combined = p.stdout + "\n" + p.stderr
            if "Connection was lost" in combined or p.returncode != 0:
                last_err = combined[-400:]
                time.sleep(2)
                continue
            return p.stdout
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
            time.sleep(2)
    raise RuntimeError(f"Command failed after {retries} retries: {' '.join(cmd)} | {last_err}")


def exec_py(session: str, code: str, *, timeout: int = 45) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tf_path = tf.name
    try:
        return run_retry(["colab", "exec", "-s", session, "--timeout", str(timeout - 5), "-f", tf_path], timeout=timeout)
    finally:
        Path(tf_path).unlink(missing_ok=True)


def rebuild_tarball() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tarball = OUT_DIR / "autospire-bench.tar.gz"
    env = os.environ.copy()
    env["COPYFILE_DISABLE"] = "1"
    subprocess.run(
        [
            "tar",
            "--exclude=vendor/spire-sim/target",
            "--exclude=__pycache__",
            "--exclude=.pytest_cache",
            "--exclude=._*",
            "-czf",
            str(tarball),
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
        ],
        cwd=str(REPO),
        env=env,
        check=True,
    )
    return tarball


def acquire_session(gpu: str, *, max_retries: int, retry_wait: int, max_wait: int, start_timeout: int) -> str:
    gpu_lc = gpu.lower()
    wait = retry_wait
    for attempt in range(1, max_retries + 1):
        session = f"bench-{gpu_lc}-{time.strftime('%H%M%S')}"
        print(f"[colab-bench] [{attempt}/{max_retries}] Requesting {gpu} session {session}...", flush=True)
        try:
            p = subprocess.run(
                ["colab", "start", "-s", session, "--gpu", gpu],
                capture_output=True,
                text=True,
                timeout=start_timeout,
            )
            if p.returncode == 0:
                print(p.stdout.strip(), flush=True)
                return session
            msg = (p.stdout + "\n" + p.stderr).strip().splitlines()[-3:]
            print(f"[colab-bench] Allocation failed (rc={p.returncode}): {' | '.join(msg)}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[colab-bench] Allocation timed out after {start_timeout}s", flush=True)
            subprocess.run(["colab", "stop", "-s", session], check=False, capture_output=True, timeout=30)

        if attempt < max_retries:
            print(f"[colab-bench] Backing off {wait}s before retry {attempt + 1}/{max_retries}...", flush=True)
            time.sleep(wait)
            wait = min(max_wait, int(wait * 1.5))
    raise RuntimeError(f"Failed to acquire {gpu} after {max_retries} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU benchmark supervisor with retry/backoff")
    parser.add_argument("gpu", help="GPU type: L4, A100, G4, H100")
    parser.add_argument("--existing-session", default="", help="Reuse an already running Colab session")
    parser.add_argument("--skip-prepare", action="store_true", help="Skip tarball upload & prepare_colab.sh")
    parser.add_argument("--max-retries", type=int, default=15, help="Max GPU allocation attempts (default: 15)")
    parser.add_argument("--retry-wait", type=int, default=45, help="Initial backoff seconds (default: 45)")
    parser.add_argument("--max-wait", type=int, default=300, help="Max backoff seconds (default: 300)")
    parser.add_argument("--start-timeout", type=int, default=120, help="Per-attempt colab start timeout (default: 120)")
    args = parser.parse_args()

    gpu = args.gpu.upper()
    gpu_lc = gpu.lower()
    session = args.existing_session
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    if not args.skip_prepare:
        tarball = rebuild_tarball()
        print(f"[colab-bench] Built fresh tarball: {tarball} ({tarball.stat().st_size / 1024:.0f} KiB)", flush=True)

    if not session:
        session = acquire_session(
            gpu,
            max_retries=args.max_retries,
            retry_wait=args.retry_wait,
            max_wait=args.max_wait,
            start_timeout=args.start_timeout,
        )

    try:
        if not args.skip_prepare:
            print("[colab-bench] Uploading tarball...", flush=True)
            run_retry(
                ["colab", "upload", "-s", session, str(OUT_DIR / "autospire-bench.tar.gz"), "/content/autospire-bench.tar.gz"],
                timeout=90,
            )
        print("[colab-bench] Uploading remote runner...", flush=True)
        run_retry(
            ["colab", "upload", "-s", session, str(REMOTE_RUNNER), "/content/colab_bench_remote.py"],
            timeout=60,
        )

        print(f"[colab-bench] Launching detached remote runner on {session} (skip_prepare={args.skip_prepare})...", flush=True)
        out = exec_py(
            session,
            f"""import os, pathlib, subprocess
pathlib.Path("/content/sim003-results.json").unlink(missing_ok=True)
env = os.environ.copy()
env["SIM003_GPU"] = {gpu!r}
env["SIM003_SKIP_PREPARE"] = {"1" if args.skip_prepare else "0"!r}
env["PYTHONUNBUFFERED"] = "1"
log = open("/content/sim003.log", "wb")
proc = subprocess.Popen(
    ["python3", "/content/colab_bench_remote.py"],
    stdout=log, stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL, start_new_session=True, env=env,
)
pathlib.Path("/content/sim003.pid").write_text(str(proc.pid))
print("STARTED_PID:", proc.pid)
""",
        )
        print(out.strip(), flush=True)

        for poll in range(1, 90):
            time.sleep(20)
            try:
                status = exec_py(
                    session,
                    """import os, pathlib
pid = int(pathlib.Path("/content/sim003.pid").read_text().strip())
try:
    os.kill(pid, 0)
    alive = True
except ProcessLookupError:
    alive = False
done = pathlib.Path("/content/sim003-results.json").is_file()
log_p = pathlib.Path("/content/sim003.log")
lines = log_p.read_text(errors="replace").splitlines() if log_p.is_file() else []
last = next((l for l in reversed(lines) if l.strip()), "")
print(f"STATUS alive={alive} done={done} lines={len(lines)}")
print("LAST:", last[:200])
""",
                    timeout=35,
                )
            except RuntimeError as exc:
                print(f"[poll {poll}] transient error: {exc}", flush=True)
                continue
            print(f"[poll {poll}] " + " | ".join(line.strip() for line in status.splitlines() if line.strip()), flush=True)
            if "alive=False" in status or "done=True" in status:
                break

        log_dst = OUT_DIR / f"bench-{gpu_lc}-{stamp}.log"
        json_dst = OUT_DIR / f"bench-{gpu_lc}-{stamp}.json"
        run_retry(["colab", "download", "-s", session, "/content/sim003.log", str(log_dst)], timeout=60, retries=2)
        run_retry(["colab", "download", "-s", session, "/content/sim003-results.json", str(json_dst)], timeout=60, retries=2)
        print(f"[colab-bench] Saved results: {json_dst} and {log_dst}", flush=True)
    finally:
        print(f"[colab-bench] Stopping session {session}...", flush=True)
        subprocess.run(["colab", "stop", "-s", session], check=False, timeout=60)
        subprocess.run(["colab", "usage"], check=False, timeout=30)


if __name__ == "__main__":
    main()
