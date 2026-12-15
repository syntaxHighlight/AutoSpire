"""Minimal local Colab CLI runner with GPU oversubscription retry and Drive cache.

Uses only Python stdlib + native `colab` CLI (`new`, `sessions`, `drivemount`,
`exec --timeout 0`, `stop`, `usage`). Zero SSH tunnels, rsync, or polling loops.
Code syncs directly on the Colab VM via `git fetch` from the public GitHub repo.

Examples:
    python3 scripts/colab.py smoke
    python3 scripts/colab.py smoke -s autospire-l4 --keep
    python3 scripts/colab.py medium -s autospire-l4 --stop
    python3 scripts/colab.py ab --base 88717486 -s autospire-l4 --keep
    python3 scripts/colab.py pytest -s autospire-l4 --keep
    python3 scripts/colab.py exec -s autospire-l4 --cmd "uv run --no-sync autospire model-info"
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/syntaxHighlight/AutoSpire.git"
DEFAULT_TRAINING = "configs/training/rloo-l4-50.yaml"
DEFAULT_PYTEST_TARGETS = (
    "tests/kernels/",
    "tests/autospire/test_frozen_weights.py",
    "tests/autospire/test_rloo.py",
    "tests/autospire/test_visible_round.py",
    "tests/autospire/test_cuda_graph.py",
    "tests/autospire/test_native_rollout.py",
    "tests/autospire/test_native_ext.py",
    "tests/autospire/test_static_packing.py",
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_active_sessions(output: str) -> set[str]:
    sessions: set[str] = set()
    for raw in _ANSI_RE.sub("", output).splitlines():
        line = raw.strip()
        if line.startswith("[") and "]" in line:
            name = line[1 : line.index("]")].strip()
            if name and name.lower() not in {"colab", "?"}:
                sessions.add(name)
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
    session: str,
    max_retries: int,
    retry_wait: int,
    max_wait: int,
    start_timeout: int,
) -> tuple[str, bool]:
    """Reuse an active session or allocate a new GPU VM with exponential backoff."""
    if session and session in list_active_sessions():
        print(f"[colab] Reusing active session: {session}", flush=True)
        return session, False

    wait = retry_wait
    for attempt in range(1, max_retries + 1):
        name = session or f"autospire-{gpu.lower()}-{time.strftime('%H%M%S')}"
        print(f"[colab] [{attempt}/{max_retries}] Requesting {gpu} session {name}...", flush=True)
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
            tail = " | ".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:])
            print(f"[colab] Allocation failed (rc={proc.returncode}): {tail}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[colab] Allocation timed out after {start_timeout}s", flush=True)
            subprocess.run(["colab", "stop", "-s", name], check=False, capture_output=True, timeout=30)

        if attempt < max_retries:
            print(f"[colab] Backing off {wait}s before retry {attempt + 1}/{max_retries}...", flush=True)
            time.sleep(wait)
            wait = min(max_wait, int(wait * 1.5))
    raise RuntimeError(f"Failed to acquire {gpu} after {max_retries} attempts")


def mount_drive(session: str) -> None:
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    print(f"[colab] Mounting Google Drive on {session}...", flush=True)
    try:
        proc = subprocess.run(["colab", "drivemount", "-s", session, "/content/drive"], timeout=300 if interactive else 120)
        if proc.returncode != 0:
            print(f"[colab] Warning: drivemount exited {proc.returncode}; continuing without Drive", flush=True)
    except subprocess.TimeoutExpired:
        print("[colab] Warning: drivemount timed out; continuing without Drive", flush=True)


def warn_if_local_ahead(ref: str) -> None:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(REPO), capture_output=True, text=True)
    ahead = subprocess.run(["git", "rev-list", "--count", f"origin/{ref}..HEAD"], cwd=str(REPO), capture_output=True, text=True)
    notes: list[str] = []
    if dirty.returncode == 0 and dirty.stdout.strip():
        notes.append("uncommitted changes")
    if ahead.returncode == 0 and ahead.stdout.strip().isdigit() and int(ahead.stdout.strip()) > 0:
        notes.append(f"{ahead.stdout.strip()} unpushed commit(s)")
    if notes:
        print(f"[colab] Note: local workspace has {', '.join(notes)}; Colab will checkout GitHub {ref!r}.", flush=True)


def build_remote_script(args: argparse.Namespace) -> str:
    """Render the self-contained remote Python payload executed by `colab exec --timeout 0`."""
    run_id = f"{args.gpu.lower()}-{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    if args.tag:
        run_id += f"-{args.tag}"
    rounds = args.rounds or (50 if args.mode == "medium" else 10)
    # Always share the single Drive `.venv` cache key (`--with-dev`) across all modes.
    needs_dev = True
    pytest_cmd = "uv run --no-sync python -m pytest -q " + " ".join(DEFAULT_PYTEST_TARGETS)
    if args.pytest_args:
        pytest_cmd += f" {args.pytest_args}"

    bench_flags = [
        "online", "{out_dir}",
        "--training", args.training,
        "--rounds", str(rounds),
        "--fixed-openings",
        "--gpu-telemetry",
    ]
    if args.model:
        bench_flags.extend(["--model", args.model])
    if args.seed is not None:
        bench_flags.extend(["--seed", str(args.seed)])
    if args.diagnostics:
        bench_flags.append("--diagnostics")
    if args.extra_bench_args:
        bench_flags.extend(shlex.split(args.extra_bench_args))

    cfg = {
        "repo_url": args.repo_url,
        "ref": args.ref,
        "base_ref": getattr(args, "base", ""),
        "mode": args.mode,
        "run_id": run_id,
        "needs_dev": needs_dev,
        "skip_prepare": args.skip_prepare,
        "no_drive": args.no_drive,
        "no_pytest": args.no_pytest,
        "pytest_cmd": pytest_cmd,
        "bench_flags": bench_flags,
        "custom_cmd": getattr(args, "cmd", ""),
    }
    return f"""import os, shlex, shutil, subprocess, sys
from pathlib import Path

CFG = {cfg!r}
REPO = Path("/content/autospire")
DRIVE = Path("/content/drive/MyDrive/AutoSpire")
USE_DRIVE = (not CFG["no_drive"]) and Path("/content/drive/MyDrive").is_dir()
CACHE_DIR = DRIVE / "colab-cache"
ARCHIVE_DIR = DRIVE / "bench"


def sh(cmd: str, *, cwd: Path = REPO, check: bool = True) -> int:
    proc = subprocess.Popen(
        ["bash", "-lc", cmd], cwd=str(cwd),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if check and rc != 0:
        raise SystemExit(rc)
    return rc


def git_sync(ref: str) -> str:
    if not (REPO / ".git").is_dir():
        REPO.mkdir(parents=True, exist_ok=True)
        sh(f"git init -q && git remote add origin {{shlex.quote(CFG['repo_url'])}}")
    else:
        sh(f"git remote set-url origin {{shlex.quote(CFG['repo_url'])}}")
    if sh(f"git fetch --depth 1 origin {{shlex.quote(ref)}}", check=False) == 0:
        sh("git checkout --force FETCH_HEAD")
    else:
        sh("git fetch --unshallow origin" if (REPO / ".git/shallow").is_file() else "git fetch --prune origin")
        sh(f"git checkout --force {{shlex.quote(ref)}}")
    info = subprocess.check_output(["git", "log", "-1", "--pretty=format:%h %s"], cwd=str(REPO), text=True).strip()
    print(f"[remote] Checked out {{ref}} -> {{info}}", flush=True)
    return info


def prepare(*, with_dev: bool) -> None:
    if CFG["skip_prepare"]:
        return
    flags = ["cuda"]
    if with_dev:
        flags.append("--with-dev")
    if USE_DRIVE:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        flags.extend(["--cache-dir", str(CACHE_DIR)])
    else:
        flags.append("--no-cache")
    sh("bash scripts/prepare_colab.sh " + shlex.join(flags))


def run_bench(out_dir: Path, *, label: str, archive_dir: Path | None) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    args = [str(out_dir) if tok == "{{out_dir}}" else tok for tok in CFG["bench_flags"]]
    args.extend(["--label", label])
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        args.extend(["--archive", str(archive_dir)])
    sh(
        "source .local/runtime/colab-env.sh && "
        "export AUTOSPIRE_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && "
        "uv run --no-sync autospire bench " + shlex.join(args)
    )


mode = CFG["mode"]
if mode == "ab":
    ab_root = Path("/content/runs") / CFG["run_id"]
    base_dir, cand_dir = ab_root / "base", ab_root / "cand"
    ab_archive = (ARCHIVE_DIR / CFG["run_id"]) if USE_DRIVE else None
    base_info = git_sync(CFG["base_ref"])
    prepare(with_dev=False)
    run_bench(base_dir, label=f"BASE ({{base_info}})", archive_dir=ab_archive)
    cand_info = git_sync(CFG["ref"])
    prepare(with_dev=False)
    run_bench(cand_dir, label=f"CAND ({{cand_info}})", archive_dir=ab_archive)
    report = subprocess.check_output(
        [
            "bash", "-lc",
            "source .local/runtime/colab-env.sh && uv run --no-sync autospire bench summarize-ab "
            + shlex.join([str(base_dir), str(cand_dir), "--base-label", base_info, "--cand-label", cand_info]),
        ],
        cwd=str(REPO), text=True,
    )
    print("\\n" + report, flush=True)
    if ab_archive is not None:
        (ab_archive / "ab-summary.txt").write_text(report, encoding="utf-8")
else:
    info = git_sync(CFG["ref"])
    prepare(with_dev=CFG["needs_dev"])
    if mode in ("pytest", "smoke") and not CFG["no_pytest"]:
        sh("source .local/runtime/colab-env.sh && AUTOSPIRE_DEVICE=cuda " + CFG["pytest_cmd"])
    if mode in ("smoke", "medium"):
        run_bench(
            Path("/content/runs") / CFG["run_id"],
            label=f"{{CFG['run_id']}} ({{info.split()[0]}})",
            archive_dir=ARCHIVE_DIR if USE_DRIVE else None,
        )
    elif mode == "exec":
        sh("source .local/runtime/colab-env.sh && export AUTOSPIRE_DEVICE=cuda && " + CFG["custom_cmd"])
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("smoke", "medium", "ab", "pytest", "exec"), help="Run preset")
    parser.add_argument("--gpu", default="L4", help="GPU type (default: L4)")
    parser.add_argument("-s", "--session", default="", help="Session name to reuse or create")
    parser.add_argument("--keep", action="store_true", help="Keep a newly created session running after exit")
    parser.add_argument("--stop", action="store_true", help="Stop even an existing reused session on exit")
    parser.add_argument("--ref", default="main", help="Git branch/tag/SHA to checkout (default: main)")
    parser.add_argument("--base", default="", help="Baseline git ref for `ab` mode")
    parser.add_argument("--repo-url", default=REPO_URL, help=f"Git repo URL (default: {REPO_URL})")
    parser.add_argument("--model", default="", help="Optional model YAML override")
    parser.add_argument("--training", default=DEFAULT_TRAINING, help=f"Training YAML (default: {DEFAULT_TRAINING})")
    parser.add_argument("--rounds", type=int, default=0, help="Override rounds (default: 10 smoke/ab, 50 medium)")
    parser.add_argument("--seed", type=int, default=None, help="Override trainingSeed from YAML")
    parser.add_argument("--diagnostics", action="store_true", help="Enable bench --diagnostics instrumentation")
    parser.add_argument("--extra-bench-args", default="", help="Extra flags forwarded to `autospire bench`")
    parser.add_argument("--tag", default="", help="Optional suffix for run ID")
    parser.add_argument("--no-drive", action="store_true", help="Disable Drive mount, cache, and result archiving")
    parser.add_argument("--mount-drive", action="store_true", help="Run drivemount even when reusing an existing session")
    parser.add_argument("--skip-prepare", action="store_true", help="Skip prepare_colab.sh on an already prepared session")
    parser.add_argument("--no-pytest", action="store_true", help="Skip CUDA pytest in smoke mode")
    parser.add_argument("--pytest-args", default="", help="Extra flags forwarded to pytest")
    parser.add_argument("--cmd", default="", help="Remote bash command for `exec` mode")
    parser.add_argument("--max-retries", type=int, default=15, help="Max GPU allocation retries (default: 15)")
    parser.add_argument("--retry-wait", type=int, default=30, help="Initial allocation backoff seconds (default: 30)")
    parser.add_argument("--max-wait", type=int, default=180, help="Max allocation backoff seconds (default: 180)")
    parser.add_argument("--start-timeout", type=int, default=120, help="Per-attempt `colab new` timeout (default: 120)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "exec" and not args.cmd:
        parser.error("`exec` mode requires --cmd")
    if args.mode == "ab" and not args.base:
        parser.error("`ab` mode requires --base <git-ref>")

    warn_if_local_ahead(args.ref)
    session, created_new = acquire_session(
        args.gpu.upper(),
        session=args.session,
        max_retries=args.max_retries,
        retry_wait=args.retry_wait,
        max_wait=args.max_wait,
        start_timeout=args.start_timeout,
    )
    should_stop = args.stop or (created_new and not args.keep)

    payload = build_remote_script(args)
    try:
        if not args.no_drive and (created_new or args.mount_drive):
            mount_drive(session)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(payload)
            script_path = Path(tf.name)
        try:
            proc = subprocess.run(["colab", "exec", "-s", session, "--timeout", "0", "-f", str(script_path)])
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
        finally:
            script_path.unlink(missing_ok=True)
        if not should_stop:
            print(f"\n[colab] Session {session!r} kept alive. Stop when done: colab stop -s {session}", flush=True)
    finally:
        if should_stop:
            print(f"[colab] Stopping session {session}...", flush=True)
            subprocess.run(["colab", "stop", "-s", session], check=False, timeout=60)
            subprocess.run(["colab", "usage"], check=False, timeout=30)


if __name__ == "__main__":
    main()
