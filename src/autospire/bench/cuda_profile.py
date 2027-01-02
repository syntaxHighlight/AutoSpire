"""Subprocess driver for NVIDIA Nsight Systems (nsys) and Nsight Compute (ncu) captures.

Always disables online dashboard and remote storage uploads so profiling runs stay local.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from autospire.bench.cuda_profile_report import (
    analyze_nsys_sqlite,
    format_ncu_markdown,
    format_nsys_markdown,
    parse_ncu_csv,
)
from autospire.cli.bench_args import add_profile_subparsers
from autospire.cli.common import StrictArgumentParser
from autospire.launcher import clean_runtime_env

__all__ = [
    "analyze_nsys_sqlite",
    "build_parser",
    "format_ncu_markdown",
    "format_nsys_markdown",
    "main",
    "parse_ncu_csv",
    "run_profile_command",
]


def _clean_profile_env() -> dict[str, str]:
    """Strip remote storage and dashboard env vars so profiling never uploads."""
    # Keep empty/none values set so child `load_dotenv(override=False)` cannot re-enable S3.
    return clean_runtime_env(extra={
        "AUTOSPIRE_STORAGE": "",
        "AUTOSPIRE_DASHBOARD_STORAGE": "none",
    })


def _bench_cmd(args: argparse.Namespace, run_dir: Path) -> list[str]:
    cmd = [
        args.python, "-m", "autospire.cli",
        "bench", "online", str(run_dir),
        "--storage", "",
        "--dashboard-storage", "none",
        "--rounds", str(args.rounds),
        "--warmup", str(args.warmup),
        "--drain", str(args.drain),
        "--nvtx",
        "--cuda-profile-range", args.range,
    ]
    if args.cuda_profile_round is not None:
        cmd.extend(["--cuda-profile-round", str(args.cuda_profile_round)])
    if args.cuda_profile_end_round is not None:
        cmd.extend(["--cuda-profile-end-round", str(args.cuda_profile_end_round)])
    if args.groups is not None:
        cmd.extend(["--groups", str(args.groups)])
    if args.extra:
        cmd.extend(args.extra)
    return cmd


def _cmd_nsys(args: argparse.Namespace) -> int:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "profile"
    bench = _bench_cmd(args, out / "run")
    nsys_cmd = [
        "nsys", "profile",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace=cuda,nvtx,osrt",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o", str(prefix),
        *bench,
    ]
    print("[bench profile] running:", " ".join(nsys_cmd), file=sys.stderr, flush=True)
    subprocess.run(nsys_cmd, env=_clean_profile_env(), check=True)

    rep = out / "profile.nsys-rep"
    sqlite_path = out / "profile.sqlite"
    subprocess.run(
        ["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_path), str(rep)],
        env=_clean_profile_env(),
        check=True,
    )
    summary = analyze_nsys_sqlite(sqlite_path)
    (out / "nsys_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_nsys_markdown(summary)
    (out / "nsys_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_analyze_nsys(args: argparse.Namespace) -> int:
    sqlite_path = args.sqlite.resolve()
    out = (args.out_dir or sqlite_path.parent).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = analyze_nsys_sqlite(sqlite_path)
    (out / "nsys_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_nsys_markdown(summary)
    (out / "nsys_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_ncu(args: argparse.Namespace) -> int:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "ncu_raw.csv"
    bench = _bench_cmd(args, out / "run")
    ncu_cmd = [
        "ncu",
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--section", "SpeedOfLight",
        "--section", "MemoryWorkloadAnalysis",
        "--section", "Occupancy",
        "--section", "LaunchStats",
        "--section", "ComputeWorkloadAnalysis",
        "--section", "WarpStateStats",
        "--section", "SchedulerStats",
        "--csv",
        "--log-file", str(csv_path),
    ]
    if args.kernel_regex:
        ncu_cmd.extend(["-k", f"regex:{args.kernel_regex}"])
    if args.launch_skip:
        ncu_cmd.extend(["--launch-skip", str(args.launch_skip)])
    if args.launch_count:
        ncu_cmd.extend(["--launch-count", str(args.launch_count)])
    ncu_cmd.extend(bench)
    print("[bench profile] running:", " ".join(ncu_cmd), file=sys.stderr, flush=True)
    subprocess.run(ncu_cmd, env=_clean_profile_env(), check=True)

    summary = parse_ncu_csv(csv_path.read_text(encoding="utf-8", errors="replace"))
    (out / "ncu_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_ncu_markdown(summary)
    (out / "ncu_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


_HANDLERS = {
    "nsys": _cmd_nsys,
    "analyze-nsys": _cmd_analyze_nsys,
    "ncu": _cmd_ncu,
}


def run_profile_command(args: argparse.Namespace) -> int:
    handler = _HANDLERS.get(args.profile_command)
    if handler is None:
        raise ValueError(f"Unknown profile subcommand: {args.profile_command!r}")
    return int(handler(args))


def build_parser(*, prog: str | None = None) -> argparse.ArgumentParser:
    parser = StrictArgumentParser(prog=prog, description=__doc__)
    add_profile_subparsers(parser, handlers=_HANDLERS)
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    return run_profile_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
