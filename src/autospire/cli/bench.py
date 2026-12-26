"""Benchmark subcommand registration and shared argument definitions (stdlib-only)."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

from autospire.cli.common import (
    add_config_option,
    add_dashboard_storage_option,
    add_device_options,
    add_storage_option,
    live_event,
    resolve_storage_backends,
)
from autospire.runtime import require_free_threaded_runtime


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def add_bench_arguments(
    parser: argparse.ArgumentParser,
    *,
    archive_root: Path | None = None,
) -> None:
    modes = ("online", "frozen", "summarize", "summarize-ab")
    parser.add_argument("mode", choices=modes)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path, help="candidate directory for summarize-ab")
    parser.add_argument("--model", type=Path, help="override the project model configuration")
    parser.add_argument("--training", type=Path, help="override the project training configuration")
    parser.add_argument("--seed", type=int, help="override trainingSeed from training config")
    parser.add_argument("--concurrency", type=positive, help="override rolloutConcurrency from training config")
    parser.add_argument("--batch", type=positive, help="override rolloutBatchSize from training config")
    parser.add_argument("--groups", type=positive, help="override groupsPerRound from training config")
    parser.add_argument("--rounds", type=positive, help="override rounds from training config")
    parser.add_argument("--checkpoint", type=Path, help="resume from a saved checkpoint store directory (online mode only)")
    parser.add_argument("--warmup", type=int, default=3, help="initial online rounds to exclude")
    parser.add_argument("--drain", type=int, default=1, help="final online rounds to validate but exclude")
    parser.add_argument("--gpu-telemetry", action="store_true", help="sample nvidia-smi GPU telemetry into gpu-summary.json")
    parser.add_argument("--archive", type=Path, default=archive_root, help="mirror summary artifacts into ARCHIVE/<output.name>/")
    parser.add_argument("--label", default="", help="optional display label for summary output")
    parser.add_argument("--base-label", default="base", help="baseline label for summarize-ab")
    parser.add_argument("--cand-label", default="cand", help="candidate label for summarize-ab")
    parser.set_defaults(
        timeline=False, profile_update=False, diagnostics=False,
        nvtx=False, cuda_profile_range=None, cuda_profile_round=None, cuda_profile_end_round=None,
        memory_snapshot=False, cpu_profile=False,
    )
    parser.add_argument("--timeline", action="store_true", help="trace a separate online run, excluded from throughput")
    parser.add_argument("--profile-update", action="store_true", help="profile last warmup update")
    parser.add_argument("--diagnostics", action="store_true", help="instrument graph keys and learner update windows")
    parser.add_argument("--nvtx", action="store_true", help="emit NVTX ranges for Actor, Learner, and optimizer stages")
    parser.add_argument(
        "--cuda-profile-range", choices=("round", "capture", "update"),
        help="bracket one steady-state round, capture, or update with cudaProfilerStart/Stop",
    )
    parser.add_argument(
        "--cuda-profile-round", type=positive,
        help="target round for --cuda-profile-range (default: warmup + 1)",
    )
    parser.add_argument(
        "--cuda-profile-end-round", type=positive,
        help="inclusive end round for --cuda-profile-range (default: --cuda-profile-round)",
    )
    parser.add_argument("--memory-snapshot", action="store_true", help="record CUDA memory snapshot on last warmup update")
    parser.add_argument("--cpu-profile", action="store_true", help="sample all Python threads at 500 Hz during round warmup+1")
    parser.add_argument("--fixed-openings", action="store_true", help="rotate characters without adaptive role sampling")
    parser.add_argument("--games", type=positive, default=8)
    parser.add_argument("--widths", nargs="+", type=positive, default=[1, 4, 16])
    parser.add_argument("--repeats", type=positive, default=5, help="minimum replay batches, rounded up to full passes")


def _run_bench(args: argparse.Namespace, *, parser: argparse.ArgumentParser) -> int:
    from autospire import bench as benchmark

    require_free_threaded_runtime()
    ctx = resolve_storage_backends(args.storage, args.dashboard_storage)
    archive_root = ctx.local_root / "bench" if ctx.local_root is not None else None
    has_storage = ctx.storage is not None or ctx.dashboard_remote is not None
    benchmark.run_benchmark(
        args,
        parser=parser,
        project_config=args.config,
        emit=live_event if has_storage else lambda _: None,
        archive_root=archive_root,
        archive_remote=ctx.archive_remote if has_storage else None,
        dashboard_remote=ctx.dashboard_remote,
    )
    return 0


def register(subparsers: Any) -> None:
    bench_parser = subparsers.add_parser(
        "bench",
        help="run or summarize online/frozen benchmarks (use 'bench profile' for nsys/ncu)",
        allow_abbrev=False,
    )
    add_bench_arguments(bench_parser)
    add_config_option(bench_parser)
    add_storage_option(bench_parser)
    add_dashboard_storage_option(bench_parser)
    add_device_options(bench_parser)
    bench_parser.set_defaults(handler=partial(_run_bench, parser=bench_parser))
