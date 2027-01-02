"""Shared stdlib-only argparse definitions for benchmark subcommands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autospire.cli.common import StrictArgumentParser, add_device_options, add_storage_option, nonnegative, positive

__all__ = [
    "add_bench_arguments",
    "add_online_bench_arguments",
    "add_profile_subparsers",
    "add_scale_arguments",
    "add_summarize_ab_arguments",
    "add_summarize_arguments",
    "nonnegative",
    "positive",
]


def add_online_bench_arguments(
    parser: argparse.ArgumentParser,
    *,
    archive_root: Path | None = None,
) -> None:
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, help="override the project model configuration")
    parser.add_argument("--training", type=Path, help="override the project training configuration")
    parser.add_argument("--seed", type=int, help="override trainingSeed from training config")
    parser.add_argument("--concurrency", type=positive, help="override rolloutConcurrency from training config")
    parser.add_argument("--batch", type=positive, help="override rolloutBatchSize from training config")
    parser.add_argument("--groups", type=positive, help="override groupsPerRound from training config")
    parser.add_argument("--rounds", type=positive, help="override rounds from training config")
    parser.add_argument(
        "--lag", type=nonnegative, default=None,
        help="override asyncPipelineLag (0=sync, 1=async lag-1, >=2=streaming pool with max lag)",
    )
    parser.add_argument("--checkpoint", type=Path, help="resume from a saved checkpoint store directory")
    parser.add_argument("--warmup", type=int, default=3, help="initial online rounds to exclude")
    parser.add_argument("--drain", type=int, default=1, help="final online rounds to validate but exclude")
    parser.add_argument("--gpu-telemetry", action="store_true", help="sample nvidia-smi GPU telemetry into gpu-summary.json")
    parser.add_argument("--archive", type=Path, default=archive_root, help="mirror summary artifacts into ARCHIVE/<output.name>/")
    parser.add_argument("--label", default="", help="optional display label for summary output")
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


def add_summarize_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("output", type=Path, help="completed benchmark run directory")
    parser.add_argument("--warmup", type=int, default=3, help="initial online rounds to exclude")
    parser.add_argument("--drain", type=int, default=1, help="final online rounds to validate but exclude")
    parser.set_defaults(archive=None)


def add_summarize_ab_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("output", type=Path, help="baseline benchmark run directory")
    parser.add_argument("candidate", nargs="?", type=Path, help="candidate directory for summarize-ab")
    parser.add_argument("--base-label", default="base", help="baseline label for summarize-ab")
    parser.add_argument("--cand-label", default="cand", help="candidate label for summarize-ab")
    parser.set_defaults(archive=None)


def add_scale_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", help="new experiment name or the name to resume on this machine")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--dry-run", action="store_true", help="validate and print the plan locally")
    target.add_argument("-s", "--session", help="borrow an existing Colab session, never allocate or stop it")
    parser.add_argument("--ref", help="pushed Git ref for --session (default main)")
    parser.add_argument("--cases", nargs="+", choices=list("ABCDEF"), default=list("ABCDEF"))
    parser.add_argument("--rounds", type=positive, default=8)
    parser.add_argument("--warmup", type=positive, default=3, help="excluded rounds, plus one final drain round")
    parser.add_argument("--batches", type=positive, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--repeats", type=positive, default=30)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--micro-only", action="store_true")
    stages.add_argument("--skip-profile", action="store_true")
    stages.add_argument("--profiles", nargs="+", choices=("torch", "nsys", "ncu"), default=["torch"])
    add_storage_option(parser)


def _add_common_cuda_profile_args(parser: argparse.ArgumentParser, *, default_range: str) -> None:
    parser.add_argument("output", type=Path)
    parser.add_argument("--range", choices=("round", "capture", "update"), default=default_range)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--drain", type=int, default=1)
    parser.add_argument("--cuda-profile-round", type=int, default=None)
    parser.add_argument("--cuda-profile-end-round", type=int, default=None)
    parser.add_argument("--groups", type=int, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])


def add_profile_subparsers(
    parser: argparse.ArgumentParser,
    *,
    handlers: Mapping[str, Any] | None = None,
    with_device_options: bool = False,
) -> None:
    sub = parser.add_subparsers(dest="profile_command", required=True, parser_class=StrictArgumentParser)

    p_nsys = sub.add_parser("nsys", help="capture and analyze one steady-state window with Nsight Systems")
    _add_common_cuda_profile_args(p_nsys, default_range="round")
    if with_device_options:
        add_device_options(p_nsys)

    p_an = sub.add_parser("analyze-nsys", help="analyze an exported Nsight Systems .sqlite file")
    p_an.add_argument("sqlite", type=Path)
    p_an.add_argument("--out-dir", type=Path, default=None)

    p_ncu = sub.add_parser("ncu", help="profile targeted CUDA kernels with Nsight Compute")
    _add_common_cuda_profile_args(p_ncu, default_range="update")
    p_ncu.add_argument("--kernel-regex", default="", help="regex filter for kernel names")
    p_ncu.add_argument("--launch-skip", type=int, default=0)
    p_ncu.add_argument("--launch-count", type=int, default=60)
    if with_device_options:
        add_device_options(p_ncu)

    if handlers is not None:
        for name, subparser in (("nsys", p_nsys), ("analyze-nsys", p_an), ("ncu", p_ncu)):
            if name in handlers:
                subparser.set_defaults(handler=handlers[name])


def add_bench_arguments(
    parser: argparse.ArgumentParser,
    *,
    archive_root: Path | None = None,
) -> None:
    """Flat parser registration retained for direct `python -m autospire.bench` invocation."""
    modes = ("online", "summarize", "summarize-ab")
    parser.add_argument("mode", choices=modes)
    add_online_bench_arguments(parser, archive_root=archive_root)
    parser.add_argument("candidate", nargs="?", type=Path, help="candidate directory for summarize-ab")
    parser.add_argument("--base-label", default="base", help="baseline label for summarize-ab")
    parser.add_argument("--cand-label", default="cand", help="candidate label for summarize-ab")
