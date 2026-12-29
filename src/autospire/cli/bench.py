"""Benchmark subcommand registration and CLI entry point."""

from __future__ import annotations

import argparse
import re
from functools import partial
from typing import Any

from autospire.cli.bench_args import add_bench_arguments, positive
from autospire.cli.common import (
    StrictArgumentParser,
    add_config_option,
    add_dashboard_storage_option,
    add_device_options,
    add_storage_option,
    live_event,
    resolve_storage_backends,
)
from autospire.runtime import require_free_threaded_runtime

__all__ = ["add_bench_arguments", "positive", "register"]


def parse_scale(argv: list[str]) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = StrictArgumentParser(prog="autospire bench scale", description="Compare V5 models on one existing GPU.")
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
    # Only the borrowed-session branch of the shared launcher is reachable.
    parser.set_defaults(command="bench", gpu=None, keep_session=False, max_retries=None, retry_delay=None,
                        request_timeout=None, dashboard_storage="none", handler=_run_scale)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", args.name):
        parser.error("expected a simple experiment name")
    if args.session is not None and not args.session.strip():
        parser.error("expected a non-empty session name")
    if args.warmup + 1 >= args.rounds:
        parser.error("leave at least one measured round after warmup and drain")
    if args.cases[0] != "A":
        parser.error("--cases must start with baseline A")
    for values in (args.cases, args.batches, args.profiles):
        if len(set(values)) != len(values):
            parser.error("duplicate cases, batches or profiles")
    return parser, args


def _run_scale(args: argparse.Namespace) -> int:
    from autospire.bench.scale import run_scale

    return run_scale(args)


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
        help="run online benchmarks, 'bench scale' for V5 comparisons, 'bench profile' for nsys/ncu",
        allow_abbrev=False,
    )
    add_bench_arguments(bench_parser)
    add_config_option(bench_parser)
    add_storage_option(bench_parser)
    add_dashboard_storage_option(bench_parser)
    add_device_options(bench_parser)
    bench_parser.set_defaults(handler=partial(_run_bench, parser=bench_parser))
