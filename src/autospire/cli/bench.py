"""Benchmark subcommand registration and CLI entry point."""

from __future__ import annotations

import argparse
from functools import partial
from typing import Any

from autospire.cli.bench_args import add_bench_arguments, positive
from autospire.cli.common import (
    add_config_option,
    add_dashboard_storage_option,
    add_device_options,
    add_storage_option,
    live_event,
    resolve_storage_backends,
)
from autospire.runtime import require_free_threaded_runtime

__all__ = ["add_bench_arguments", "positive", "register"]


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
