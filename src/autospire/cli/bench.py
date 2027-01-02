"""Benchmark subcommand registration and CLI entry point."""

from __future__ import annotations

import argparse
import re
from functools import partial
from typing import Any

from autospire.cli.bench_args import (
    add_bench_arguments,
    add_online_bench_arguments,
    add_profile_subparsers,
    add_scale_arguments,
    add_summarize_ab_arguments,
    add_summarize_arguments,
    positive,
)
from autospire.cli.common import (
    StrictArgumentParser,
    add_config_option,
    add_dashboard_storage_option,
    add_device_options,
    add_storage_option,
    live_event,
    resolve_storage_backends,
)
from autospire.config import PROJECT_CONFIG
from autospire.runtime import require_free_threaded_runtime

__all__ = ["add_bench_arguments", "positive", "register"]


def _validate_scale(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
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


def _run_scale(args: argparse.Namespace) -> int:
    from autospire.bench.scale import run_scale

    return run_scale(args)


def _run_profile(args: argparse.Namespace) -> int:
    from autospire.bench.cuda_profile import run_profile_command

    return run_profile_command(args)


def _run_bench(args: argparse.Namespace, *, parser: argparse.ArgumentParser) -> int:
    from autospire import bench as benchmark

    if args.mode == "online":
        require_free_threaded_runtime()
    ctx = resolve_storage_backends(getattr(args, "storage", None), getattr(args, "dashboard_storage", None))
    archive_root = ctx.local_root / "bench" if ctx.local_root is not None else None
    has_storage = ctx.storage is not None or ctx.dashboard_remote is not None
    benchmark.run_benchmark(
        args,
        parser=parser,
        project_config=getattr(args, "config", PROJECT_CONFIG),
        emit=live_event if has_storage else lambda _: None,
        archive_root=archive_root,
        archive_remote=ctx.archive_remote if has_storage else None,
        dashboard_remote=ctx.dashboard_remote,
    )
    return 0


def register(subparsers: Any) -> None:
    bench_parser = subparsers.add_parser(
        "bench",
        help="run online benchmarks, architecture sweeps ('scale'), or CUDA profiling ('profile')",
        allow_abbrev=False,
    )
    bench_sub = bench_parser.add_subparsers(dest="mode", required=True, parser_class=StrictArgumentParser)

    online = bench_sub.add_parser("online", help="run an online training throughput benchmark")
    add_online_bench_arguments(online)
    add_config_option(online)
    add_storage_option(online)
    add_dashboard_storage_option(online)
    add_device_options(online)
    online.set_defaults(handler=partial(_run_bench, parser=online))

    summarize = bench_sub.add_parser("summarize", help="summarize a completed online benchmark directory")
    add_summarize_arguments(summarize)
    add_device_options(summarize)
    summarize.set_defaults(handler=partial(_run_bench, parser=summarize))

    summarize_ab = bench_sub.add_parser("summarize-ab", help="compare two completed online benchmark directories")
    add_summarize_ab_arguments(summarize_ab)
    add_device_options(summarize_ab)
    summarize_ab.set_defaults(handler=partial(_run_bench, parser=summarize_ab))

    scale = bench_sub.add_parser(
        "scale",
        help="compare V8 model architectures on one existing GPU",
        description="Compare V8 model architectures on one existing GPU.",
    )
    add_scale_arguments(scale)
    scale.set_defaults(dashboard_storage="none", handler=_run_scale, validate=_validate_scale)

    profile = bench_sub.add_parser(
        "profile",
        help="drive and analyze Nsight Systems (nsys) and Nsight Compute (ncu) captures",
    )
    add_profile_subparsers(
        profile,
        handlers={"nsys": _run_profile, "analyze-nsys": _run_profile, "ncu": _run_profile},
        with_device_options=True,
    )
