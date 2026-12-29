"""Unified command-line entry point for training, diagnostics, dashboard, and model inspection."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from autospire.cli import bench, experiment, play, storage, tools
from autospire.cli.common import (
    StrictArgumentParser,
    _run_directory,
    emit,
    strip_device_options,
    sync_runtime_revision,
)

__all__ = ["_run_directory", "build_parser", "emit", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = StrictArgumentParser(prog="autospire")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=StrictArgumentParser)
    for module in (tools, storage, experiment, bench, play):
        module.register(commands)
    return parser


def _dispatch_if_requested(
    args: argparse.Namespace,
    raw_argv: Sequence[str],
    parser: argparse.ArgumentParser,
) -> int | None:
    if args.command == "acquire" or not hasattr(args, "gpu"):
        return None
    has_launcher_flag = (
        args.gpu is not None
        or args.session is not None
        or args.keep_session
        or args.ref is not None
        or args.max_retries is not None
        or args.retry_delay is not None
        or args.request_timeout is not None
    )
    if not has_launcher_flag:
        return None
    if args.gpu is None and args.session is None:
        parser.error("launcher options (--keep-session, --ref, --max-retries, --retry-delay, --request-timeout) require --gpu or --session")
    from autospire.launcher import dispatch

    command = strip_device_options(raw_argv)
    storage = getattr(args, "storage", None)
    if storage is None:
        storage = os.environ.get("AUTOSPIRE_STORAGE") or None
    try:
        return dispatch(
            gpu=args.gpu,
            session=args.session,
            keep_session=args.keep_session,
            ref=args.ref if args.ref is not None else "main",
            max_retries=15 if args.max_retries is None else args.max_retries,
            retry_delay=5.0 if args.retry_delay is None else args.retry_delay,
            request_timeout=args.request_timeout,
            storage=storage,
            dashboard_storage=getattr(args, "dashboard_storage", None),
            command=command,
        )
    except ValueError as error:
        parser.error(str(error))


def main(arguments: Sequence[str] | None = None) -> int:
    from autospire.launcher import load_dotenv

    load_dotenv(Path(".env"))
    sync_runtime_revision()
    raw_argv = list(sys.argv[1:] if arguments is None else arguments)
    if len(raw_argv) >= 2 and raw_argv[0] == "bench" and raw_argv[1] == "profile":
        from autospire.bench.cuda_profile import main as profile_main

        return profile_main(raw_argv[2:], prog="autospire bench profile")
    if raw_argv[:2] == ["bench", "scale"]:
        parser, args = bench.parse_scale(raw_argv[2:])
    else:
        parser = build_parser()
        args = parser.parse_args(raw_argv)
    if (dispatched := _dispatch_if_requested(args, raw_argv, parser)) is not None:
        return dispatched
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.command in ("train", "resume", "bootstrap", "bench", "eval", "collect"):
        from autospire.runtime import warn_if_gil_unpinned

        warn_if_gil_unpinned()
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command in ("train", "resume", "bootstrap"):
            print("autospire: training interrupted", file=sys.stderr)
        return 130
