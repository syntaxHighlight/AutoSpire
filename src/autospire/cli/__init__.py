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
    if args.command == "acquire":
        return None
    gpu = getattr(args, "gpu", None)
    session = getattr(args, "session", None)
    keep_session = bool(getattr(args, "keep_session", False))
    ref = getattr(args, "ref", None)
    max_retries = getattr(args, "max_retries", None)
    retry_delay = getattr(args, "retry_delay", None)
    request_timeout = getattr(args, "request_timeout", None)
    has_launcher_flag = (
        gpu is not None
        or session is not None
        or keep_session
        or ref is not None
        or max_retries is not None
        or retry_delay is not None
        or request_timeout is not None
    )
    if not has_launcher_flag:
        return None
    if gpu is None and session is None:
        parser.error("launcher options (--keep-session, --ref, --max-retries, --retry-delay, --request-timeout) require --gpu or --session")
    from autospire.launcher import dispatch

    command = strip_device_options(raw_argv)
    storage = getattr(args, "storage", None)
    if storage is None:
        storage = os.environ.get("AUTOSPIRE_STORAGE") or None
    try:
        return dispatch(
            gpu=gpu,
            session=session,
            keep_session=keep_session,
            ref=ref if ref is not None else "main",
            max_retries=15 if max_retries is None else max_retries,
            retry_delay=5.0 if retry_delay is None else retry_delay,
            request_timeout=request_timeout,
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
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if (validate := getattr(args, "validate", None)) is not None:
        validate(args, parser)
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
