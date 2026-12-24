"""Utility subcommands (`collect`, `model-info`, `preview`, `dashboard`)."""

from __future__ import annotations

import argparse
import asyncio
import os
from functools import partial
from pathlib import Path
from typing import Any

from autospire.cli.common import (
    _run_directory,
    add_allocation_options,
    add_config_option,
    add_device_options,
    emit,
    environment_integer,
)
from autospire.config import preset_paths
from autospire.runtime import require_free_threaded_runtime


def _run_collect(args: argparse.Namespace) -> int:
    from autospire.config import TrainingConfig, integer, read_config
    from autospire.engine import EngineOptions
    from autospire.json_types import json_object
    from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

    require_free_threaded_runtime()
    path = preset_paths(args.config, training=args.training)["training"]
    engine = TrainingConfig.from_json(read_config(path)).engine.to_json()
    if (character := os.environ.get("AUTOSPIRE_CHARACTER")) is not None:
        engine["character"] = character
    if "AUTOSPIRE_ASCENSION" in os.environ:
        engine["ascension"] = environment_integer("AUTOSPIRE_ASCENSION")
    options = EngineOptions.from_config(engine, command_timing=args.debug_validation)
    budget = args.budget if args.budget is not None else integer(engine, "decisionBudget")
    summary = asyncio.run(collect_recipe_diagnostic(
        options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=budget,
        debug_validation=args.debug_validation,
    ))
    output = json_object(summary, "collection summary")
    emit(output)
    return int(output.get("failed_episodes", 0) != 0)


def _run_model_info(args: argparse.Namespace) -> int:
    from autospire.model_console import print_model_info

    model = preset_paths(args.config, model=args.model)["model"]
    print_model_info(model, args.vocabulary_from)
    return 0


def _run_preview(args: argparse.Namespace) -> int:
    from autospire.config import ModelConfig, read_config
    from autospire.representation.preview import (
        open_model_preview,
        preview_vocabulary_sizes,
        render_model_preview,
    )

    model = preset_paths(args.config, model=args.model)["model"]
    output = (args.output or Path(".local/previews") / f"{model.stem}-{args.view}.netron").resolve()
    if output == model.resolve():
        raise ValueError("Preview output must differ from the model configuration")
    if output.suffix.lower() != ".netron":
        raise ValueError("Preview output must have a .netron extension")
    config = ModelConfig.from_json(read_config(model))
    training = args.view == "training"
    sizes = (preview_vocabulary_sizes(args.vocabulary_from, include_critic=training)
             if args.vocabulary_from is not None else None)
    document = render_model_preview(config, model.name, training=training, vocabulary_sizes=sizes)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    print(output, flush=True)
    if args.open_browser:
        open_model_preview(document)
    return 0


def _run_dashboard(args: argparse.Namespace) -> int:
    from autospire.training.dashboard import serve_dashboard

    serve_dashboard(args.dir, host=args.host, port=args.port, open_browser=args.open_browser)
    return 0


def _run_acquire(args: argparse.Namespace) -> int:
    from autospire.launcher import acquire_session

    session = acquire_session(
        gpu=args.gpu,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        request_timeout=args.request_timeout,
        mount_drive=args.mount_drive,
    )
    print(session, flush=True)
    return 0


def register(subparsers: Any) -> None:
    from autospire.launcher import parse_gpu_targets

    acquire = subparsers.add_parser("acquire", help="allocate a Colab GPU session and keep it running")
    acquire.add_argument("--gpu", required=True, type=parse_gpu_targets, help="ordered Colab GPUs (e.g. G4,A100,L4)")
    add_allocation_options(acquire, use_defaults=True)
    acquire.add_argument("--mount-drive", action="store_true", help="mount Google Drive (/content/drive) after allocation")
    acquire.set_defaults(handler=_run_acquire)

    collect = subparsers.add_parser("collect", help="run a diagnostic random-policy engine smoke collection")
    collect.add_argument("output", type=partial(_run_directory, "collect"),
                         help="output path or name under .local/runs/collect")
    collect.add_argument("seeds", nargs="+")
    collect.add_argument("--lanes", type=int, default=1, help="parallel collection lanes (default: 1)")
    collect.add_argument("--budget", type=int, help="decision budget (default: engine.decisionBudget)")
    collect.add_argument("--debug-validation", action="store_true", help="enable deep trajectory consistency checks")
    collect.add_argument("--training", type=Path, help="override the project training configuration")
    add_config_option(collect)
    add_device_options(collect)
    collect.set_defaults(handler=_run_collect)

    model_info = subparsers.add_parser("model-info", help="show the configured training model and its parameter counts")
    add_device_options(model_info)
    model_info.set_defaults(handler=_run_model_info)

    preview = subparsers.add_parser("preview", help="export the configured network for Netron")
    preview.add_argument("--view", choices=("training", "sampling"), default="training", help="network path to export")
    preview.add_argument("--output", type=Path, help=".netron destination (default: .local/previews/<model>-<view>.netron)")
    preview.add_argument("--open", action="store_true", dest="open_browser", help="launch the local Netron viewer")
    preview.set_defaults(handler=_run_preview)

    for command in (model_info, preview):
        command.add_argument("--vocabulary-from", type=Path, metavar="CHECKPOINT",
                             help="use vocabulary dimensions from a checkpoint directory for exact parameter counts")
        command.add_argument("--model", type=Path, help="override the project model configuration")
        add_config_option(command)

    dashboard = subparsers.add_parser("dashboard", help="serve the local web dashboard reading events.jsonl")
    dashboard.add_argument("--dir", type=Path, help="runs root or experiment directory (default: .local/runs/train)")
    dashboard.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    dashboard.add_argument("--port", type=int, default=7860, help="TCP port (default: 7860)")
    dashboard.add_argument("--open", action="store_true", dest="open_browser", help="open the dashboard in a browser")
    dashboard.set_defaults(handler=_run_dashboard)
