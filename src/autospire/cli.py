"""Command-line entry points for training, diagnostics, dashboard, and model inspection."""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from autospire.json_types import JSONValue
from autospire.runtime import require_free_threaded_runtime

_PROJECT_CONFIG = Path("configs/autospire.yaml")


def emit(event: JSONValue) -> None:
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sys.stdout.buffer.write(line + b"\n")
    sys.stdout.buffer.flush()


def _environment_integer(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _run_directory(category: str, value: str) -> Path:
    path = Path(value)
    # Compare with the original argument so that a leading ./ still selects an explicit path.
    if path.name == value and value not in {"", ".."}:
        return Path(".local/runs") / category / path
    return path


def _preset_paths(project_config: Path, **overrides: Path | None) -> dict[str, Path]:
    from autospire.config import read_config, string

    defaults = read_config(project_config) if any(path is None for path in overrides.values()) else {}
    return {name: path if path is not None else (project_config.parent / string(defaults, name)).resolve()
            for name, path in overrides.items()}


def _collect(args: argparse.Namespace) -> int:
    from autospire.config import TrainingConfig, integer, read_config
    from autospire.engine.session import EngineOptions
    from autospire.json_types import json_object
    from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

    path = _preset_paths(args.config, training=args.training)["training"]
    engine = dict(TrainingConfig.from_json(read_config(path)).engine)
    if (character := os.environ.get("AUTOSPIRE_CHARACTER")) is not None:
        engine["character"] = character
    if "AUTOSPIRE_ASCENSION" in os.environ:
        engine["ascension"] = _environment_integer("AUTOSPIRE_ASCENSION")
    options = EngineOptions.from_config(engine, command_timing=args.debug_validation)
    budget = args.budget if args.budget is not None else integer(engine, "decisionBudget")
    summary = asyncio.run(collect_recipe_diagnostic(
        options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=budget,
        debug_validation=args.debug_validation,
    ))
    output = json_object(summary, "collection summary")
    emit(output)
    return int(output.get("failed_episodes", 0) != 0)


def main(arguments: Sequence[str] | None = None) -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(prog="autospire")
    parser.add_argument("--config", type=Path, default=_PROJECT_CONFIG,
                        help=f"project defaults file (default: {_PROJECT_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="run a diagnostic random-policy engine smoke collection")
    collect.add_argument("output", type=partial(_run_directory, "collect"),
                         help="output path or name under .local/runs/collect")
    collect.add_argument("seeds", nargs="+")
    collect.add_argument("--lanes", type=int, default=1, help="parallel collection lanes (default: 1)")
    collect.add_argument("--budget", type=int, help="decision budget (default: engine.decisionBudget)")
    collect.add_argument("--debug-validation", action="store_true", help="enable deep trajectory consistency checks")
    model_info = commands.add_parser("model-info", help="show the configured training model and its parameter counts")
    preview = commands.add_parser("preview", help="export the configured network for Netron")
    preview.add_argument("--view", choices=("training", "sampling"), default="training", help="network path to export")
    preview.add_argument("--output", type=Path, help=".netron destination (default: .local/previews/<model>-<view>.netron)")
    preview.add_argument("--open", action="store_true", dest="open_browser", help="launch the local Netron viewer")
    dashboard = commands.add_parser("dashboard", help="serve the local web dashboard reading events.jsonl")
    dashboard.add_argument("--dir", type=Path, help="runs root or experiment directory (default: .local/runs/train)")
    dashboard.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    dashboard.add_argument("--port", type=int, default=7860, help="TCP port (default: 7860)")
    dashboard.add_argument("--open", action="store_true", dest="open_browser", help="open the dashboard in a browser")
    train = commands.add_parser("train", help="train online with whole-run RLOO")
    train.add_argument("experiment", type=partial(_run_directory, "train"),
                       help="experiment path or name under .local/runs/train")
    train.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    train.add_argument("--checkpoint-store", type=Path, help="sync checkpoints to a persistent directory")
    restore = commands.add_parser("restore-checkpoint", help="restore the newest checkpoint into a new local experiment")
    restore.add_argument("store", type=Path, help="persistent checkpoint store")
    restore.add_argument("experiment", type=partial(_run_directory, "train"),
                         help="new local experiment path or name under .local/runs/train")
    evaluate = commands.add_parser("eval", help="evaluate the newest complete stored checkpoint on fixed openings")
    evaluate.add_argument("store", type=Path, help="persistent checkpoint store with training.json")
    evaluate.add_argument("output", type=partial(_run_directory, "train"), help="new results directory or experiment name")
    evaluate.add_argument("--character", action="append", help="repeat for multiple characters (default: training roster)")
    evaluate.add_argument("--ascension", type=int, choices=range(11), default=0)
    evaluate.add_argument("--seed-prefix", default="AUTOSPIRE-EVAL-", help="held-out seed prefix (default: AUTOSPIRE-EVAL-)")
    evaluate.add_argument("--count", type=int, default=32, help="seeds per character (default: 32)")
    evaluate.add_argument("--greedy", action="store_true", help="select argmax root and prefix actions instead of sampling")
    bench = commands.add_parser("bench", add_help=False, help="run or summarize online/frozen benchmarks")
    bench.add_argument("bench_args", nargs=argparse.REMAINDER)
    for command in (model_info, preview):
        command.add_argument("--vocabulary-from", type=Path, metavar="CHECKPOINT",
                             help="use vocabulary dimensions from a checkpoint directory for exact parameter counts")
    for command in (model_info, preview, train):
        command.add_argument("--model", type=Path, help="override the project model configuration")
    for command in (collect, train):
        command.add_argument("--training", type=Path, help="override the project training configuration")
    raw_args = list(sys.argv[1:] if arguments is None else arguments)
    if raw_args and raw_args[0] == "bench":
        from autospire import benchmark

        if not {"-h", "--help"}.intersection(raw_args[1:]):
            require_free_threaded_runtime()
        benchmark.main(raw_args[1:])
        return 0
    args = parser.parse_args(raw_args)
    try:
        if args.command == "model-info":
            from autospire.model_console import print_model_info

            model = _preset_paths(args.config, model=args.model)["model"]
            print_model_info(model, args.vocabulary_from)
            return 0
        if args.command == "preview":
            from autospire.config import ModelConfig, read_config
            from autospire.representation.preview import (
                open_model_preview,
                preview_vocabulary_sizes,
                render_model_preview,
            )

            model = _preset_paths(args.config, model=args.model)["model"]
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
        if args.command == "dashboard":
            from autospire.training.dashboard import serve_dashboard

            serve_dashboard(args.dir, host=args.host, port=args.port, open_browser=args.open_browser)
            return 0
        require_free_threaded_runtime()
        if args.command == "collect":
            return _collect(args)
        if args.command == "eval":
            from autospire.training.evaluate import evaluate_checkpoint

            asyncio.run(evaluate_checkpoint(
                args.store, args.output, characters=args.character, ascension=args.ascension,
                seed_prefix=args.seed_prefix, count=args.count, emit=emit, greedy=args.greedy,
            ))
            return 0
        if args.command == "restore-checkpoint":
            from autospire.training.checkpoint_store import restore_checkpoint

            checkpoint = restore_checkpoint(args.store, args.experiment)
            emit({
                "type": "rloo_checkpoint_restored", "checkpoint": str(checkpoint.directory),
                "round": checkpoint.completed_rounds, "optimizer_updates": checkpoint.optimizer_updates,
                "optimizer_kind": checkpoint.optimizer_kind,
            })
            return 0
        from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
        from autospire.training.console import TrainingConsole
        from autospire.training.online import train_online

        paths = _preset_paths(args.config, model=args.model, training=args.training)
        json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
        with TrainingConsole() as console:
            def report(event: JSONValue) -> None:
                console.handle(event)
                if json_stdout and isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                    emit(event)

            asyncio.run(train_online(
                paths["model"], paths["training"], args.experiment, emit=report,
                debug_validation=args.debug_validation,
                **({"checkpoint_store": args.checkpoint_store} if args.checkpoint_store is not None else {}),
            ))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command == "train":
            print("autospire: training interrupted", file=sys.stderr)
        return 130
