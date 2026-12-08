"""Command-line entry points for collecting, inspecting and training."""

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from autospire.identity import canonical_json
from autospire.json_types import JSONObject, JSONValue, load_json
from autospire.runtime import require_free_threaded_runtime

_PROJECT_CONFIG = Path("configs/autospire.yaml")


def emit(event: JSONValue) -> None:
    sys.stdout.buffer.write(canonical_json(event) + b"\n")
    sys.stdout.buffer.flush()


def inspect_frame(path: Path) -> JSONObject:
    from autospire.actions import BoundActions
    from autospire.observation import project_observation
    from autospire.publication import Publication

    publication = Publication.from_frame(load_json(path.read_bytes()))
    binding = BoundActions.bind(publication)
    return {
        "revision": str(publication.revision),
        "observation": project_observation(publication, binding),
        "actions": binding.space.json if binding.space is not None else {"kind": "terminal"},
    }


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
    from autospire.engine import NATIVE_PROFILE_ACT_POOL
    from autospire.engine.session import EngineOptions
    from autospire.json_types import json_object
    from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

    path = _preset_paths(args.config, training=args.training)["training"]
    engine = dict(TrainingConfig.from_json(read_config(path)).engine)
    if (character := os.environ.get("AUTOSPIRE_CHARACTER")) is not None:
        engine["character"] = character
    if (act_pool := os.environ.get("AUTOSPIRE_ACT_POOL")) is not None:
        engine["actPool"] = act_pool
    if "AUTOSPIRE_ASCENSION" in os.environ or act_pool == NATIVE_PROFILE_ACT_POOL:
        engine["ascension"] = _environment_integer("AUTOSPIRE_ASCENSION")
    if args.rng_mode is not None:
        engine["rngMode"] = args.rng_mode
    options = EngineOptions.from_config(engine, command_timing=args.debug_validation)
    budget = args.budget if args.budget is not None else integer(engine, "decisionBudget")
    if args.checkpoint is None:
        summary = asyncio.run(collect_recipe_diagnostic(
            options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=budget,
            debug_validation=args.debug_validation,
        ))
    else:
        from autospire.training.capture import collect_checkpoint_recipes

        summary = asyncio.run(collect_checkpoint_recipes(
            args.checkpoint, options, args.output, args.seeds, args.lanes, budget,
            debug_validation=args.debug_validation,
        ))
    output = json_object(summary, "collection summary")
    emit(output)
    return int(output.get("failed_episodes", 0) != 0)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autospire")
    parser.add_argument("--config", type=Path, default=_PROJECT_CONFIG,
                        help=f"project defaults file (default: {_PROJECT_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-frame", help="inspect a native frame")
    inspect.add_argument("frame", type=Path)
    collect = commands.add_parser("collect", help="collect a native archive")
    collect.add_argument("output", type=partial(_run_directory, "collect"),
                         help="archive path or name under .local/runs/collect")
    collect.add_argument("seeds", nargs="+")
    collect.add_argument("--lanes", type=int, default=1, help="parallel collection lanes (default: 1)")
    collect.add_argument("--budget", type=int, help="decision budget (default: engine.decisionBudget)")
    collect.add_argument("--checkpoint", type=Path, help="sample from a frozen Python policy while recording the archive")
    collect.add_argument("--rng-mode", help="override the engine RNG mode")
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
    train.add_argument("--checkpoint-store", type=Path, help="sync checkpoints to a dedicated persistent directory")
    restore = commands.add_parser("restore-checkpoint", help="restore a verified snapshot into a new local experiment")
    restore.add_argument("store", type=Path, help="persistent checkpoint store")
    restore.add_argument("experiment", type=partial(_run_directory, "train"),
                         help="new local experiment path or name under .local/runs/train")
    online_profile = commands.add_parser("profile", help="benchmark online RLOO after warmup")
    online_profile.add_argument("experiment", type=partial(_run_directory, "profile"),
                                help="new profile path or name under .local/runs/profile")
    online_profile.add_argument("--warmup-rounds", type=int, default=1, help="number of rounds excluded from timing (default: 1)")
    online_profile.add_argument("--measure-rounds", type=int, default=3, help="number of timed rounds (default: 3)")
    online_profile.add_argument("--rollout-concurrency", type=int, help="override the configured sampling engine count")
    online_profile.add_argument("--device-memory", action="store_true", help="synchronize updates for device phase timing and memory")
    record = commands.add_parser("record", help="record a fixed RLOO group for local replay")
    record.add_argument("checkpoint", type=Path)
    record.add_argument("output", type=partial(_run_directory, "replay"),
                        help="new recording path or name under .local/runs/replay")
    record.add_argument("--seed", help="override the next round's first opening seed")
    replay = commands.add_parser("replay", help="test a recorded RLOO update after warmup")
    replay.add_argument("checkpoint", type=Path)
    replay.add_argument("recording", type=partial(_run_directory, "replay"),
                        help="recording path or name under .local/runs/replay")
    replay.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    modes = replay.add_mutually_exclusive_group()
    modes.add_argument("--optimizer-comparison", type=Path)
    modes.add_argument("--device-memory", action="store_true", help="synchronize and report device phases")
    for command in (model_info, preview):
        command.add_argument("--vocabulary-from", type=Path, metavar="CHECKPOINT",
                             help="use vocabulary dimensions from a checkpoint directory for exact parameter counts")
    for command in (model_info, preview, train, online_profile):
        command.add_argument("--model", type=Path, help="override the project model configuration")
    for command in (collect, train, online_profile, record):
        command.add_argument("--training", type=Path, help="override the project training configuration")
    args = parser.parse_args(arguments)
    if sys.platform == "linux":
        # Set before importing the model. MLX caches this choice at first use.
        os.environ["MLX_ENABLE_TF32"] = "0"
    try:
        if args.command == "model-info":
            from autospire.model_console import print_model_info

            model = _preset_paths(args.config, model=args.model)["model"]
            print_model_info(model, args.vocabulary_from)
            return 0
        if args.command == "preview":
            from autospire.config import ModelConfig, read_config
            from autospire.mlx_model.preview import (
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
            sizes = (preview_vocabulary_sizes(args.vocabulary_from, include_critic=training and config.critic is not None)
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
        if args.command == "inspect-frame":
            emit(inspect_frame(args.frame))
            return 0
        if args.command == "collect":
            return _collect(args)
        if args.command == "restore-checkpoint":
            from autospire.training.checkpoint_store import restore_checkpoint

            checkpoint = restore_checkpoint(args.store, args.experiment)
            emit({
                "type": "rloo_checkpoint_restored", "checkpoint": str(checkpoint.directory),
                "round": checkpoint.completed_rounds, "optimizer_updates": checkpoint.optimizer_updates,
                "experiment_id": checkpoint.experiment_id, "catalog_id": checkpoint.catalog_id,
                "policy_id": checkpoint.policy_id, "optimizer_id": checkpoint.optimizer_id,
            })
            return 0
        if args.command == "train":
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
        elif args.command == "profile":
            from autospire.training.profile import profile_rloo_online

            paths = _preset_paths(args.config, model=args.model, training=args.training)
            asyncio.run(profile_rloo_online(
                paths["model"], paths["training"], args.experiment,
                warmup_rounds=args.warmup_rounds, measure_rounds=args.measure_rounds,
                rollout_concurrency=args.rollout_concurrency, device_memory=args.device_memory,
            ))
        elif args.command == "record":
            from autospire.training.replay import record_rloo

            training = _preset_paths(args.config, training=args.training)["training"]
            asyncio.run(record_rloo(
                args.checkpoint, training, args.output, seed=args.seed, emit=emit,
                require_experiment_match=args.training is None,
            ))
        else:
            from autospire.training.replay import replay_rloo

            replay_rloo(
                args.checkpoint, args.recording, emit=emit,
                optimizer_comparison=args.optimizer_comparison, device_memory=args.device_memory,
                debug_validation=args.debug_validation,
            )
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command == "train":
            print("autospire: training interrupted", file=sys.stderr)
        return 130
