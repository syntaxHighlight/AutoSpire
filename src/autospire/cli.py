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
from autospire.rng import EXACT_RNG_MODE
from autospire.runtime import require_free_threaded_runtime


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


def _environment_integer(name: str, default: int | None = None) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return default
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


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autospire")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-frame")
    inspect.add_argument("frame", type=Path)
    collect = commands.add_parser("collect")
    collect.add_argument("fork", type=Path)
    collect.add_argument("dotnet", type=Path)
    collect.add_argument("output", type=partial(_run_directory, "collect"),
                         help="archive path or name under .local/runs/collect")
    collect.add_argument("lanes", type=int)
    collect.add_argument("budget", type=int)
    collect.add_argument("seeds", nargs="+")
    collect.add_argument("--checkpoint", type=Path, help="sample from a frozen Python policy while recording the archive")
    collect.add_argument("--rng-mode", default=EXACT_RNG_MODE)
    collect.add_argument("--debug-validation", action="store_true", help="enable deep trajectory consistency checks")
    args = parser.parse_args(arguments)
    try:
        require_free_threaded_runtime()
        if args.command == "inspect-frame":
            emit(inspect_frame(args.frame))
            return 0

        from autospire.engine.session import EngineOptions
        from autospire.json_types import json_object
        from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

        require_free_threaded_runtime()
        options = EngineOptions(
            fork=args.fork, dotnet=args.dotnet, character=os.environ.get("AUTOSPIRE_CHARACTER", "Ironclad"),
            ascension=_environment_integer("AUTOSPIRE_ASCENSION"),
            act_pool=os.environ.get("AUTOSPIRE_ACT_POOL", "legacy_default"),
            rng_mode=args.rng_mode,
            command_timing=args.debug_validation,
        )
        if args.checkpoint is None:
            summary = asyncio.run(collect_recipe_diagnostic(
                options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=args.budget,
                debug_validation=args.debug_validation,
            ))
        else:
            from autospire.training.capture import collect_checkpoint_recipes

            summary = asyncio.run(collect_checkpoint_recipes(
                args.checkpoint, options, args.output, args.seeds, args.lanes, args.budget,
                debug_validation=args.debug_validation,
            ))
        output = json_object(summary, "collection summary")
        emit(output)
        return int(output.get("failed_episodes", 0) != 0)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def model_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autospire-model")
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview", help="export the configured network for Netron")
    preview.add_argument("model", type=Path)
    preview.add_argument("--view", choices=("training", "sampling"), default="training", help="network path to export")
    preview.add_argument("--output", type=Path, help=".netron destination (default: .local/previews/<model>-<view>.netron)")
    preview.add_argument("--vocabulary-from", type=Path, metavar="CHECKPOINT",
                         help="use vocabulary dimensions from a checkpoint directory for exact parameter counts")
    preview.add_argument("--open", action="store_true", dest="open_browser", help="launch the local Netron viewer")
    train = commands.add_parser("train", help="train online with whole-run RLOO")
    train.add_argument("model", type=Path)
    train.add_argument("training", type=Path)
    train.add_argument("experiment", type=partial(_run_directory, "train"),
                       help="experiment path or name under .local/runs/train")
    train.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    online_profile = commands.add_parser("profile", help="benchmark online RLOO after warmup")
    online_profile.add_argument("model", type=Path)
    online_profile.add_argument("training", type=Path)
    online_profile.add_argument("experiment", type=partial(_run_directory, "profile"),
                                help="new profile path or name under .local/runs/profile")
    online_profile.add_argument("--warmup-rounds", type=int, default=1, help="number of rounds excluded from timing (default: 1)")
    online_profile.add_argument("--measure-rounds", type=int, default=3, help="number of timed rounds (default: 3)")
    online_profile.add_argument("--rollout-concurrency", type=int, help="override the configured sampling engine count")
    online_profile.add_argument("--device-memory", action="store_true", help="synchronize updates for device phase timing and memory")
    record = commands.add_parser("record", help="record a fixed RLOO group for local replay")
    record.add_argument("checkpoint", type=Path)
    record.add_argument("training", type=Path)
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
    args = parser.parse_args(arguments)
    try:
        if args.command == "preview":
            from autospire.config import ModelConfig, read_config
            from autospire.mlx_model.preview import (
                open_model_preview,
                preview_vocabulary_sizes,
                render_model_preview,
            )

            output = (args.output or Path(".local/previews") / f"{args.model.stem}-{args.view}.netron").resolve()
            if output == args.model.resolve():
                raise ValueError("Preview output must differ from the model configuration")
            if output.suffix.lower() != ".netron":
                raise ValueError("Preview output must have a .netron extension")
            config = ModelConfig.from_json(read_config(args.model))
            training = args.view == "training"
            sizes = (preview_vocabulary_sizes(args.vocabulary_from, include_critic=training and config.critic is not None)
                     if args.vocabulary_from is not None else None)
            document = render_model_preview(config, args.model.name, training=training, vocabulary_sizes=sizes)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(document, encoding="utf-8")
            print(output, flush=True)
            if args.open_browser:
                open_model_preview(document)
            return 0
        require_free_threaded_runtime()
        if args.command == "train":
            from autospire.training.console import TrainingConsole
            from autospire.training.online import train_online
            from autospire.training.tracking import TrainingTracking

            require_free_threaded_runtime()
            json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
            with TrainingConsole() as console, TrainingTracking() as tracking:
                def report(event: JSONValue) -> None:
                    console.handle(event)
                    if isinstance(event, dict) and event.get("type") != "rloo_rollout_progress":
                        if json_stdout:
                            emit(event)
                        tracking.handle(event)

                asyncio.run(train_online(
                    args.model, args.training, args.experiment, emit=report, debug_validation=args.debug_validation,
                ))
        elif args.command == "profile":
            from autospire.training.profile import profile_rloo_online

            require_free_threaded_runtime()
            asyncio.run(profile_rloo_online(
                args.model, args.training, args.experiment,
                warmup_rounds=args.warmup_rounds, measure_rounds=args.measure_rounds,
                rollout_concurrency=args.rollout_concurrency, device_memory=args.device_memory,
            ))
        elif args.command == "record":
            from autospire.training.replay import record_rloo

            require_free_threaded_runtime()
            asyncio.run(record_rloo(args.checkpoint, args.training, args.output, seed=args.seed, emit=emit))
        else:
            from autospire.training.replay import replay_rloo

            require_free_threaded_runtime()
            replay_rloo(
                args.checkpoint, args.recording, emit=emit,
                optimizer_comparison=args.optimizer_comparison, device_memory=args.device_memory,
                debug_validation=args.debug_validation,
            )
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire-model: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
