"""Command-line entry points for collecting, inspecting and training."""

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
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


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autospire")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-frame")
    inspect.add_argument("frame", type=Path)
    collect = commands.add_parser("collect")
    collect.add_argument("fork", type=Path)
    collect.add_argument("dotnet", type=Path)
    collect.add_argument("output", type=Path)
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

        from autospire.engine import EngineOptions
        from autospire.json_types import json_object
        from autospire.recipe_collection import collect_recipe_diagnostic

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
            from autospire.training import collect_checkpoint_recipes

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
    preview.add_argument("--open", action="store_true", dest="open_browser", help="launch the local Netron viewer")
    train = commands.add_parser("train", help="train online with whole-run RLOO")
    train.add_argument("model", type=Path)
    train.add_argument("training", type=Path)
    train.add_argument("experiment", type=Path)
    train.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    profile = commands.add_parser("profile-rloo", help="profile one RLOO update on a fixed rollout group")
    modes = profile.add_mutually_exclusive_group()
    modes.add_argument("--optimizer-comparison", type=Path)
    modes.add_argument("--device-memory", type=Path)
    profile.add_argument("checkpoint", type=Path)
    profile.add_argument("group", type=Path)
    profile.add_argument("manifest_sha256")
    profile.add_argument("run_ids", nargs="+")
    args = parser.parse_args(arguments)
    try:
        if args.command == "preview":
            from autospire.config import ModelConfig, read_config
            from autospire.model_preview import open_model_preview, render_model_preview

            output = (args.output or Path(".local/previews") / f"{args.model.stem}-{args.view}.netron").resolve()
            if output == args.model.resolve():
                raise ValueError("Preview output must differ from the model configuration")
            if output.suffix.lower() != ".netron":
                raise ValueError("Preview output must have a .netron extension")
            document = render_model_preview(ModelConfig.from_json(read_config(args.model)), args.model.name,
                                            training=args.view == "training")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(document, encoding="utf-8")
            print(output, flush=True)
            if args.open_browser:
                open_model_preview(document)
            return 0
        require_free_threaded_runtime()
        from autospire.training import profile_rloo, train_online

        require_free_threaded_runtime()
        if args.command == "train":
            from autospire.training_console import TrainingConsole
            from autospire.training_tracking import TrainingTracking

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
        else:
            profile_rloo(
                args.checkpoint, args.group, args.manifest_sha256, args.run_ids, emit=emit,
                optimizer_comparison=args.optimizer_comparison, device_memory=args.device_memory,
            )
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire-model: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
