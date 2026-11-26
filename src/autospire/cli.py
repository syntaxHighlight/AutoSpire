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
    collect.add_argument("--rng-mode", default=EXACT_RNG_MODE)
    collect.add_argument("--debug-validation", action="store_true", help="enable deep trajectory consistency checks")
    args = parser.parse_args(arguments)
    try:
        require_free_threaded_runtime()
        if args.command == "inspect-frame":
            emit(inspect_frame(args.frame))
            return 0

        from autospire.collector import collect_diagnostic
        from autospire.engine import EngineOptions
        from autospire.json_types import json_object

        require_free_threaded_runtime()
        options = EngineOptions(
            fork=args.fork, dotnet=args.dotnet, character=os.environ.get("AUTOSPIRE_CHARACTER", "Ironclad"),
            ascension=_environment_integer("AUTOSPIRE_ASCENSION"),
            act_pool=os.environ.get("AUTOSPIRE_ACT_POOL", "legacy_default"),
            rng_mode=args.rng_mode,
        )
        summary = asyncio.run(collect_diagnostic(
            options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=args.budget,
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
    train = commands.add_parser("train")
    train.add_argument("model", type=Path)
    train.add_argument("training", type=Path)
    train.add_argument("experiment", type=Path)
    train.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    train_step = commands.add_parser("train-step")
    train_step.add_argument("group", type=Path)
    train_step.add_argument("manifest_sha256")
    train_step.add_argument("run_ids", nargs="+")
    profile = commands.add_parser("profile-grpo")
    modes = profile.add_mutually_exclusive_group()
    modes.add_argument("--history-only", action="store_true")
    modes.add_argument("--device-batches", action="store_true")
    modes.add_argument("--optimizer-comparison", type=Path)
    modes.add_argument("--device-memory", type=Path)
    profile.add_argument("checkpoint", type=Path)
    profile.add_argument("group", type=Path)
    profile.add_argument("manifest_sha256")
    profile.add_argument("run_ids", nargs="+")
    args = parser.parse_args(arguments)
    try:
        require_free_threaded_runtime()
        from autospire.training import profile_grpo, train_online, train_replay_step

        require_free_threaded_runtime()
        if args.command == "train":
            asyncio.run(train_online(
                args.model, args.training, args.experiment, emit=emit, debug_validation=args.debug_validation,
            ))
        elif args.command == "train-step":
            emit(train_replay_step(args.group, args.manifest_sha256, args.run_ids))
        else:
            profile_grpo(
                args.checkpoint, args.group, args.manifest_sha256, args.run_ids, emit=emit,
                history_only=args.history_only, device_batches=args.device_batches,
                optimizer_comparison=args.optimizer_comparison, device_memory=args.device_memory,
            )
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire-model: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
