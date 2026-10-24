"""Scene/Trace training options and YAML validation."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from yaml.nodes import MappingNode  # type: ignore[import-untyped]

from training.config_schema import AUTO_DESTINATIONS, CANONICAL_PATHS, ENUMS
from training.runtime import add_mps_arguments, validate_mps_options

COMPILE_TARGETS = ("scene", "action_encoder", "query_head")

LEGACY_CONFIG_FIELDS: dict[str, dict[str, tuple[str, type]]] = {
    "mps": {
        "prefer_metal": ("mps_prefer_metal", bool),
        "fast_math": ("mps_fast_math", bool),
        "fallback": ("mps_fallback", bool),
        "high_watermark_ratio": ("mps_high_watermark_ratio", float),
        "low_watermark_ratio": ("mps_low_watermark_ratio", float),
    },
    "model": {key: (key, int) for key in (
        "dimension", "scene_layers", "trace_layers", "heads", "max_entities",
        "max_action_tokens", "summary_tokens", "max_trace_tokens", "scene_loops", "trace_loops",
        "trace_heads", "scene_ffn_dimension", "trace_ffn_dimension", "trace_width", "field_dimension",
        "gdn2_heads", "gdn2_key_dimension", "gdn2_value_dimension", "gdn2_chunk_size",
        "crystal_channels", "action_head_dimension", "value_head_dimension", "action_heads",
    )} | {"trace_backend": ("trace_backend", str)},
    "trace": {"architecture": ("architecture", str),
              "bucket_size": ("bucket_size", int),
              "batch_tokens": ("batch_tokens", int),
              "accumulation_tokens": ("accumulation_tokens", int),
              "accumulation_steps": ("accumulation_steps", int)},
    "optimizer": {
        "name": ("optimizer", str), "adamw_lr": ("lr", float),
        "muon_lr": ("muon_lr", float), "muon_momentum": ("muon_momentum", float),
        "muon_adjust_lr_fn": ("muon_adjust_lr_fn", str), "weight_decay": ("weight_decay", float),
    },
    "schedule": {
        "name": ("lr_schedule", str), "warmup_ratio": ("warmup_ratio", float),
        "min_lr_ratio": ("min_lr_ratio", float),
    },
    "training": {
        "epochs": ("epochs", int), "batch_size": ("batch_size", int),
        "data_workers": ("data_workers", int),
        "data_jit": ("data_jit", str),
        "prefetch_factor": ("prefetch_factor", int),
        "scene_batch_size": ("scene_batch_size", int),
        "scene_entity_slots": ("scene_entity_slots", int),
        "scene_attention_cells": ("scene_attention_cells", int),
        "seed": ("seed", int), "device": ("device", str), "threads": ("threads", int),
        "value_loss_weight": ("value_loss_weight", float),
        "activation_checkpointing": ("activation_checkpointing", bool),
        "precision": ("precision", str),
        "compile_query_head": ("compile_query_head", bool),
        "compile_targets": ("compile_targets", list),
    },
    "data": {"dataset": ("dataset", str), "catalog": ("catalog", str)},
    "checkpoint": {"every_steps": ("checkpoint_every_steps", int),
                   "keep_last": ("checkpoint_keep_last", int),
                   "every_epoch": ("checkpoint_every_epoch", bool), "resume": ("resume", str)},
    "output": {"directory": ("output", str)},
    "logging": {"tensorboard": ("tensorboard", bool), "trackio": ("trackio", bool),
                "live_dashboard": ("live_dashboard", bool),
                "trackio_project": ("trackio_project", str),
                "trackio_directory": ("trackio_directory", str),
                "dashboard_port": ("dashboard_port", int)},
    "evaluation": {
        "enabled": ("eval_enabled", bool), "every_epochs": ("eval_every_epochs", int),
        "rounds_per_epoch": ("eval_rounds_per_epoch", int),
        "workers": ("eval_workers", int), "games_per_character": ("eval_games", int),
        "batch_size": ("eval_batch_size", int),
        "decision_mode": ("eval_decision_mode", str),
        "precision": ("eval_precision", str),
        "ascension": ("eval_ascension", int), "seed": ("eval_seed", int),
        "engine": ("eval_engine", str), "dotnet": ("eval_dotnet", str),
        "max_actions": ("eval_max_actions", int),
        "timeout_seconds": ("eval_timeout", float),
        "request_timeout_seconds": ("eval_request_timeout", float),
    },
}


DEFAULT_CONFIG = Path("configs/train/scene-trace.yaml")


def _compile_targets(value: object) -> list[str]:
    """Validate the external list before imposing a stable execution order."""
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("compile_targets must be a list of strings")
    if any(item not in COMPILE_TARGETS for item in value):
        raise ValueError(f"compile_targets must contain only {', '.join(COMPILE_TARGETS)}")
    if len(value) != len(set(value)):
        raise ValueError("compile_targets must not contain duplicates")
    return [target for target in COMPILE_TARGETS if target in value]


def effective_compile_targets(args: argparse.Namespace) -> list[str]:
    """Merge the legacy query switch with the explicit module list."""
    targets = _compile_targets(args.compile_targets)
    if args.compile_query_head and "query_head" not in targets:
        targets.append("query_head")
    return targets


def compilation_signature(args: argparse.Namespace) -> dict[str, object]:
    """Record canonical runtime compilation metadata, outside compatibility checks."""
    targets = effective_compile_targets(args)
    return {"compile_query_head": "query_head" in targets, "compile_targets": targets}


# PyYAML has no bundled annotations; only this inheritance boundary is untyped.
class ConfigLoader(yaml.SafeLoader):  # type: ignore[misc]
    """Safe YAML with duplicate keys rejected, including nested mappings."""


def unique_mapping(loader: ConfigLoader, node: MappingNode) -> dict[str, object]:
    result: dict[str, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Invalid or duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


ConfigLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def _field_paths() -> dict[str, tuple[str, type]]:
    """Use one destination for both supported spellings of every field."""
    fields = {f"{section}.{key}": spec
              for section, values in LEGACY_CONFIG_FIELDS.items()
              for key, spec in values.items()}
    for section, values in LEGACY_CONFIG_FIELDS.items():
        for key, (destination, kind) in values.items():
            if destination in ("accumulation_tokens", "accumulation_steps", "compile_query_head"):
                continue
            path = CANONICAL_PATHS.get(destination, f"{section}.{key}")
            if section == "mps":
                path = f"runtime.mps.{key}"
            elif section == "schedule":
                path = f"lr_schedule.{key}"
            fields[path] = (destination, kind)
    fields["training.accumulation.mode"] = ("accumulation_mode", str)
    fields["training.accumulation.target"] = ("accumulation_target", int)
    return fields


FIELD_PATHS = _field_paths()


def load_config(path: Path) -> dict[str, Any]:
    raw: object = yaml.load(path.read_text(), Loader=ConfigLoader)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    defaults: dict[str, Any] = {}
    sources: dict[str, str] = {}

    def read_mapping(mapping: dict[str, object], prefix: str = "") -> None:
        for key, value in mapping.items():
            field = f"{prefix}.{key}" if prefix else key
            if field not in FIELD_PATHS:
                if any(path.startswith(field + ".") for path in FIELD_PATHS):
                    if not isinstance(value, dict):
                        raise ValueError(f"Invalid mapping for {field}")
                    read_mapping(value, field)
                    continue
                if field == "evaluation.fast_math":
                    raise ValueError("Unknown configuration field: evaluation.fast_math; "
                                     "move it to runtime.mps.fast_math")
                raise ValueError(f"Unknown configuration field: {field}")
            destination, kind = FIELD_PATHS[field]
            if destination in sources:
                raise ValueError(f"Duplicate configuration aliases: {sources[destination]} "
                                 f"and {field}")
            sources[destination] = field
            if destination == "compile_targets":
                defaults[destination] = _compile_targets(value)
                continue
            if destination in AUTO_DESTINATIONS and value == "auto":
                value = 0
            valid = type(value) is kind
            if kind is float:
                valid = (type(value) in (int, float) and isinstance(value, (int, float))
                         and math.isfinite(value))
            if value is None and destination.startswith("mps_"):
                valid = True
            if not valid:
                expected = kind.__name__ + (" or auto" if destination in AUTO_DESTINATIONS else "")
                raise ValueError(f"Invalid type for {field}: expected {expected}")
            if destination in ENUMS and value not in ENUMS[destination]:
                raise ValueError(f"Invalid value for {field}: expected "
                                 f"{', '.join(ENUMS[destination])}")
            defaults[destination] = value

    read_mapping(raw)
    accumulation = ("accumulation_mode", "accumulation_target")
    if any(key in defaults for key in accumulation):
        if any(key in defaults for key in ("accumulation_tokens", "accumulation_steps")):
            raise ValueError("Duplicate configuration aliases: training.accumulation and "
                             "legacy trace.accumulation_tokens/accumulation_steps")
        if not all(key in defaults for key in accumulation):
            raise ValueError("training.accumulation requires both mode and target")
        mode, target = (defaults.pop(key) for key in accumulation)
        if target < 1:
            raise ValueError("training.accumulation.target must be positive")
        defaults["accumulation_tokens"] = target if mode == "tokens" else 0
        defaults["accumulation_steps"] = target if mode == "microbatches" else 1
    return defaults


def resolved_config(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Export only the canonical hierarchy, retaining automatic derived widths."""
    result: dict[str, dict[str, Any]] = {}

    def put(path: str, value: object) -> None:
        parts = path.split(".")
        section = result.setdefault(parts[0], {})
        for part in parts[1:-1]:
            section = section.setdefault(part, {})
        section[parts[-1]] = str(value) if isinstance(value, Path) else value

    for section, fields in LEGACY_CONFIG_FIELDS.items():
        for key, (destination, _) in fields.items():
            if destination in ("compile_query_head", "accumulation_tokens", "accumulation_steps"):
                continue
            path = CANONICAL_PATHS.get(destination, f"{section}.{key}")
            if section == "mps":
                path = f"runtime.mps.{key}"
            elif section == "schedule":
                path = f"lr_schedule.{key}"
            value = getattr(args, destination)
            if destination == "compile_targets":
                value = effective_compile_targets(args)
            elif destination in AUTO_DESTINATIONS and value == 0:
                value = "auto"
            put(path, value)
    tokens = args.accumulation_tokens
    put("training.accumulation.mode", "tokens" if tokens else "microbatches")
    put("training.accumulation.target", tokens or args.accumulation_steps)
    return result


CLI_ALIASES = {
    "dimension": "--scene-width", "heads": "--scene-heads",
    "field_dimension": "--scene-field-width", "scene_loops": "--scene-repeats",
    "trace_loops": "--trace-repeats", "scene_ffn_dimension": "--scene-ffn-width",
    "trace_ffn_dimension": "--trace-ffn-width", "action_head_dimension": "--action-head-width",
    "value_head_dimension": "--value-head-width", "threads": "--cpu-threads",
    "eval_workers": "--eval-engine-workers", "eval_batch_size": "--eval-inference-batch-size",
    "eval_max_actions": "--eval-max-engine-steps",
    "checkpoint_every_steps": "--checkpoint-every-updates",
}


def _automatic_integer(value: str) -> int:
    return 0 if value == "auto" else int(value)


def _reject_cli_aliases(parser: argparse.ArgumentParser, argv: Sequence[str]) -> None:
    """Reject ambiguous spellings within one CLI layer, before applying YAML defaults."""
    for destination, alias in CLI_ALIASES.items():
        original = "--" + destination.replace("_", "-")
        present = {argument.split("=", 1)[0] for argument in argv
                   if argument.split("=", 1)[0] in (original, alias)}
        if len(present) > 1:
            parser.error(f"Duplicate CLI aliases: {original} and {alias}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_mps_arguments(parser)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path,
                        help="Directory containing preprocessing.sqlite3 or legacy trace-manifest.json")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to dataset")
    parser.add_argument("--status", action="store_true", help="Read saved results without training")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analyze", action="store_true", help="Report exact model and optimizer sizes")
    modes.add_argument("--measure", action="store_true", help="Measure one full trajectory update")
    modes.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint in sts2cli")
    modes.add_argument("--dashboard", action="store_true", help="Open the local Trackio dashboard")
    modes.add_argument("--inspect", action="store_true", help="Export the model graph and open Netron")
    parser.add_argument("--inspect-view", choices=("combined", "modules", "operators"),
                        default="combined",
                        help="Netron view: combined hierarchy/operators (default), modules or operators")
    parser.add_argument("--export-only", action="store_true",
                        help="With --inspect, save the graph without starting Netron")
    parser.add_argument("--inspect-port", type=int, default=8081,
                        help="Local Netron port (default: 8081)")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for independent evaluation")
    parser.add_argument("--trace-backend", choices=("sdpa", "gdn2"), default="sdpa")
    parser.add_argument("--architecture", choices=("scene-trace",), default="scene-trace")
    parser.add_argument("--bucket-size", type=int, default=0,
                        help="Trajectories per length-sorting window; 0 disables bucketing")
    parser.add_argument("--batch-tokens", type=int, default=0,
                        help="Padded Trace tokens per microbatch; 0 disables the budget")
    parser.add_argument("--scene-batch-size", type=int, default=32,
                        help="Maximum Scenes grouped in one Scene encoder call")
    parser.add_argument("--scene-entity-slots", type=int, default=8192,
                        help="Maximum padded Scene entities per Scene encoder call")
    parser.add_argument("--scene-attention-cells", type=int, default=4194304,
                        help="Maximum padded Scene attention cells per encoder call")
    parser.add_argument("--data-workers", type=int, default=0,
                        help="CPU trajectory loader workers; 0 reads synchronously")
    parser.add_argument("--data-jit", choices=("off", "numba"), default="off",
                        help="Optional CPU array JIT backend; numba requires the data-jit extra")
    parser.add_argument("--prefetch-factor", type=int, default=1,
                        help="Microbatches prefetched per trajectory loader worker")
    parser.add_argument("--measure-warmup", type=int, default=1,
                        help="Warmup updates before --measure timing")
    parser.add_argument("--measure-steps", type=int, default=3,
                        help="Timed full-trajectory updates for --measure")
    parser.add_argument("--measure-memory-interval-ms", type=float, default=10.0,
                        help="Memory sampling interval in milliseconds for --measure")
    parser.add_argument("--accumulation-tokens", type=int, default=0,
                        help="Real Trace tokens per update; overrides accumulation-steps when >0")
    for name, default in (
        ("dimension", 128), ("heads", 4), ("scene-layers", 2), ("trace-layers", 4),
        ("summary-tokens", 2), ("max-entities", 4096), ("max-action-tokens", 512),
        ("max-trace-tokens", 32768), ("scene-loops", 2), ("trace-loops", 2),
        ("accumulation-steps", 1), ("epochs", 1), ("batch-size", 1), ("threads", 4),
        ("gdn2-heads", 8), ("gdn2-key-dimension", 32), ("gdn2-value-dimension", 32),
        ("gdn2-chunk-size", 32), ("crystal-channels", 4),
        ("action-head-dimension", 0), ("value-head-dimension", 0), ("action-heads", 0),
        ("trace-width", 0), ("field-dimension", 0), ("trace-heads", 8), ("scene-ffn-dimension", 0), ("trace-ffn-dimension", 0),
    ):
        destination = name.replace("-", "_")
        options = ["--" + name]
        if destination in CLI_ALIASES:
            options.append(CLI_ALIASES[destination])
        parser.add_argument(*options, dest=destination,
                            type=_automatic_integer if destination in AUTO_DESTINATIONS else int,
                            default=default)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction,
                        default=True, help="Recompute training activations to reduce memory")
    parser.add_argument("--compile-query-head", action=argparse.BooleanOptionalAction,
                        default=False, help="Legacy query compilation switch; disabling it does not "
                        "remove query_head from --compile-targets")
    parser.add_argument("--compile-targets", nargs="*", choices=COMPILE_TARGETS, default=[],
                        help="Modules to compile (default: none); replaces the configured list. "
                        "The legacy --compile-query-head switch is merged into this list")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-adjust-lr-fn", choices=("original", "match_rms_adamw"),
                        default="original")
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="Forward precision; parameters and optimizer state remain FP32")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trackio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--trackio-project", default="autospire")
    parser.add_argument("--trackio-directory", default=".local/training/trackio")
    parser.add_argument("--live-dashboard", action=argparse.BooleanOptionalAction, default=True,
                        help="Start a local dashboard during tracked training; close it on exit")
    parser.add_argument("--dashboard-port", type=int, default=7860)
    parser.add_argument("--catalog", default="data/catalog-24724944.json")
    parser.add_argument("--eval-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--eval-rounds-per-epoch", type=int, default=1)
    parser.add_argument("--eval-workers", CLI_ALIASES["eval_workers"],
                        dest="eval_workers", type=int, default=4)
    parser.add_argument("--eval-batch-size", CLI_ALIASES["eval_batch_size"],
                        dest="eval_batch_size", type=int, default=16)
    parser.add_argument("--eval-decision-mode", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--eval-precision", choices=("inherit", "fp32", "bf16"), default="inherit")
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--eval-ascension", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=20261018)
    parser.add_argument("--eval-engine", default="vendor/sts2-cli")
    parser.add_argument("--eval-dotnet", default=".local/runtime/dotnet/dotnet")
    parser.add_argument("--eval-max-actions", CLI_ALIASES["eval_max_actions"],
                        dest="eval_max_actions", type=int, default=10000)
    parser.add_argument("--eval-timeout", type=float, default=1800.)
    parser.add_argument("--eval-request-timeout", type=float, default=30.)
    parser.add_argument("--checkpoint-every-steps", CLI_ALIASES["checkpoint_every_steps"],
                        dest="checkpoint_every_steps", type=int, default=100)
    parser.add_argument("--checkpoint-keep-last", type=int, default=3,
                        help="Number of epoch checkpoint snapshots to retain")
    parser.add_argument("--checkpoint-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", nargs="?", const="latest", default="",
                        help="Resume a checkpoint path, or the latest complete checkpoint")
    _reject_cli_aliases(parser, argv)
    preliminary, _ = parser.parse_known_args(argv)
    if (preliminary.config is None and preliminary.dataset is None
            and not (preliminary.status and preliminary.output is not None)):
        parser.set_defaults(config=DEFAULT_CONFIG)
        preliminary.config = DEFAULT_CONFIG
    if preliminary.config:
        try:
            parser.set_defaults(**load_config(preliminary.config))
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
    args = parser.parse_args(argv)
    supplied = {argument.split("=", 1)[0] for argument in argv}
    if "--accumulation-steps" in supplied and "--accumulation-tokens" not in supplied:
        args.accumulation_tokens = 0
    if args.data_jit not in ("off", "numba"):
        parser.error("data-jit must be off or numba")
    try:
        args.compile_targets = _compile_targets(args.compile_targets)
        validate_mps_options(args)
    except ValueError as error:
        parser.error(str(error))
    if args.measure_warmup < 0:
        parser.error("measure-warmup must be nonnegative")
    if args.measure_steps < 1:
        parser.error("measure-steps must be positive")
    if not math.isfinite(args.measure_memory_interval_ms) or args.measure_memory_interval_ms <= 0:
        parser.error("measure-memory-interval-ms must be finite and positive")
    if (not args.measure and (args.measure_warmup != 1 or args.measure_steps != 3
                              or args.measure_memory_interval_ms != 10.0)):
        parser.error("measure options are only supported with --measure")
    if args.status and any((args.analyze, args.measure, args.evaluate, args.dashboard, args.inspect)):
        parser.error("--status cannot be combined with another operation")
    if args.checkpoint is not None and not args.evaluate:
        parser.error("--checkpoint is only supported with --evaluate")
    if args.resume and any((args.analyze, args.measure, args.evaluate, args.dashboard, args.inspect)):
        parser.error("--resume is only supported when training")
    if args.export_only and not args.inspect:
        parser.error("--export-only is only supported with --inspect")
    if not 1 <= args.inspect_port <= 65535:
        parser.error("inspect-port must be in [1, 65535]")
    if not 1 <= args.dashboard_port <= 65535 or not args.trackio_project.strip():
        parser.error("valid dashboard port and nonempty Trackio project are required")
    if args.dashboard:
        return args
    if args.status:
        if args.resume:
            parser.error("--status cannot resume training")
        if args.output is None and args.dataset is None:
            parser.error("--status requires an output directory")
        args.output = Path(args.output if args.output is not None else args.dataset)
        if not args.output.is_dir():
            parser.error(f"Experiment directory does not exist: {args.output}")
        return args
    if args.dataset is None:
        parser.error("--dataset or data.dataset is required")
    args.dataset = Path(args.dataset)
    args.output = Path(args.output) if args.output is not None else args.dataset
    for section in ("model", "training", "trace"):
        for destination, kind in LEGACY_CONFIG_FIELDS[section].values():
            if destination in ("bucket_size", "batch_tokens", "accumulation_tokens"):
                if getattr(args, destination) < 0:
                    parser.error(f"{destination.replace('_', '-')} must be nonnegative")
                continue
            if destination == "data_workers":
                if args.data_workers < 0:
                    parser.error("data-workers must be nonnegative")
                continue
            if destination in ("scene_ffn_dimension", "trace_ffn_dimension", "field_dimension",
                               "action_head_dimension", "value_head_dimension", "trace_width",
                               "action_heads"):
                if getattr(args, destination) < 0:
                    parser.error(f"{destination} must be nonnegative (0 selects automatic value)")
                continue
            if kind is int and destination != "seed" and getattr(args, destination) < 1:
                parser.error(f"{destination.replace('_', '-')} must be positive")
    trace_dimension = args.trace_width or args.dimension * args.summary_tokens
    if (args.action_head_dimension or trace_dimension) % (args.action_heads or args.trace_heads):
        parser.error("Action head dimension must be divisible by action-heads "
                     "(or inherited trace-heads)")
    if args.dimension % args.heads:
        parser.error("Scene dimension must be divisible by heads")
    if args.trace_backend not in ("sdpa", "gdn2"):
        parser.error("Trace backend must be sdpa or gdn2")
    if args.trace_backend == "sdpa" and (
        trace_dimension % args.trace_heads or (trace_dimension // args.trace_heads) % 2
    ):
        parser.error("Trace dimension must be divisible by trace-heads with an even head dimension")
    for key in ("eval_workers", "eval_batch_size", "eval_games", "eval_every_epochs",
                "eval_rounds_per_epoch",
                "eval_max_actions"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.eval_decision_mode not in ("greedy", "sample"):
        parser.error("eval-decision-mode must be greedy or sample")
    if args.eval_precision not in ("inherit", "fp32", "bf16"):
        parser.error("eval-precision must be inherit, fp32 or bf16")
    if not 0 <= args.eval_ascension <= 10 or not 0 <= args.eval_seed < 2**32:
        parser.error("evaluation ascension must be in [0, 10] and seed in [0, 2**32)")
    if any(not math.isfinite(v) or v <= 0 for v in (args.eval_timeout, args.eval_request_timeout)):
        parser.error("evaluation timeouts must be finite and positive")
    if args.architecture != "scene-trace":
        parser.error("only scene-trace architecture is supported")
    if args.precision not in ("fp32", "bf16"):
        parser.error("precision must be fp32 or bf16")
    if args.optimizer not in ("adamw", "muon") or args.device not in ("cpu", "mps", "cuda"):
        parser.error("invalid optimizer or device")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.checkpoint_every_steps < 0:
        parser.error("checkpoint-every-steps must be nonnegative")
    if args.checkpoint_keep_last < 1:
        parser.error("checkpoint-keep-last must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.muon_lr)):
        parser.error("learning rates must be finite and positive")
    if not math.isfinite(args.value_loss_weight) or args.value_loss_weight < 0:
        parser.error("value-loss-weight must be finite and nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if args.muon_adjust_lr_fn not in ("original", "match_rms_adamw"):
        parser.error("invalid muon-adjust-lr-fn")
    if args.lr_schedule not in ("constant", "cosine"):
        parser.error("invalid lr-schedule")
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.min_lr_ratio <= 1:
        parser.error("warmup-ratio must be in [0, 1); min-lr-ratio must be in [0, 1]")
    if not 0 <= args.muon_momentum < 1:
        parser.error("muon-momentum must be in [0, 1)")
    return args
