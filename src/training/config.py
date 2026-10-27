"""Scene/Trace training options and YAML validation."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from yaml.nodes import MappingNode  # type: ignore[import-untyped]

from training.config_schema import (
    AUTO_DESTINATIONS,
    CANONICAL_PATHS,
    CONFIG_DEFAULTS,
    ENUMS,
    FLOW_CONFIG_DESTINATIONS,
    FLOW_UNUSED_DESTINATIONS,
)
from training.runtime import validate_mps_options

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
        "identity_embedding_dim", "category_embedding_dim", "number_embedding_dim",
        "attribute_dimension",
        "gdn2_heads", "gdn2_key_dimension", "gdn2_value_dimension", "gdn2_chunk_size",
        "crystal_channels", "action_head_dimension", "value_head_dimension", "action_heads",
    )} | {"trace_backend": ("trace_backend", str), 'action_mode': ('action_mode', str),
          'flow_layers': ('flow_layers', int), 'flow_steps': ('flow_steps', int),
          'flow_beam_width': ('flow_beam_width', int), 'flow_schedule': ('flow_schedule', str)},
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
        'workflow': ('workflow', str), 'bc_epochs': ('bc_epochs', int),
        'mc_epochs': ('mc_epochs', int), 'joint_epochs': ('joint_epochs', int),
        'iql_tau': ('iql_tau', float), 'iql_gamma': ('iql_gamma', float),
        'iql_ema_rate': ('iql_ema_rate', float), 'q_loss_weight': ('q_loss_weight', float),
        'flow_loss_weight': ('flow_loss_weight', float),
        "epochs": ("epochs", int), "batch_size": ("batch_size", int),
        "data_workers": ("data_workers", int),
        "data_backend": ("data_backend", str),
        "data_jit": ("data_jit", str),
        "prefetch_factor": ("prefetch_factor", int),
        "scene_batch_size": ("scene_batch_size", int),
        "scene_entity_slots": ("scene_entity_slots", int),
        "scene_attention_cells": ("scene_attention_cells", int),
        "seed": ("seed", int), "device": ("device", str), "threads": ("threads", int),
        "value_loss_weight": ("value_loss_weight", float),
        "value_loss_kind": ("value_loss_kind", str),
        "advantage_enabled": ("advantage_enabled", bool),
        "advantage_warmup_epochs": ("advantage_warmup_epochs", float),
        "advantage_ramp_epochs": ("advantage_ramp_epochs", float),
        "advantage_temperature": ("advantage_temperature", float),
        "advantage_min_weight": ("advantage_min_weight", float),
        "advantage_max_weight": ("advantage_max_weight", float),
        "activation_checkpointing": ("activation_checkpointing", bool),
        "precision": ("precision", str),
        "compile_query_head": ("compile_query_head", bool),
        "compile_targets": ("compile_targets", list),
    },
    "data": {"dataset": ("dataset", str), "catalog": ("catalog", str),
             'transitions': ('transition_sidecar', str),
             "validation_fraction": ("validation_fraction", float),
             "split_seed": ("split_seed", int)},
    "checkpoint": {"every_steps": ("checkpoint_every_steps", int),
                   "keep_last": ("checkpoint_keep_last", int),
                   "every_epoch": ("checkpoint_every_epoch", bool), "resume": ("resume", str)},
    "output": {"directory": ("output", str)},
    "logging": {"tensorboard": ("tensorboard", bool), "trackio": ("trackio", bool),
                "live_dashboard": ("live_dashboard", bool),
                "trackio_project": ("trackio_project", str),
                "trackio_directory": ("trackio_directory", str),
                "dashboard_host": ("dashboard_host", str),
                "dashboard_port": ("dashboard_port", int)},
    "evaluation": {
        'offline_action_limit': ('eval_action_limit', int),
        "enabled": ("eval_enabled", bool), "every_epochs": ("eval_every_epochs", int),
        "rounds_per_epoch": ("eval_rounds_per_epoch", int),
        "workers": ("eval_workers", int), "games_per_character": ("eval_games", int),
        "batch_size": ("eval_batch_size", int),
        "batch_wait_ms": ("eval_batch_wait_ms", float),
        "decision_mode": ("eval_decision_mode", str),
        "precision": ("eval_precision", str),
        "ascension": ("eval_ascension", int), "ascensions": ("eval_ascensions", list),
        "seed": ("eval_seed", int),
        "engine": ("eval_engine", str), "dotnet": ("eval_dotnet", str),
        "max_actions": ("eval_max_actions", int),
        "timeout_seconds": ("eval_timeout", float),
        "request_timeout_seconds": ("eval_request_timeout", float),
    },
}


DEFAULT_CONFIG = Path("configs/train/scene-trace-20m.yaml")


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


def _canonical_fields() -> dict[str, tuple[str, type]]:
    fields: dict[str, tuple[str, type]] = {}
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
    fields["runtime.scene_attention"] = ("scene_attention", str)
    fields["runtime.inference_cache_directory"] = ("inference_cache_directory", str)
    for destination, kind in (('memory_guard_soft_gib', float), ('memory_guard_hard_gib', float),
                              ('memory_guard_cleanup_cooldown_updates', int),
                              ('memory_guard_max_restarts', int)):
        fields[CANONICAL_PATHS[destination]] = (destination, kind)
    fields["training.accumulation.mode"] = ("accumulation_mode", str)
    fields["training.accumulation.target"] = ("accumulation_target", int)
    return fields


CANONICAL_FIELDS = _canonical_fields()
FIELD_PATHS = {f"{section}.{key}": spec
               for section, values in LEGACY_CONFIG_FIELDS.items()
               for key, spec in values.items()} | CANONICAL_FIELDS


def _validate_field(field: str, value: object, destination: str, kind: type) -> object:
    """Validate typed YAML and CLI values at their shared input boundary."""
    if destination == "inference_cache_directory":
        if value is None or isinstance(value, str) and value.strip():
            return value
        raise ValueError(f"Invalid value for {field}: expected a nonempty string or null")
    if destination == "eval_ascensions":
        if (not isinstance(value, list) or not value
                or any(type(item) is not int or not 0 <= item <= 10 for item in value)):
            raise ValueError(f"Invalid value for {field}: expected a nonempty list of integers in [0, 10]")
        if len(value) != len(set(value)):
            raise ValueError(f"Invalid value for {field}: ascensions must not contain duplicates")
        return value
    if destination == "compile_targets":
        return _compile_targets(value)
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
    return value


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
            defaults[destination] = _validate_field(field, value, destination, kind)

    read_mapping(raw)
    _validate_ascension_fields(defaults)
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


def _validate_ascension_fields(values: dict[str, Any]) -> None:
    if "eval_ascension" in values and "eval_ascensions" in values:
        raise ValueError("evaluation.ascension and evaluation.ascensions cannot both be specified")


def resolved_config(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Export only the canonical hierarchy, retaining automatic derived widths."""
    result: dict[str, dict[str, Any]] = {}

    def put(path: str, value: object) -> None:
        parts = path.split(".")
        section = result.setdefault(parts[0], {})
        for part in parts[1:-1]:
            section = section.setdefault(part, {})
        section[parts[-1]] = str(value) if isinstance(value, Path) else value

    put("runtime.scene_attention", args.scene_attention)
    put("runtime.inference_cache_directory", args.inference_cache_directory)
    for destination in ('memory_guard_soft_gib', 'memory_guard_hard_gib',
                        'memory_guard_cleanup_cooldown_updates', 'memory_guard_max_restarts'):
        put(CANONICAL_PATHS[destination], getattr(args, destination))
    for section, fields in LEGACY_CONFIG_FIELDS.items():
        for key, (destination, _) in fields.items():
            if args.workflow != 'flow-iql' and destination in FLOW_CONFIG_DESTINATIONS:
                continue
            if args.workflow == 'flow-iql' and destination in FLOW_UNUSED_DESTINATIONS:
                continue
            if destination in ("compile_query_head", "accumulation_tokens", "accumulation_steps"):
                continue
            if destination == "eval_ascension" and args.eval_ascensions is not None:
                continue
            if destination == "eval_ascensions" and args.eval_ascensions is None:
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


def _set_overrides(assignments: Sequence[str]) -> dict[str, object]:
    """Parse canonical leaf assignments through the same YAML field validation."""
    overrides: dict[str, object] = {}
    for assignment in assignments:
        field, separator, text = assignment.partition("=")
        if not separator:
            raise ValueError("--set requires canonical.path=YAML-value")
        if field not in CANONICAL_FIELDS:
            raise ValueError(f"Unknown canonical configuration field: {field}")
        destination, kind = CANONICAL_FIELDS[field]
        value: object = yaml.load(text, Loader=ConfigLoader)
        # YAML 1.1 treats these ordinary strings as booleans. String fields
        # retain their literal spelling, including the loader backend 'off'.
        if kind is str and text.lower() in ("on", "off", "yes", "no"):
            value = text
        overrides[destination] = _validate_field(field, value, destination, kind)
    return overrides


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="PATH=VALUE", help="Override a canonical configuration leaf with YAML")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--status", action="store_true", help="Read saved results without training")
    modes.add_argument("--analyze", action="store_true", help="Report exact model and optimizer sizes")
    modes.add_argument("--measure", action="store_true", help="Measure one full trajectory update")
    modes.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint in sts2cli")
    modes.add_argument("--dashboard", action="store_true", help="Open the local Trackio dashboard")
    modes.add_argument("--inspect", action="store_true", help="Export the model graph and open Netron")
    modes.add_argument('--dry-run', action='store_true', help='Validate Flow/IQL identities without training')
    parser.add_argument('--smoke', action='store_true',
                        help='Run one bounded update per Flow/IQL stage in output/smoke')
    parser.add_argument("--inspect-view", choices=("combined", "modules", "operators"),
                        default="combined", help="Netron graph view (default: combined)")
    parser.add_argument("--export-only", action="store_true",
                        help="With --inspect, save the graph without starting Netron")
    parser.add_argument("--inspect-port", type=int, default=8081,
                        help="Local Netron port (default: 8081)")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for independent evaluation")
    parser.add_argument("--measure-warmup", type=int, default=1,
                        help="Warmup updates before --measure timing")
    parser.add_argument("--measure-steps", type=int, default=3,
                        help="Timed full-trajectory updates for --measure")
    parser.add_argument("--measure-memory-interval-ms", type=float, default=10.0,
                        help="Memory sampling interval in milliseconds for --measure")
    parser.add_argument("--resume", nargs="?", const="latest", default=None,
                        help="Resume a checkpoint path, or the latest complete checkpoint")
    args = parser.parse_args(argv)
    resume = args.resume
    supplied = {argument.split("=", 1)[0] for argument in argv}
    measure_options = {"--measure-warmup", "--measure-steps", "--measure-memory-interval-ms"}
    inspect_options = {"--inspect-view", "--inspect-port", "--export-only"}
    if not args.measure and supplied & measure_options:
        parser.error("measure options are only supported with --measure")
    if not args.inspect and supplied & inspect_options:
        parser.error("inspect options are only supported with --inspect")
    try:
        overrides = _set_overrides(args.overrides)
        if (args.config is None and "dataset" not in overrides
                and not (args.status and "output" in overrides)):
            args.config = DEFAULT_CONFIG
        defaults = CONFIG_DEFAULTS.copy()
        configured = load_config(args.config) if args.config is not None else {}
        _validate_ascension_fields(configured | overrides)
        defaults.update(configured)
        if "accumulation_mode" in overrides or "accumulation_target" in overrides:
            mode: object = "tokens" if defaults["accumulation_tokens"] else "microbatches"
            target = defaults["accumulation_tokens"] or defaults["accumulation_steps"]
            mode = overrides.pop("accumulation_mode", mode)
            target = overrides.pop("accumulation_target", target)
            if not isinstance(target, int) or target < 1:
                raise ValueError("training.accumulation.target must be positive")
            defaults["accumulation_tokens"] = target if mode == "tokens" else 0
            defaults["accumulation_steps"] = target if mode == "microbatches" else 1
        defaults.update(overrides)
        if "compile_targets" in overrides:
            defaults["compile_query_head"] = False
        if resume is not None:
            defaults["resume"] = resume
        for destination, value in defaults.items():
            setattr(args, destination, value)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if not 0 <= args.validation_fraction < 1:
        parser.error("data.validation_fraction must be in [0, 1)")
    if args.data_jit not in ("off", "numba"):
        parser.error("data-jit must be off or numba")
    soft, hard = args.memory_guard_soft_gib, args.memory_guard_hard_gib
    if (not all(math.isfinite(value) for value in (soft, hard))
            or not (soft == hard == 0 or 0 < soft < hard)):
        parser.error('memory_guard requires 0 < soft_gib < hard_gib, or both zero to disable')
    if args.memory_guard_cleanup_cooldown_updates < 0:
        parser.error('memory_guard.cleanup_cooldown_updates must be nonnegative')
    if args.memory_guard_max_restarts < 0:
        parser.error('memory_guard.max_restarts must be nonnegative')
    if hard and args.workflow != 'flow-iql':
        parser.error('memory_guard is supported only by training.workflow=flow-iql')
    if args.workflow == 'flow-iql':
        if args.action_mode != 'flow' or not args.transition_sidecar:
            parser.error('flow-iql requires model.action_head.mode=flow and data.transitions')
        if not (0 < args.iql_tau < 1 and 0 <= args.iql_gamma <= 1
                and 0 < args.iql_ema_rate <= 1):
            parser.error('invalid IQL expectile, discount or EMA rate')
        if not (1 <= args.bc_epochs <= 4 and args.mc_epochs == 1 and 1 <= args.joint_epochs <= 4):
            parser.error('Flow/IQL stages require BC/joint epochs in [1,4] and one MC epoch')
        if any(not math.isfinite(value) or value < 0 for value in
               (args.q_loss_weight, args.flow_loss_weight)):
            parser.error('Flow and Q loss weights must be finite and nonnegative')
    elif args.dry_run or args.smoke or args.action_mode == 'flow':
        parser.error('Flow mode, --dry-run and --smoke require training.workflow=flow-iql')
    if args.smoke and (args.dry_run or args.evaluate):
        parser.error('--smoke is a training mode')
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
    if args.checkpoint is not None and not args.evaluate:
        parser.error("--checkpoint is only supported with --evaluate")
    if (resume is not None or args.resume) and any((
        args.status, args.analyze, args.measure, args.evaluate, args.dashboard, args.inspect,
    )):
        parser.error("--resume is only supported when training")
    if args.export_only and not args.inspect:
        parser.error("--export-only is only supported with --inspect")
    if not 1 <= args.inspect_port <= 65535:
        parser.error("inspect-port must be in [1, 65535]")
    if not 1 <= args.dashboard_port <= 65535 or not args.trackio_project.strip():
        parser.error("valid dashboard port and nonempty Trackio project are required")
    if not args.dashboard_host or any(character.isspace() for character in args.dashboard_host):
        parser.error("dashboard host must be nonempty and contain no whitespace")
    if args.dashboard:
        return args
    if args.status:
        if args.output is None and args.dataset is None:
            parser.error("--status requires an output directory")
        args.output = Path(args.output if args.output is not None else args.dataset)
        if not args.output.is_dir():
            parser.error(f"Experiment directory does not exist: {args.output}")
        return args
    if args.dataset is None:
        parser.error("data.dataset is required (use --config or --set)")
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
                'eval_action_limit',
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
    if not math.isfinite(args.eval_batch_wait_ms) or args.eval_batch_wait_ms < 0:
        parser.error("evaluation batch_wait_ms must be finite and nonnegative")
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
    if args.value_loss_kind not in ("huber", "mse"):
        parser.error("value-loss-kind must be huber or mse")
    if any(not math.isfinite(value) or value < 0 for value in (
            args.advantage_warmup_epochs, args.advantage_ramp_epochs)):
        parser.error("advantage warmup/ramp epochs must be finite and nonnegative")
    if not math.isfinite(args.advantage_temperature) or args.advantage_temperature <= 0:
        parser.error("advantage temperature must be finite and positive")
    if (not all(math.isfinite(value) for value in (
            args.advantage_min_weight, args.advantage_max_weight))
            or not 0 < args.advantage_min_weight <= 1 <= args.advantage_max_weight):
        parser.error("advantage weights must satisfy 0 < min_weight <= 1 <= max_weight")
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
