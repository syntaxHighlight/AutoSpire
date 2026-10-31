"""Scene/Trace training options and YAML validation."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from yaml.nodes import MappingNode  # type: ignore[import-untyped]

from training.config_schema import CANONICAL_FIELDS, CONFIG_DEFAULTS, ENUMS

DEFAULT_CONFIG = Path("configs/train/flow-iql.yaml")
TENSORBOARD_MIGRATION = 'remove logging.tensorboard; TensorBoard support has been removed'
LOADER_BACKEND_MIGRATION = ('remove training.loader.backend; CPU preparation uses threads '
                            '(training.loader.workers=0 disables prefetch)')
RENAMED_FIELDS = {
    'model.scene.query_layers': 'model.scene.layers',
    'runtime.scene_batching.max_entity_slots': 'runtime.scene_batching.max_entities',
    'training.batching.max_padded_tokens': 'training.batching.max_padded_events',
    'training.batching.length_bucket_size': 'training.batching.length_sort_window',
}


def compilation_signature(args: argparse.Namespace) -> dict[str, object]:
    """Execution policy, independent of model weights and saved optimizer state."""
    return {"mode": args.compile_mode, "modules": args.compile_modules.split(',')}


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


def _validate_field(field: str, value: object, destination: str, kind: type) -> object:
    """Validate typed YAML and CLI values at their shared input boundary."""
    if destination == "eval_ascensions":
        if (not isinstance(value, list) or not value
                or any(type(item) is not int or not 0 <= item <= 10 for item in value)):
            raise ValueError(f"Invalid value for {field}: expected a nonempty list of integers in [0, 10]")
        if len(value) != len(set(value)):
            raise ValueError(f"Invalid value for {field}: ascensions must not contain duplicates")
        return value
    valid = type(value) is kind
    if kind is float:
        valid = (type(value) in (int, float) and isinstance(value, (int, float))
                 and math.isfinite(value))
    if not valid:
        expected = kind.__name__
        raise ValueError(f"Invalid type for {field}: expected {expected}")
    if destination in ENUMS and value not in ENUMS[destination]:
        raise ValueError(f"Invalid value for {field}: expected "
                         f"{', '.join(ENUMS[destination])}")
    if destination == 'compile_modules':
        assert isinstance(value, str)
        names = [name.strip() for name in value.split(',')]
        if (not names or any(name not in {'scene', 'trace', 'flow'} for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('runtime.compile.modules requires unique scene, trace, flow names')
        return ','.join(names)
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
            if field == 'logging.tensorboard':
                raise ValueError(TENSORBOARD_MIGRATION)
            if field == 'training.loader.backend':
                raise ValueError(LOADER_BACKEND_MIGRATION)
            if field in RENAMED_FIELDS:
                raise ValueError(f'replace {field} with {RENAMED_FIELDS[field]}')
            if field not in CANONICAL_FIELDS:
                if any(path.startswith(field + ".") for path in CANONICAL_FIELDS):
                    if not isinstance(value, dict):
                        raise ValueError(f"Invalid mapping for {field}")
                    read_mapping(value, field)
                    continue
                raise ValueError(f"Unknown configuration field: {field}")
            destination, kind = CANONICAL_FIELDS[field]
            if destination in sources:
                raise ValueError(f"Duplicate configuration aliases: {sources[destination]} "
                                 f"and {field}")
            sources[destination] = field
            defaults[destination] = _validate_field(field, value, destination, kind)

    read_mapping(raw)
    _validate_ascension_fields(defaults)
    accumulation = ("accumulation_mode", "accumulation_target")
    if any(key in defaults for key in accumulation):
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
    """Export the exact canonical configuration accepted by YAML and --set."""
    result: dict[str, dict[str, Any]] = {}

    def put(path: str, value: object) -> None:
        parts = path.split(".")
        section = result.setdefault(parts[0], {})
        for part in parts[1:-1]:
            section = section.setdefault(part, {})
        section[parts[-1]] = str(value) if isinstance(value, Path) else value

    for path, (destination, _) in CANONICAL_FIELDS.items():
        if destination.startswith("accumulation_"):
            continue
        if destination == "eval_ascension" and args.eval_ascensions is not None:
            continue
        if destination == "eval_ascensions" and args.eval_ascensions is None:
            continue
        put(path, getattr(args, destination))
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
        if field == 'logging.tensorboard':
            raise ValueError(TENSORBOARD_MIGRATION)
        if field == 'training.loader.backend':
            raise ValueError(LOADER_BACKEND_MIGRATION)
        if field in RENAMED_FIELDS:
            raise ValueError(f'replace {field} with {RENAMED_FIELDS[field]}')
        if field not in CANONICAL_FIELDS:
            raise ValueError(f"Unknown canonical configuration field: {field}")
        destination, kind = CANONICAL_FIELDS[field]
        value: object = yaml.load(text, Loader=ConfigLoader)
        # YAML 1.1 treats these ordinary strings as booleans. String fields
        # retain their literal spelling, including the data JIT mode 'off'.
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
    modes.add_argument("--evaluate", action="store_true",
                       help="Evaluate a saved checkpoint on the offline development set only")
    modes.add_argument("--evaluate-games", action="store_true",
                       help="Evaluate a saved checkpoint in native games only")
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
    if not math.isfinite(args.cache_limit_gib) or args.cache_limit_gib < 0:
        parser.error('runtime.cache_limit_gib must be finite and nonnegative')
    soft, hard = args.memory_guard_soft_gib, args.memory_guard_hard_gib
    if (not all(math.isfinite(value) for value in (soft, hard))
            or not (soft == hard == 0 or 0 < soft < hard)):
        parser.error('memory_guard requires 0 < soft_gib < hard_gib, or both zero to disable')
    if args.memory_guard_cleanup_cooldown_updates < 0:
        parser.error('memory_guard.cleanup_cooldown_updates must be nonnegative')
    if args.memory_guard_max_restarts < 0:
        parser.error('memory_guard.max_restarts must be nonnegative')
    if not (0 < args.iql_tau < 1 and 0 <= args.iql_gamma <= 1
            and 0 < args.iql_ema_rate <= 1):
        parser.error('invalid IQL expectile, discount or EMA rate')
    if not (1 <= args.bc_epochs <= 4 and args.mc_epochs in (0, 1) and 1 <= args.joint_epochs <= 4):
        parser.error('Flow/IQL stages require BC/joint epochs in [1,4] and MC epochs in [0,1]')
    if any(not math.isfinite(value) or value < 0 for value in
           (args.q_loss_weight, args.flow_loss_weight)):
        parser.error('Flow and Q loss weights must be finite and nonnegative')
    if args.smoke and (args.dry_run or args.evaluate or args.evaluate_games):
        parser.error('--smoke is a training mode')
    if args.measure_warmup < 0:
        parser.error("measure-warmup must be nonnegative")
    if args.measure_steps < 1:
        parser.error("measure-steps must be positive")
    if not math.isfinite(args.measure_memory_interval_ms) or args.measure_memory_interval_ms <= 0:
        parser.error("measure-memory-interval-ms must be finite and positive")
    if args.checkpoint is not None and not (args.evaluate or args.evaluate_games):
        parser.error("--checkpoint is only supported with --evaluate or --evaluate-games")
    if (resume is not None or args.resume) and any((
        args.status, args.analyze, args.measure, args.evaluate, args.evaluate_games,
        args.dashboard, args.inspect,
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
    if not args.transition_sidecar:
        args.transition_sidecar = str(args.dataset / 'transitions-v1.json')
    args.output = Path(args.output) if args.output is not None else args.dataset
    nonnegative = {"bucket_size", "batch_tokens", "accumulation_tokens", "data_workers", "mc_epochs"}
    signed = {"seed", "split_seed", "eval_seed", "eval_ascension", "dashboard_port",
              "checkpoint_every_steps", "memory_guard_cleanup_cooldown_updates",
              "memory_guard_max_restarts"}
    for destination, kind in CANONICAL_FIELDS.values():
        if kind is not int or destination in signed or destination.startswith("accumulation_"):
            continue
        value = getattr(args, destination)
        if value < (0 if destination in nonnegative else 1):
            parser.error(f"{destination} must be {'nonnegative' if destination in nonnegative else 'positive'}")
    if args.accumulation_steps < 1 or args.accumulation_tokens < 0:
        parser.error("invalid accumulation budget")
    if args.dimension % args.heads or args.flow_dimension % args.flow_heads:
        parser.error("MLX attention widths must be divisible by heads")
    if not 0 <= args.split_seed < 2**32:
        parser.error("split seed must be in [0, 2**32)")
    for key in ("eval_workers", "eval_batch_size", "eval_games", 'eval_action_limit',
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
    if args.precision not in ("fp32", "bf16"):
        parser.error("precision must be fp32 or bf16")
    if args.optimizer not in ("adamw", "muon") or args.device not in ("cpu", "gpu"):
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
    if not math.isfinite(args.advantage_temperature) or args.advantage_temperature <= 0:
        parser.error("advantage temperature must be finite and positive")
    if (not all(math.isfinite(value) for value in (
            args.advantage_min_weight, args.advantage_max_weight))
            or not 0 < args.advantage_min_weight <= 1 <= args.advantage_max_weight):
        parser.error("advantage weights must satisfy 0 < min_weight <= 1 <= max_weight")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if args.lr_schedule not in ("constant", "cosine"):
        parser.error("invalid lr-schedule")
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.min_lr_ratio <= 1:
        parser.error("warmup-ratio must be in [0, 1); min-lr-ratio must be in [0, 1]")
    if not 0 <= args.muon_momentum < 1:
        parser.error("muon-momentum must be in [0, 1)")
    return args
