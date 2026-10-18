"""Scene/Trace training options and YAML validation."""

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from yaml.nodes import MappingNode  # type: ignore[import-untyped]

CONFIG_FIELDS: dict[str, dict[str, tuple[str, type]]] = {
    "model": {key: (key, int) for key in (
        "dimension", "scene_layers", "trace_layers", "heads", "max_entities",
        "max_action_tokens", "summary_tokens", "max_trace_tokens", "scene_loops", "trace_loops",
    )},
    "trace": {"architecture": ("architecture", str),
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
        "seed": ("seed", int), "device": ("device", str), "threads": ("threads", int),
    },
    "data": {"dataset": ("dataset", str), "validation_fraction": ("validation_fraction", float),
             "split_seed": ("split_seed", int)},
    "checkpoint": {"every_steps": ("checkpoint_every_steps", int),
                   "every_epoch": ("checkpoint_every_epoch", bool), "resume": ("resume", str)},
    "output": {"directory": ("output", str)},
    "logging": {"tensorboard": ("tensorboard", bool)},
}


DEFAULT_CONFIG = Path("configs/train/scene-trace.yaml")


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


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.load(path.read_text(), Loader=ConfigLoader)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    defaults: dict[str, Any] = {}
    for section, values in raw.items():
        if section not in CONFIG_FIELDS or not isinstance(values, dict):
            raise ValueError(f"Unknown section or invalid mapping: {section}")
        for key, value in values.items():
            if key not in CONFIG_FIELDS[section]:
                raise ValueError(f"Unknown configuration field: {section}.{key}")
            destination, kind = CONFIG_FIELDS[section][key]
            valid = type(value) is kind
            if kind is float:
                valid = type(value) in (int, float) and math.isfinite(value)
            if not valid:
                raise ValueError(f"Invalid type for {section}.{key}: expected {kind.__name__}")
            defaults[destination] = value
    return defaults


def resolved_config(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    return {
        section: {key: str(value) if isinstance(value, Path) else value
                  for key, (destination, _) in fields.items()
                  for value in [getattr(args, destination)]}
        for section, fields in CONFIG_FIELDS.items()
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path, help="Directory containing trace-manifest.json")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to dataset")
    parser.add_argument("--status", action="store_true", help="Read saved results without training")
    parser.add_argument("--architecture", choices=("scene-trace",), default="scene-trace")
    for name, default in (
        ("dimension", 64), ("heads", 4), ("scene-layers", 2), ("trace-layers", 1),
        ("summary-tokens", 4), ("max-entities", 4096), ("max-action-tokens", 512),
        ("max-trace-tokens", 32768), ("scene-loops", 1), ("trace-loops", 1),
        ("accumulation-steps", 1), ("epochs", 8), ("batch-size", 1), ("threads", 4),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-adjust-lr-fn", choices=("original", "match_rms_adamw"),
                        default="original")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-every-steps", type=int, default=100)
    parser.add_argument("--checkpoint-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", nargs="?", const="latest", default="",
                        help="Resume a checkpoint path, or the latest complete checkpoint")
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
        for destination, kind in CONFIG_FIELDS[section].values():
            if kind is int and destination != "seed" and getattr(args, destination) < 1:
                parser.error(f"{destination.replace('_', '-')} must be positive")
    if args.dimension % args.heads or (args.dimension // args.heads) % 2:
        parser.error("dimension must be divisible by heads with an even head dimension for RoPE")
    if args.architecture != "scene-trace":
        parser.error("only scene-trace architecture is supported")
    if args.optimizer not in ("adamw", "muon") or args.device not in ("cpu", "mps", "cuda"):
        parser.error("invalid optimizer or device")
    if not 0 <= args.seed < 2**32 or not 0 <= args.split_seed < 2**32:
        parser.error("seed and split-seed must be in [0, 2**32)")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")
    if args.checkpoint_every_steps < 0:
        parser.error("checkpoint-every-steps must be nonnegative")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.muon_lr)):
        parser.error("learning rates must be finite and positive")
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
