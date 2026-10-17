"""Validated imitation configuration and its model definition."""

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from autospire.encoding.tensors import Vocabulary
from autospire.policy.model import PolicyConfig

CONFIG_FIELDS: dict[str, dict[str, tuple[str, type]]] = {
    "model": {key: (key, int) for key in (
        "dimension", "scene_layers", "trace_layers", "heads",
        "max_entities", "max_action_tokens", "summary_tokens", "max_trace_tokens", "scene_loops",
        "trace_loops",
        "identity_embedding_dim", "category_embedding_dim", "number_embedding_dim",
    )},
    "trace": {"architecture": ("architecture", str),
              "accumulation_steps": ("accumulation_steps", int)},
    "optimizer": {
        "name": ("optimizer", str), "adamw_lr": ("lr", float),
        "muon_lr": ("muon_lr", float), "muon_momentum": ("muon_momentum", float),
        "muon_adjust_lr_fn": ("muon_adjust_lr_fn", str),
        "weight_decay": ("weight_decay", float),
    },
    "schedule": {
        "name": ("lr_schedule", str), "warmup_ratio": ("warmup_ratio", float),
        "min_lr_ratio": ("min_lr_ratio", float),
    },
    "training": {
        "epochs": ("epochs", int), "batch_size": ("batch_size", int),
        "seed": ("seed", int), "device": ("device", str), "threads": ("threads", int),
    },
    "compilation": {
        "enabled": ("compile", bool), "backend": ("compile_backend", str),
    },
    "data": {
        "dataset": ("dataset", str),
        "shuffle_buffer": ("shuffle_buffer", int),
        "shuffle_mode": ("shuffle_mode", str),
        "validation_fraction": ("validation_fraction", float),
        "split_seed": ("split_seed", int),
        "allow_vocabulary_exclusions": ("allow_vocabulary_exclusions", bool),
    },
    "cache": {
        "enabled": ("preflight_cache", bool),
        "directory": ("cache_directory", str),
        "rebuild": ("rebuild_cache", bool),
        "workers": ("cache_workers", int),
    },
    "checkpoint": {
        "every_steps": ("checkpoint_every_steps", int),
        "every_epoch": ("checkpoint_every_epoch", bool),
        "keep_last": ("checkpoint_keep_last", int),
        "resume": ("resume", str),
    },
    "output": {"directory": ("output", str)},
    "logging": {
        "tensorboard": ("tensorboard", bool), "log_every": ("log_every", int),
        "trackio": ("trackio", bool), "probe_every": ("probe_every", int),
        "dashboard": ("dashboard", bool), "diagnostics": ("diagnostics", bool),
        "probe_samples": ("probe_samples", int),
    },
}


class ConfigLoader(yaml.SafeLoader):
    """Safe YAML with duplicate keys rejected, including nested mappings."""


def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Invalid or duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


ConfigLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping,
)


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
    config = {
        section: {
            key: str(value) if isinstance(value, Path) else value
            for key, (destination, _) in fields.items()
            for value in [getattr(args, destination)]
        }
        for section, fields in CONFIG_FIELDS.items()
    }
    return config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("legacy", "scene-trace"), default="legacy")
    parser.add_argument("--summary-tokens", type=int, default=4)
    parser.add_argument("--scene-loops", type=int, default=1,
                        help="Repeat the shared Scene encoder stack this many times")
    parser.add_argument("--trace-loops", type=int, default=1,
                        help="Repeat the shared causal Trace stack this many times")
    parser.add_argument("--max-trace-tokens", type=int, default=32768)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                        help="Compile encoder/decoder in place; first execution includes compilation")
    parser.add_argument("--compile-backend", choices=("inductor", "aot_eager"), default="inductor")
    parser.add_argument("--preflight-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-directory", default="")
    parser.add_argument("--cache-workers", type=int, default=0,
                        help="Preflight processes; 0 selects up to 8 CPU workers")
    parser.add_argument("--rebuild-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--checkpoint-every-steps", type=int, default=100)
    parser.add_argument("--checkpoint-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-keep-last", type=int, default=2)
    parser.add_argument("--resume", default="", help="Checkpoint path or latest")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--allow-vocabulary-exclusions",
        action=argparse.BooleanOptionalAction, default=False,
        help="Explicitly exclude samples with unknown categories and report their counts",
    )
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--identity-embedding-dim", type=int, default=8)
    parser.add_argument("--category-embedding-dim", type=int, default=8)
    parser.add_argument("--number-embedding-dim", type=int, default=8)
    parser.add_argument("--scene-layers", type=int, default=2)
    parser.add_argument("--trace-layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--max-entities", type=int, default=4096)
    parser.add_argument("--max-action-tokens", type=int, default=512)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-adjust-lr-fn", choices=("original", "match_rms_adamw"),
                        default="original")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--continue-training", action="store_true",
                        help="Resume at an epoch boundary with a new constant learning rate")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="Output directory; defaults to dataset")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=int, default=256)
    parser.add_argument("--shuffle-mode", choices=("buffered", "global"), default="buffered")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--trackio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dashboard", action=argparse.BooleanOptionalAction, default=True,
                        help="Start the local dashboard when Trackio is enabled")
    parser.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=False,
                        help="Record detailed per-layer, per-action and prediction diagnostics")
    parser.add_argument("--probe-every", type=int, default=250)
    parser.add_argument("--probe-samples", type=int, default=64)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        try:
            parser.set_defaults(**load_config(preliminary.config))
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
    args = parser.parse_args(argv)
    if args.continue_training and (not args.resume or args.lr_schedule != "constant"):
        parser.error("--continue-training requires --resume and --lr-schedule constant")
    if args.dataset is None:
        parser.error("--dataset or data.dataset is required")
    args.dataset = Path(args.dataset)
    args.output = Path(args.output) if args.output is not None else args.dataset
    if args.optimizer not in ("adamw", "muon") or args.device not in ("cpu", "mps", "cuda"):
        parser.error("invalid optimizer or device")
    if args.compile_backend not in ("inductor", "aot_eager"):
        parser.error("compile-backend must be inductor or aot_eager")
    if args.cache_workers < 0:
        parser.error("cache-workers must be nonnegative")
    if args.threads < 1 or args.log_every < 1 or not 0 <= args.seed < 2**32:
        parser.error("threads/log-every must be positive; seed must be in [0, 2**32)")
    if args.probe_every < 0 or args.probe_samples < 1:
        parser.error("probe-every must be nonnegative; probe-samples must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")
    if not 0 <= args.split_seed < 2**32:
        parser.error("split-seed must be in [0, 2**32)")
    if args.checkpoint_every_steps < 0 or args.checkpoint_keep_last < 1:
        parser.error("checkpoint-every-steps must be nonnegative; keep-last must be positive")
    if args.shuffle_buffer < 1:
        parser.error("shuffle-buffer must be positive")
    if args.shuffle_mode not in ("buffered", "global"):
        parser.error("shuffle-mode must be buffered or global")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.muon_lr)):
        parser.error("learning rates must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if args.muon_adjust_lr_fn not in ("original", "match_rms_adamw"):
        parser.error("invalid muon-adjust-lr-fn")
    if args.lr_schedule not in ("constant", "cosine"):
        parser.error("invalid lr-schedule")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("warmup-ratio must be in [0, 1)")
    if not 0 <= args.min_lr_ratio <= 1:
        parser.error("min-lr-ratio must be in [0, 1]")
    if not 0 <= args.muon_momentum < 1:
        parser.error("muon-momentum must be in [0, 1)")
    if args.architecture not in ("legacy", "scene-trace"):
        parser.error("invalid architecture")
    if args.scene_loops < 1:
        parser.error("scene-loops must be positive")
    if args.architecture == "legacy" and args.scene_loops != 1:
        parser.error("scene-loops other than 1 requires scene-trace")
    if args.trace_loops < 1:
        parser.error("trace-loops must be positive")
    if args.architecture == "legacy" and args.trace_loops != 1:
        parser.error("trace-loops other than 1 requires scene-trace")
    if min(args.summary_tokens, args.max_trace_tokens, args.accumulation_steps) < 1:
        parser.error("trace capacities and accumulation-steps must be positive")
    if args.architecture == "legacy" and args.accumulation_steps != 1:
        parser.error("accumulation-steps currently requires scene-trace")
    # Validate model dimensions before loading the dataset.
    model_config(args)
    return args


def model_config(args: argparse.Namespace, vocabulary: Vocabulary | None = None) -> PolicyConfig:
    return PolicyConfig(
        vocabulary=vocabulary, dimension=args.dimension,
        encoder_layers=args.scene_layers, decoder_layers=args.trace_layers,
        heads=args.heads, max_entities=args.max_entities,
        max_action_tokens=args.max_action_tokens,
        identity_embedding_dim=args.identity_embedding_dim,
        category_embedding_dim=args.category_embedding_dim,
        number_embedding_dim=args.number_embedding_dim,
    )
