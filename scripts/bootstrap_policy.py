"""Fit a configurable behavior-cloning baseline to checked replay segments."""

import argparse
import collections
import hashlib
import json
import math
import multiprocessing
import os
import random
import signal
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch
import yaml
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text
from torch.utils.tensorboard import SummaryWriter

from autospire.monitoring import DecisionMetrics, LocalMonitor, fixed_records, probe, sample_labels
from autospire.policy import PolicyConfig, PolicyModel
from autospire.preflight import (
    check_source,
    decode_record,
    initialize_worker,
    iter_covered_samples,
    read_records,
    read_samples,
    source_vocabulary,
)
from autospire.tensors import Vocabulary, collate


class TrainingUI:
    """One progress row and a bounded log panel; SIGINT waits for an atomic update."""
    def __init__(self):
        self.console = Console()
        self.progress = Progress(
            SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
            TextColumn("{task.completed:.0f}/{task.total}"), TimeElapsedColumn(),
        )
        self.task = self.progress.add_task("准备", total=None)
        self.messages = collections.deque(maxlen=6)
        self.live = Live(self.render(), console=self.console, refresh_per_second=4)
        self.stop_requested = False
        self.defer_interrupt = False

    def render(self):
        return Group(self.progress, Panel(Text("\n".join(self.messages)), title="训练日志"))

    def log(self, message):
        self.messages.append(message)
        self.live.update(self.render())

    def stage(self, label, total=None, completed=0):
        self.progress.reset(self.task, description=label, total=total, completed=completed)
        self.live.update(self.render())

    def track(self, source, label, total=None):
        self.stage(label, total)
        for item in source:
            yield item
            self.progress.advance(self.task)

    def interrupt(self, signum, frame):
        if self.stop_requested or not self.defer_interrupt:
            raise KeyboardInterrupt
        self.stop_requested = True
        self.log("收到 Ctrl+C，完成当前更新后保存并退出；再次按下将立即退出。")

    def __enter__(self):
        self.previous_handler = signal.signal(signal.SIGINT, self.interrupt)
        self.live.start()
        return self

    def __exit__(self, *exc):
        signal.signal(signal.SIGINT, self.previous_handler)
        self.live.stop()


def split_runs(rows, seed=42, validation_fraction=0.2):
    """Connected components prevent shared player OR seed crossing the split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    groups = []
    for row in rows:
        keys = {("player", row["player_group"]), ("seed", row["seed_hash"])}
        members = [row["run_hash"]]
        separate = []
        for group_keys, group_members in groups:
            if keys & group_keys:
                keys |= group_keys
                members += group_members
            else:
                separate.append((group_keys, group_members))
        # Existing components are disjoint, so one pass suffices.
        groups = separate + [(keys, members)]
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Need at least two independent player/seed groups")
    count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation = {run for _, members in groups[:count] for run in members}
    return validation, len(groups)


def eligible_rows(summaries):
    rows = [r for r in summaries if r["samples"] and not r.get("excluded")]
    if any(r.get("replay_eligibility_version") != 1 for r in rows):
        raise ValueError("Reconvert dataset: whole-run console/missing-start screening required")
    return rows


class IndexedSamples:
    """Disk-backed raw records; only byte offsets and ascensions stay in memory."""
    def __init__(self, file, records):
        self.file = file
        self.index = []
        for ascension, line in records:
            self.index.append((file.tell(), len(line), ascension))
            file.write(line)
        file.flush()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        offset, length, ascension = self.index[index]
        self.file.seek(offset)
        return decode_record(ascension, self.file.read(length))


class GlobalShuffle:
    """One uniform permutation per epoch, resumable without retaining observations."""
    def __init__(self, source, rng, state=None):
        self.source = source
        self.order = list(range(len(source)))
        self.position = 0
        if state is None:
            rng.shuffle(self.order)
        else:
            order, position = state["order"], state["position"]
            if (state.get("mode") != "global" or len(order) != len(source)
                    or any(type(i) is not int for i in order)
                    or sorted(order) != self.order
                    or type(position) is not int or not 0 <= position <= len(order)):
                raise ValueError("Invalid global shuffle checkpoint")
            self.order = list(order)
            self.position = position

    def __iter__(self):
        return self

    def __next__(self):
        if self.position == len(self.order):
            raise StopIteration
        sample = self.source[self.order[self.position]]
        self.position += 1
        return sample

    def state_dict(self):
        return {"mode": "global", "order": list(self.order), "position": self.position}


def covered_samples(samples, vocabulary, *, allow_exclusions=False):
    """Small in-memory compatibility helper; training uses the iterator directly."""
    stats = {"accepted": 0, "excluded": 0, "errors": collections.Counter()}
    valid = list(iter_covered_samples(
        samples, vocabulary, allow_exclusions=allow_exclusions, stats=stats,
    ))
    return valid, dict(stats["errors"])


def buffered_shuffle(samples, size, rng):
    """Bounded shuffle: each sample appears once; not a global uniform permutation."""
    if size < 1:
        raise ValueError("shuffle buffer must be positive")
    source = iter(samples)
    buffer = list(islice(source, size))
    for sample in source:
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = sample
    rng.shuffle(buffer)
    yield from buffer


class ResumableShuffle:
    """Checkpoint buffer indices instead of serializing protocol objects."""
    def __init__(self, source, size, rng, state=None):
        self.source = iter(source)
        self.size = size
        self.rng = rng
        self.consumed = 0
        self.buffer = []
        self.draining = False
        if state is not None:
            wanted = set(state["buffer"])
            found = {}
            for index in range(state["consumed"]):
                sample = next(self.source)
                if index in wanted:
                    found[index] = sample
            self.buffer = [(index, found[index]) for index in state["buffer"]]
            self.consumed = state["consumed"]
            self.draining = state["draining"]
            self.rng.setstate(state["rng"])
        else:
            for sample in islice(self.source, size):
                self.buffer.append((self.consumed, sample))
                self.consumed += 1

    def __iter__(self):
        return self

    def __next__(self):
        if not self.buffer:
            raise StopIteration
        if not self.draining:
            try:
                sample = next(self.source)
            except StopIteration:
                self.draining = True
            else:
                index = self.rng.randrange(len(self.buffer))
                _, result = self.buffer[index]
                self.buffer[index] = (self.consumed, sample)
                self.consumed += 1
                return result
        index = self.rng.randrange(len(self.buffer))
        return self.buffer.pop(index)[1]

    def state_dict(self):
        return {
            "consumed": self.consumed, "buffer": [index for index, _ in self.buffer],
            "draining": self.draining, "rng": self.rng.getstate(),
        }


def training_signature(args):
    config = resolved_config(args)
    # Runtime logging and save cadence may change without changing optimization.
    for section in ("output", "logging", "checkpoint", "cache", "compilation"):
        config.pop(section)
    if args.lr_schedule == "constant":
        config["training"].pop("epochs")
    return config


def data_fingerprint(args, rows):
    digest = hashlib.sha256()
    digest.update(json.dumps(rows, sort_keys=True).encode())
    for row in rows:
        path = args.dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    digest.update(Path("data/catalog-24724944.json").read_bytes())
    return digest.hexdigest()


def preflight_key(args, fingerprint):
    payload = {
        "version": 1, "data": fingerprint,
        "split_seed": args.split_seed, "validation_fraction": args.validation_fraction,
        "allow_exclusions": args.allow_vocabulary_exclusions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def restore_vocabulary(raw):
    return Vocabulary(
        categories={key: tuple(values) for key, values in raw["categories"].items()},
        relations=tuple(raw["relations"]), protocol=raw["protocol"],
        game_build=raw["game_build"], catalog_fingerprint=raw["catalog_fingerprint"],
    )


def preflight(args, partitions, fingerprint, ui):
    """Cache only deterministic preflight results; never cache decoded samples."""
    key = preflight_key(args, fingerprint)
    directory = Path(args.cache_directory) if args.cache_directory else args.dataset / ".cache/preflight"
    path = directory / f"{key}.json"
    split = {name: [row["run_hash"] for row in rows] for name, rows in partitions.items()}
    if args.preflight_cache and not args.rebuild_cache and path.exists():
        try:
            envelope = json.loads(path.read_text())
            result = envelope["result"]
            digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
            if envelope["key"] != key or envelope["sha256"] != digest or result["split"] != split:
                raise ValueError("cache fingerprint mismatch")
            vocabulary = restore_vocabulary(result["vocabulary"])
            if vocabulary.fingerprint() != result["vocabulary_fingerprint"]:
                raise ValueError("vocabulary fingerprint mismatch")
            # Validate counts and exclusion positions before using them to skip records.
            for name, rows in partitions.items():
                excluded_count = 0
                for row in rows:
                    indices = result["excluded_indices"][row["run_hash"]]
                    if (len(set(indices)) != len(indices)
                            or any(type(i) is not int or not 0 <= i < row["samples"] for i in indices)):
                        raise ValueError("invalid excluded sample positions")
                    excluded_count += len(indices)
                if (result["excluded_samples"][name] != excluded_count
                        or result["sample_counts"][name] != sum(r["samples"] for r in rows) - excluded_count
                        or result["sample_counts"][name] <= 0):
                    raise ValueError("invalid cached sample counts")
            if result["excluded_samples"] and not args.allow_vocabulary_exclusions:
                if any(result["excluded_samples"].values()):
                    raise ValueError("unexpected exclusions")
            ui.log("预检查缓存命中：跳过词表构建与逐样本预检查。")
            return vocabulary, result, "hit"
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            ui.log("预检查缓存损坏或不匹配，将重新构建。")

    workers = min(
        args.cache_workers or min(8, os.cpu_count() or 1),
        max(len(rows) for rows in partitions.values()),
    )
    ui.log(f"预检查使用 {workers} 个进程。")
    context = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
        ) if workers > 1 else nullcontext(None)
    )
    with context as pool:
        vocabulary, result = build_preflight(args, partitions, split, ui, pool)
    if args.preflight_cache:
        directory.mkdir(parents=True, exist_ok=True)
        envelope = {
            "key": key, "result": result,
            "sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp",
                                             delete=False) as target:
                temporary = Path(target.name)
                json.dump(envelope, target)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        ui.log("词表与预检查缓存已保存。")
    return vocabulary, result, "rebuilt" if args.preflight_cache else "disabled"


def build_preflight(args, partitions, split, ui, pool):
    # Only compact vocabularies/statistics cross process boundaries, never samples.
    def ordered_map(function, tasks):
        return pool.map(function, tasks) if pool is not None else map(function, tasks)

    categories = collections.defaultdict(set)
    relations = set()
    rows = partitions["train"]
    ui.stage("构建训练词表", sum(row["samples"] for row in rows))
    for row, partial in zip(rows, ordered_map(
        source_vocabulary, ((args.dataset, row) for row in rows),
    ), strict=True):
        for field, values in partial.categories.items():
            categories[field].update(values)
        relations.update(partial.relations)
        ui.progress.advance(ui.task, row["samples"])
    vocabulary = Vocabulary(
        {field: tuple(sorted(values)) for field, values in categories.items()},
        tuple(sorted(relations)),
    ).with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    result = {
        "split": split, "vocabulary": asdict(vocabulary),
        "vocabulary_fingerprint": vocabulary.fingerprint(),
        "sample_counts": {}, "excluded_samples": {}, "exclusions": {}, "excluded_indices": {},
    }
    errors = collections.Counter()
    for name, rows in partitions.items():
        accepted = excluded = 0
        ui.stage(f"校验 {name}", sum(row["samples"] for row in rows))
        tasks = ((args.dataset, row, vocabulary, args.allow_vocabulary_exclusions) for row in rows)
        for row, stats in zip(rows, ordered_map(check_source, tasks), strict=True):
            ui.progress.advance(ui.task, stats["accepted"] + stats["excluded"])
            accepted += stats["accepted"]
            excluded += stats["excluded"]
            errors.update({name + ": " + error: n for error, n in stats["errors"].items()})
            result["excluded_indices"][row["run_hash"]] = stats.get("excluded_indices", [])
        result["sample_counts"][name] = accepted
        result["excluded_samples"][name] = excluded
    result["exclusions"] = dict(errors)
    if any(count == 0 for count in result["sample_counts"].values()):
        raise ValueError(f"Empty partition after frozen-vocabulary filtering: {errors}")
    return vocabulary, result


def save_checkpoint(args, model, optimizers, report, fingerprint, epoch, step,
                    total, count, stream, schedulers):
    directory = args.output / "checkpoints"
    directory.mkdir(exist_ok=True)
    state = {
        "version": 1, "signature": training_signature(args), "fingerprint": fingerprint,
        "tensor_schema": model.policy_config.tensor_schema,
        "vocabulary": model.vocabulary.fingerprint(),
        "policy_config": model.policy_config.to_dict(),
        "model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
        "schedulers": [s.state_dict() for s in schedulers],
        "report": report, "epoch": epoch, "step": step, "total": total, "count": count,
        "stream": stream.state_dict() if stream is not None else None,
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "device_rng": (torch.cuda.get_rng_state_all() if args.device == "cuda"
                       else torch.mps.get_rng_state() if args.device == "mps" else None),
    }
    destination = directory / f"step-{step:012d}-epoch-{epoch:06d}.pt"
    temporary = destination.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(destination)
    checkpoints = sorted(directory.glob("step-*-epoch-*.pt"))
    for old in checkpoints[:-args.checkpoint_keep_last]:
        old.unlink()
    return destination


def sample_batches(samples, size):
    source = iter(samples)
    while batch := list(islice(source, size)):
        yield batch


def build_optimizers(model, args):
    """Muon handles hidden linear weights; AdamW handles embeddings and output heads."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adamw":
        return [torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)]
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("Muon requires a PyTorch version with torch.optim.Muon; use uv sync")
    # Select by module role, not ndim alone: embeddings are also matrices.
    output_heads = {id(model.pointer_query), id(model.pointer_key), id(model.symbol_head)}
    hidden_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and id(module) not in output_heads
    }
    hidden = [p for p in parameters if id(p) in hidden_ids]
    other = [p for p in parameters if id(p) not in hidden_ids]
    return [
        torch.optim.Muon(
            hidden, lr=args.muon_lr, momentum=args.muon_momentum,
            weight_decay=args.weight_decay, adjust_lr_fn=args.muon_adjust_lr_fn,
        ),
        torch.optim.AdamW(other, lr=args.lr, weight_decay=args.weight_decay),
    ]


def build_schedulers(optimizers, args, total_steps):
    """Native PyTorch schedules, advanced once per completed optimizer update."""
    if args.lr_schedule == "constant":
        return []
    warmup_steps = min(math.ceil(total_steps * args.warmup_ratio), total_steps - 1)
    schedulers = []
    for optimizer in optimizers:
        peak_lr = optimizer.param_groups[0]["lr"]
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup_steps,
            eta_min=peak_lr * args.min_lr_ratio,
        )
        if warmup_steps:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1 / (warmup_steps + 1),
                end_factor=1.0, total_iters=warmup_steps,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps],
            )
        else:
            scheduler = cosine
        schedulers.append(scheduler)
    return schedulers


CONFIG_FIELDS = {
    "model": {key: (key, int) for key in (
        "dimension", "encoder_layers", "decoder_layers", "heads",
        "max_entities", "max_action_tokens",
        "identity_embedding_dim", "category_embedding_dim", "number_embedding_dim",
    )},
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


def load_config(path):
    raw = yaml.load(path.read_text(), Loader=ConfigLoader)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    defaults = {}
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


def resolved_config(args):
    return {
        section: {
            key: str(value) if isinstance(value, Path) else value
            for key, (destination, _) in fields.items()
            for value in [getattr(args, destination)]
        }
        for section, fields in CONFIG_FIELDS.items()
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--decoder-layers", type=int, default=1)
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
    # Validate model dimensions before loading the dataset.
    model_config(args)
    return args


def model_config(args, vocabulary=None):
    return PolicyConfig(
        vocabulary=vocabulary, dimension=args.dimension,
        encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers,
        heads=args.heads, max_entities=args.max_entities,
        max_action_tokens=args.max_action_tokens,
        identity_embedding_dim=args.identity_embedding_dim,
        category_embedding_dim=args.category_embedding_dim,
        number_embedding_dim=args.number_embedding_dim,
    )


def main():
    with TrainingUI() as ui:
        try:
            return run(ui)
        except KeyboardInterrupt:
            ui.log("已中断。未保存正在执行的操作；可从最近完整检查点恢复。")
            ui.stage("已停止")
            return 130


def run(ui):
    args = parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    output = args.output
    resume = None
    if args.resume:
        path = Path(args.resume)
        if args.resume == "latest":
            paths = sorted((output / "checkpoints").glob("step-*-epoch-*.pt"))
            if not paths:
                raise ValueError("No checkpoint available to resume")
            path = paths[-1]
        existing = sorted((output / "checkpoints").glob("step-*-epoch-*.pt"))
        if existing and path.resolve() != existing[-1].resolve():
            raise ValueError("Use latest checkpoint for this output, or choose a new --output")
        resume = torch.load(path, map_location="cpu", weights_only=True)
        # Old checkpoints used fixed 8-wide embeddings and buffered shuffling.
        for field in ("identity_embedding_dim", "category_embedding_dim", "number_embedding_dim"):
            resume["signature"]["model"].setdefault(field, 8)
        resume["signature"]["data"].setdefault("shuffle_mode", "buffered")
        if resume.get("version") != 1 or resume["signature"] != training_signature(args):
            raise ValueError("Incompatible resume configuration")
        if args.epochs < resume["epoch"]:
            raise ValueError("epochs is smaller than completed checkpoint epochs")
    for name in (() if resume else (
        "resolved-config.yaml", "bootstrap-metrics.json", "model", "tensorboard", "checkpoints",
    )):
        if (output / name).exists():
            raise ValueError(f"Output already contains training artifacts: {output}; choose --output")
    output.mkdir(parents=True, exist_ok=True)
    config_text = yaml.safe_dump(resolved_config(args), sort_keys=False)
    (output / "resolved-config.yaml").write_text(config_text)
    writer_context = (
        SummaryWriter(str(output / "tensorboard" / (
            f"resume-{time.time_ns()}" if resume else "initial"
        )), flush_secs=10)
        if args.tensorboard else nullcontext()
    )
    with writer_context as writer:
        if writer:
            writer.add_text("configuration", config_text, 0)
        monitor = LocalMonitor(output, resolved_config(args), bool(resume)) if args.trackio else None
        try:
            return train(args, writer, resume, ui, monitor)
        finally:
            if monitor:
                monitor.close()


def train(args, writer, resume=None, ui=None, monitor=None):
    # The temporary store is removed on success, exceptions and safe interruption.
    with tempfile.TemporaryFile(dir=args.output) as sample_file:
        return train_with_store(args, writer, resume, ui, sample_file, monitor)


def train_with_store(args, writer, resume, ui, sample_file, monitor=None):
    output = args.output
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    ui.stage("读取元数据与核对数据哈希")
    ui.log(f"设备：{args.device}；输出：{output}")
    summaries = json.loads((args.dataset / "conversion-summary.json").read_text())
    rows = eligible_rows(summaries)
    fingerprint = data_fingerprint(args, rows)
    if resume and resume["fingerprint"] != fingerprint:
        raise ValueError("Dataset or catalog changed since checkpoint")
    validation, group_count = split_runs(
        rows, seed=args.split_seed, validation_fraction=args.validation_fraction,
    )
    partitions = {
        name: [r for r in rows if (r["run_hash"] in validation) == (name == "validation")]
        for name in ("train", "validation")
    }

    vocabulary, prepared, cache_status = preflight(args, partitions, fingerprint, ui)
    exclusions = prepared["exclusions"]
    excluded_samples = prepared["excluded_samples"]
    sample_counts = prepared["sample_counts"]
    indexed = None
    if args.shuffle_mode == "global":
        indexed = IndexedSamples(sample_file, ui.track(
            read_records(args.dataset, partitions["train"], prepared["excluded_indices"]),
            "建立全局乱序索引", sample_counts["train"],
        ))
        if len(indexed) != sample_counts["train"]:
            raise ValueError("Indexed training sample count mismatch")
        ui.log(f"全局乱序就绪：{len(indexed)} 个样本，每轮独立排列。")

    def samples(name, epoch=None, state=None):
        partition_rows = list(partitions[name])
        rng = random.Random(args.seed + epoch) if epoch is not None else None
        if rng is not None and indexed is not None:
            return GlobalShuffle(indexed, rng, state)
        if rng is not None:
            rng.shuffle(partition_rows)
        stream = read_samples(args.dataset, partition_rows, prepared["excluded_indices"])
        if rng is not None:
            return ResumableShuffle(stream, args.shuffle_buffer, rng, state)
        return stream

    model = PolicyModel(model_config(args, vocabulary)).to(args.device)
    if args.compile:
        ui.log(f"torch.compile：{args.compile_backend}，首次执行包含编译开销；失败时可用 --no-compile。")
        model.compile_backbones(args.compile_backend)
    optimizers = build_optimizers(model, args)
    steps_per_epoch = math.ceil(sample_counts["train"] / args.batch_size)
    schedulers = build_schedulers(optimizers, args, steps_per_epoch * args.epochs)

    def batches(samples):
        for batch in sample_batches(samples, args.batch_size):
            yield (
                collate([s[0] for s in batch], vocabulary).to(args.device),
                [s[1] for s in batch],
                [s[2] for s in batch],
            )

    @torch.no_grad()
    def evaluate(samples):
        model.eval()
        metrics = DecisionMetrics()
        for chunk in ui.track(
            sample_batches(samples, args.batch_size), "验证",
            math.ceil(sample_counts["validation"] / args.batch_size),
        ):
            observations, spaces, actions = zip(*chunk)
            batch = collate(observations, vocabulary).to(args.device)
            metrics.add(model, model.encode(batch), spaces, actions,
                        [sample_labels(obs) for obs in observations])
        return metrics.result()

    report = {
        "method": "mixed-outcome combat and noncombat behavior cloning; no reward shaping",
        "training_config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "optimizer_groups": [
            {"type": type(opt).__name__,
             "parameters": sum(p.numel() for g in opt.param_groups for p in g["params"])}
            for opt in optimizers
        ],
        "seed": args.seed,
        "device": args.device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "usable_runs": len(rows),
        "independent_groups": group_count,
        "split_runs": {
            name: [
                r["run_hash"]
                for r in rows
                if (r["run_hash"] in validation) == (name == "validation")
            ]
            for name in partitions
        },
        "samples": sample_counts,
        "preflight_cache": cache_status,
        "excluded": dict(exclusions),
        "excluded_samples": excluded_samples,
        "epochs": [],
        "limitations": [
            "Partial replay checks, not full-state equivalence",
            "Offline imitation metrics do not establish win rate",
            "Missing player tokens cannot establish player independence",
        ],
    }
    if resume:
        if (resume["tensor_schema"] != model.policy_config.tensor_schema
                or resume["vocabulary"] != model.vocabulary.fingerprint()):
            raise ValueError("Checkpoint schema or vocabulary mismatch")
        model.load_state_dict(resume["model"])
        for optimizer, state in zip(optimizers, resume["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, resume["schedulers"], strict=True):
            scheduler.load_state_dict(state)
        report = resume["report"]
        report["preflight_cache"] = cache_status
        report["training_config"] = {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        }
        report.pop("checkpoint_reload_verified", None)
        random.setstate(resume["python_rng"])
        torch.set_rng_state(resume["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state_all(resume["device_rng"])
        elif args.device == "mps":
            torch.mps.set_rng_state(resume["device_rng"])
    else:
        report["initial_validation"] = evaluate(samples("validation"))
        ui.log(f"初始验证损失：{report['initial_validation']['token_ce']:.4f}")
        if writer:
            for key, value in report["initial_validation"].items():
                writer.add_scalar("validation/" + key, value, 0)
            writer.flush()
    global_step = resume["step"] if resume else 0
    first_epoch = resume["epoch"] if resume else 0
    probes = {}
    if monitor:
        if not resume:
            monitor.log({"validation/" + k: v for k, v in report["initial_validation"].items()}, 0)
        if args.probe_every:
            ui.stage("准备固定监控样本")
            for name in (("train", "validation") if args.diagnostics else ("validation",)):
                selected = fixed_records(
                    read_records(args.dataset, partitions[name], prepared["excluded_indices"]),
                    args.probe_samples, args.split_seed,
                )
                probes[name] = [decode_record(*record) for record in selected]

    def log_probes(step):
        for name, selected in probes.items():
            values, cases = probe(model, selected, diagnostics=args.diagnostics)
            if args.diagnostics:
                monitor.log({**{f"probe/{name}/{k}": v for k, v in values.items()},
                             f"cases/{name}": monitor.table(cases)}, step)
            else:
                key = (f"representation/layer_{len(model.encoder.layer)}"
                       "/max_abs_difference/below_1e-5_fraction")
                if key in values:
                    monitor.log({"health/entity_collapse_fraction": values[key]}, step)

    if probes:
        log_probes(global_step)
    window_started = time.perf_counter()
    clipped = window_batches = window_samples = 0
    for epoch in range(first_epoch, args.epochs):
        started = time.perf_counter()
        model.train()
        total = resume["total"] if resume and epoch == first_epoch else 0
        count = resume["count"] if resume and epoch == first_epoch else 0
        ui.stage(f"准备第 {epoch + 1}/{args.epochs} 轮数据")
        stream = samples(
            "train", epoch, resume["stream"] if resume and epoch == first_epoch else None,
        )
        ui.defer_interrupt = True
        ui.stage(f"训练 {epoch + 1}/{args.epochs}", steps_per_epoch,
                 global_step - epoch * steps_per_epoch)
        for batch, spaces, actions in batches(stream):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model.encode(batch), spaces, actions)
            loss.backward()
            log_step = (global_step + 1) % args.log_every == 0 or count == 0
            module_grads = {}
            watched = {}
            if monitor and args.diagnostics and log_step:
                for name, module in model.named_children():
                    norms = [p.grad.detach().norm().square() for p in module.parameters()
                             if p.grad is not None]
                    if norms:
                        module_grads["gradient/" + name] = torch.stack(norms).sum().sqrt().item()
                    parameter = next((p for p in module.parameters() if p.grad is not None), None)
                    if parameter is not None:
                        watched[name] = (parameter, parameter.detach().clone())
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimizer in optimizers:
                optimizer.step()
            for name, (parameter, before) in watched.items():
                module_grads["update_ratio_sample/" + name] = (
                    (parameter.detach() - before).norm() / before.norm().clamp_min(1e-12)
                ).item()
            tokens = sum(map(len, actions))
            total += loss.item() * tokens
            count += tokens
            global_step += 1
            if monitor:
                clipped += float(grad_norm) > 1
                window_batches += 1
                window_samples += len(actions)
                if log_step:
                    elapsed = time.perf_counter() - window_started
                    values = {"train/step_token_ce": loss.item(),
                              "train/gradient_norm": float(grad_norm),
                              "train/clipped_fraction": clipped / window_batches,
                              "train/samples_per_second": window_samples / max(elapsed, 1e-9),
                              "epoch": epoch + 1, **module_grads}
                    for optimizer in optimizers:
                        values["learning_rate/" + type(optimizer).__name__] = optimizer.param_groups[0]["lr"]
                    if args.device == "mps":
                        values["system/mps_allocated_mb"] = torch.mps.current_allocated_memory() / 2**20
                        values["system/mps_driver_mb"] = torch.mps.driver_allocated_memory() / 2**20
                    monitor.log(values, global_step)
                    clipped = window_batches = window_samples = 0
                    window_started = time.perf_counter()
            if global_step % args.log_every == 0 or count == tokens:
                ui.log(f"step {global_step} · loss {loss.item():.4f}")
                if writer:
                    writer.add_scalar("train/step_token_ce", loss.item(), global_step)
                    writer.add_scalar("train/gradient_norm", float(grad_norm), global_step)
                    for optimizer in optimizers:
                        writer.add_scalar(
                            "learning_rate/" + type(optimizer).__name__,
                            optimizer.param_groups[0]["lr"], global_step,
                        )
            for scheduler in schedulers:
                scheduler.step()
            if probes and global_step % args.probe_every == 0 and not ui.stop_requested:
                log_probes(global_step)
                window_started = time.perf_counter()
                clipped = window_batches = window_samples = 0
            ui.progress.advance(ui.task)
            if ui.stop_requested or (
                args.checkpoint_every_steps and global_step % args.checkpoint_every_steps == 0
            ):
                path = save_checkpoint(
                    args, model, optimizers, report, fingerprint, epoch, global_step,
                    total, count, stream, schedulers,
                )
                ui.log(f"检查点已保存：{path.name}")
            if ui.stop_requested:
                ui.defer_interrupt = False
                ui.stage("已保存并停止")
                return 130
        ui.defer_interrupt = False
        train_seconds = time.perf_counter() - started
        metrics = {
            "epoch": epoch + 1,
            "train_token_ce": total / count,
            "train_seconds": train_seconds,
            "validation": evaluate(samples("validation")),
        }
        if writer:
            writer.add_scalar("loss/train", metrics["train_token_ce"], epoch + 1)
            writer.add_scalar("loss/validation", metrics["validation"]["token_ce"], epoch + 1)
            writer.add_scalar("timing/train_seconds", train_seconds, epoch + 1)
            for key, value in metrics["validation"].items():
                writer.add_scalar("validation/" + key, value, epoch + 1)
            writer.flush()
        if monitor:
            monitor.log({"epoch": epoch + 1, "loss/train": metrics["train_token_ce"],
                         "timing/train_seconds": train_seconds,
                         **{"validation/" + k: v for k, v in metrics["validation"].items()}},
                        global_step)
            window_started = time.perf_counter()
            clipped = window_batches = window_samples = 0
        report["epochs"].append(metrics)
        ui.log(
            f"第 {epoch + 1} 轮完成 · train {metrics['train_token_ce']:.4f}"
            f" · val {metrics['validation']['token_ce']:.4f}"
            f" · accuracy {metrics['validation']['exact_action_accuracy']:.1%}"
        )
        (output / "bootstrap-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.checkpoint_every_epoch:
            save_checkpoint(
                args, model, optimizers, report, fingerprint, epoch + 1, global_step,
                0, 0, None, schedulers,
            )
    ui.stage("保存最终模型")
    destination = output / "model"
    model.save_pretrained(destination)
    (output / "bootstrap-metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    ui.stage("训练完成")
    ui.log("最终模型和指标已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
