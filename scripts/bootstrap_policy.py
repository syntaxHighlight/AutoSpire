"""Fit a configurable behavior-cloning baseline to checked replay segments."""

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import signal
import time
from contextlib import nullcontext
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

from autospire.actions import ActionSpace
from autospire.observation import ObservationAdapter
from autospire.policy import PolicyConfig, PolicyModel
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


def read_samples(dataset, rows):
    """Reopen compressed sources per pass; retain only the current decoded sample."""
    for row in rows:
        adapter = ObservationAdapter(game_build="24724944", ascension=row["ascension"])
        path = dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz")
        with gzip.open(path, "rt") as source:
            count = 0
            for line in source:
                sample = json.loads(line)
                observation = adapter.encode(sample["observation"])
                space = ActionSpace.from_response(sample["observation"])
                action = tuple(sample["action"])
                space.command(action, revision=space.revision)
                count += 1
                yield observation, space, action
            if count != row["samples"]:
                raise ValueError(f"Sample count mismatch for {row['run_hash']}")


def iter_covered_samples(samples, vocabulary, *, allow_exclusions=False, stats=None):
    """Stream strict coverage checks, optionally accumulating preflight statistics."""
    for sample in samples:
        missing = vocabulary.missing_categories(sample[0])
        if missing:
            errors = collections.Counter(
                f"unknown category: {field}:{value}" for field, value in missing
            )
            if not allow_exclusions:
                raise ValueError(
                    "Frozen vocabulary does not cover the dataset; fix the catalogue or "
                    "explicitly use --allow-vocabulary-exclusions: "
                    + json.dumps(dict(errors), sort_keys=True)
                )
            if stats is not None:
                stats["excluded"] += 1
                stats["errors"].update(errors)
        else:
            # Also reject malformed numeric fields and unknown relations.
            collate([sample[0]], vocabulary)
            if stats is not None:
                stats["accepted"] += 1
            yield sample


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
    for section in ("output", "logging", "checkpoint"):
        config.pop(section)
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


def save_checkpoint(args, model, optimizers, report, fingerprint, epoch, step,
                    total, count, stream):
    directory = args.output / "checkpoints"
    directory.mkdir(exist_ok=True)
    state = {
        "version": 1, "signature": training_signature(args), "fingerprint": fingerprint,
        "tensor_schema": model.policy_config.tensor_schema,
        "vocabulary": model.vocabulary.fingerprint(),
        "model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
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
    output_heads = {id(model.symbol_head), id(model.pointer_query), id(model.pointer_key)}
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
            weight_decay=args.weight_decay,
        ),
        torch.optim.AdamW(other, lr=args.lr, weight_decay=args.weight_decay),
    ]


CONFIG_FIELDS = {
    "model": {key: (key, int) for key in (
        "dimension", "encoder_layers", "decoder_layers", "heads",
        "max_entities", "max_action_tokens",
    )},
    "optimizer": {
        "name": ("optimizer", str), "adamw_lr": ("lr", float),
        "muon_lr": ("muon_lr", float), "muon_momentum": ("muon_momentum", float),
        "weight_decay": ("weight_decay", float),
    },
    "training": {
        "epochs": ("epochs", int), "batch_size": ("batch_size", int),
        "seed": ("seed", int), "device": ("device", str), "threads": ("threads", int),
    },
    "data": {
        "dataset": ("dataset", str),
        "shuffle_buffer": ("shuffle_buffer", int),
        "validation_fraction": ("validation_fraction", float),
        "split_seed": ("split_seed", int),
        "allow_vocabulary_exclusions": ("allow_vocabulary_exclusions", bool),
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
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--decoder-layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--max-entities", type=int, default=4096)
    parser.add_argument("--max-action-tokens", type=int, default=512)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="Output directory; defaults to dataset")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=50)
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
    if args.threads < 1 or args.log_every < 1 or not 0 <= args.seed < 2**32:
        parser.error("threads/log-every must be positive; seed must be in [0, 2**32)")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")
    if not 0 <= args.split_seed < 2**32:
        parser.error("split-seed must be in [0, 2**32)")
    if args.checkpoint_every_steps < 0 or args.checkpoint_keep_last < 1:
        parser.error("checkpoint-every-steps must be nonnegative; keep-last must be positive")
    if args.shuffle_buffer < 1:
        parser.error("shuffle-buffer must be positive")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.muon_lr)):
        parser.error("learning rates must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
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
        return train(args, writer, resume, ui)


def train(args, writer, resume=None, ui=None):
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

    vocabulary = Vocabulary.from_observations(
        sample[0] for sample in ui.track(
            read_samples(args.dataset, partitions["train"]), "构建训练词表",
            sum(row["samples"] for row in partitions["train"]),
        )
    )
    vocabulary = vocabulary.with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    exclusions = collections.Counter()
    excluded_samples = {}
    sample_counts = {}
    for name, partition_rows in partitions.items():
        stats = {"accepted": 0, "excluded": 0, "errors": collections.Counter()}
        for _ in iter_covered_samples(
            ui.track(read_samples(args.dataset, partition_rows), f"校验 {name}",
                     sum(row["samples"] for row in partition_rows)),
            vocabulary, allow_exclusions=args.allow_vocabulary_exclusions, stats=stats,
        ):
            pass
        exclusions.update({name + ": " + error: n for error, n in stats["errors"].items()})
        excluded_samples[name] = stats["excluded"]
        sample_counts[name] = stats["accepted"]
    if any(count == 0 for count in sample_counts.values()):
        raise ValueError(f"Empty partition after frozen-vocabulary filtering: {exclusions}")

    def samples(name, epoch=None, state=None):
        partition_rows = list(partitions[name])
        rng = random.Random(args.seed + epoch) if epoch is not None else None
        if rng is not None:
            rng.shuffle(partition_rows)
        stream = iter_covered_samples(
            read_samples(args.dataset, partition_rows), vocabulary,
            allow_exclusions=args.allow_vocabulary_exclusions,
        )
        if rng is not None:
            return ResumableShuffle(stream, args.shuffle_buffer, rng, state)
        return stream

    model = PolicyModel(model_config(args, vocabulary)).to(args.device)
    optimizers = build_optimizers(model, args)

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
        loss_sum = token_count = correct = decisions = 0
        random_match = 0.0
        for batch, spaces, actions in ui.track(
            batches(samples), "验证", math.ceil(sample_counts["validation"] / args.batch_size),
        ):
            memory = model.encode(batch)
            tokens = sum(map(len, actions))
            loss_sum += model.loss(memory, spaces, actions).item() * tokens
            token_count += tokens
            predictions = model.act(memory, spaces)
            for action, prediction, space in zip(actions, predictions, spaces, strict=True):
                probability = 1.0
                for step in range(len(action)):
                    probability /= len(space.options(action[:step]))
                if probability < 1:
                    decisions += 1
                    correct += prediction == action
                    random_match += probability
        return {
            "token_ce": loss_sum / token_count,
            "nontrivial_decisions": decisions,
            "exact_action_accuracy": correct / max(1, decisions),
            "uniform_legal_prefix_accuracy": random_match / max(1, decisions),
        }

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
        report = resume["report"]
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
        steps_per_epoch = math.ceil(sample_counts["train"] / args.batch_size)
        ui.stage(f"训练 {epoch + 1}/{args.epochs}", steps_per_epoch,
                 global_step - epoch * steps_per_epoch)
        for batch, spaces, actions in batches(stream):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model.encode(batch), spaces, actions)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimizer in optimizers:
                optimizer.step()
            tokens = sum(map(len, actions))
            total += loss.item() * tokens
            count += tokens
            global_step += 1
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
            ui.progress.advance(ui.task)
            if ui.stop_requested or (
                args.checkpoint_every_steps and global_step % args.checkpoint_every_steps == 0
            ):
                path = save_checkpoint(
                    args, model, optimizers, report, fingerprint, epoch, global_step,
                    total, count, stream,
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
                0, 0, None,
            )
    ui.stage("保存并验证最终模型")
    destination = output / "model"
    model.save_pretrained(destination)
    restored = PolicyModel.from_pretrained(destination).to(args.device)
    batch, spaces, _ = next(batches(islice(samples("validation"), 2)))
    model.eval()
    restored.eval()
    assert model.act(model.encode(batch), spaces) == restored.act(restored.encode(batch), spaces)
    report["checkpoint_reload_verified"] = True
    (output / "bootstrap-metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    ui.stage("训练完成")
    ui.log("最终模型和指标已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
