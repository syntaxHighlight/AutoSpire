"""Atomic imitation checkpoints, continuation compatibility and RNG restoration."""

import random
from dataclasses import dataclass
from pathlib import Path

import torch

from autospire.training.imitation.config import resolved_config


def training_signature(args):
    config = resolved_config(args)
    # Runtime logging and save cadence may change without changing optimization.
    for section in ("output", "logging", "checkpoint", "cache", "compilation"):
        config.pop(section)
    if args.lr_schedule == "constant":
        config["training"].pop("epochs")
    return config


def continuation_signature(config):
    """Compare everything except the explicitly restarted learning-rate schedule."""
    config = {key: dict(value) for key, value in config.items()}
    config.pop("schedule", None)
    config["training"].pop("epochs", None)
    for key in ("adamw_lr", "muon_lr"):
        config["optimizer"].pop(key, None)
    return config


@dataclass
class Progress:
    report: dict
    epoch: int = 0
    step: int = 0
    total: float = 0
    count: int = 0


def load_resume(args):
    if not args.resume:
        return None
    path = Path(args.resume)
    existing = sorted((args.output / "checkpoints").glob("step-*-epoch-*.pt"))
    if args.resume == "latest":
        if not existing:
            raise ValueError("No checkpoint available to resume")
        path = existing[-1]
    if existing and path.resolve() != existing[-1].resolve():
        raise ValueError("Use latest checkpoint for this output, or choose a new --output")
    resume = torch.load(path, map_location="cpu", weights_only=True)
    # Old checkpoints used fixed 8-wide embeddings and buffered shuffling.
    for field in ("identity_embedding_dim", "category_embedding_dim", "number_embedding_dim"):
        resume["signature"]["model"].setdefault(field, 8)
    resume["signature"]["data"].setdefault("shuffle_mode", "buffered")
    expected_signature = training_signature(args)
    saved_signature = resume["signature"]
    if args.continue_training:
        if resume["stream"] is not None or resume["count"] != 0:
            raise ValueError("Continuation requires a completed epoch checkpoint")
        saved_signature = continuation_signature(saved_signature)
        expected_signature = continuation_signature(expected_signature)
    if resume.get("version") != 1 or saved_signature != expected_signature:
        raise ValueError("Incompatible resume configuration")
    if args.epochs < resume["epoch"]:
        raise ValueError("epochs is smaller than completed checkpoint epochs")
    return resume


def restore(args, resume, model, optimizers, schedulers, inputs):
    if (resume["tensor_schema"] != model.policy_config.tensor_schema
            or resume["vocabulary"] != model.vocabulary.fingerprint()):
        raise ValueError("Checkpoint schema or vocabulary mismatch")
    model.load_state_dict(resume["model"])
    for optimizer, state in zip(optimizers, resume["optimizers"], strict=True):
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(state)
        if args.continue_training:
            for group, rate in zip(optimizer.param_groups, learning_rates, strict=True):
                group["lr"] = group["initial_lr"] = rate
    for scheduler, state in zip(
        schedulers, [] if args.continue_training else resume["schedulers"], strict=True,
    ):
        scheduler.load_state_dict(state)
    report = resume["report"]
    report["preflight_cache"] = inputs.cache_status
    report["training_config"] = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    report.pop("checkpoint_reload_verified", None)
    random.setstate(resume["python_rng"])
    torch.set_rng_state(resume["torch_rng"])
    if args.device == "cuda":
        torch.cuda.set_rng_state_all(resume["device_rng"])
    elif args.device == "mps":
        torch.mps.set_rng_state(resume["device_rng"])
    return Progress(report, resume["epoch"], resume["step"], resume["total"], resume["count"])


def save_checkpoint(args, model, optimizers, schedulers, fingerprint, progress, stream):
    directory = args.output / "checkpoints"
    directory.mkdir(exist_ok=True)
    state = {
        "version": 1, "signature": training_signature(args), "fingerprint": fingerprint,
        "tensor_schema": model.policy_config.tensor_schema,
        "vocabulary": model.vocabulary.fingerprint(),
        "policy_config": model.policy_config.to_dict(),
        "model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
        "schedulers": [s.state_dict() for s in schedulers],
        "report": progress.report, "epoch": progress.epoch, "step": progress.step,
        "total": progress.total, "count": progress.count,
        "stream": stream.state_dict() if stream is not None else None,
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "device_rng": (torch.cuda.get_rng_state_all() if args.device == "cuda"
                       else torch.mps.get_rng_state() if args.device == "mps" else None),
    }
    destination = directory / f"step-{progress.step:012d}-epoch-{progress.epoch:06d}.pt"
    temporary = destination.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(destination)
    checkpoints = sorted(directory.glob("step-*-epoch-*.pt"))
    for old in checkpoints[:-args.checkpoint_keep_last]:
        old.unlink()
    return destination
