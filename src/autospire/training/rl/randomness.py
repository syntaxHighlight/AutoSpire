"""Snapshot training RNG independently of diagnostic and evaluation work."""

import random
from typing import Any

import torch


def device_rng(device: str) -> Any:
    return (torch.mps.get_rng_state() if device == "mps" else
            torch.cuda.get_rng_state_all() if device == "cuda" else None)


def restore_rng(state: dict[str, Any], device: str) -> None:
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if device == "mps":
        torch.mps.set_rng_state(state["device_rng"].cpu())
    elif device == "cuda":
        torch.cuda.set_rng_state_all(state["device_rng"])


def rng_state(device: str) -> dict[str, Any]:
    return {"python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "device_rng": device_rng(device)}
