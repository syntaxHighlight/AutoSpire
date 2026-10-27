"""Bounded MPS proxy benchmark; reads one retained real trajectory, no index writes."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable

from training.config import parse_args
from training.runtime import apply_mps_environment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    config = parse_args(
        ["--config", "configs/train/scene-trace-20m.yaml", "--set", "training.loader.workers=0"]
    )
    apply_mps_environment(config)

    import torch

    from policy.scene_trace import SceneTracePolicy
    from training.data.cache import CachedTrajectories
    from training.data.loading import load_microbatches
    from training.model_setup import configure_model_runtime, model_config
    from training.optimizers import build_optimizers
    from training.preprocessing import store
    from training.preprocessing.loading import _read, _vocabulary
    from training.trainer import update

    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)

    def memory() -> dict[str, int]:
        torch.mps.synchronize()
        return {
            "allocated": torch.mps.current_allocated_memory(),
            "driver": torch.mps.driver_allocated_memory(),
        }

    def timed(function: Callable[[], object]) -> float:
        torch.mps.synchronize()
        start = time.perf_counter()
        function()
        torch.mps.synchronize()
        return time.perf_counter() - start

    print("loading", flush=True)
    meta, items = _read(config.dataset)
    entries = tuple(store.entry_from_item(item) for item in items if item["state"] == "succeeded")
    vocabulary = _vocabulary(meta["vocabulary"])
    trajectories = CachedTrajectories(config.dataset, entries)
    with load_microbatches(trajectories, [[0]], workers=0, data_jit=config.data_jit) as stream:
        original = list(stream)[0][0]
    batches = [[original[: args.steps]]]
    print(
        json.dumps(
            {
                "original_length": len(original),
                "sample_length": len(batches[0][0]),
                "truncated": len(original) > args.steps,
                "index": 0,
            }
        ),
        flush=True,
    )
    model = SceneTracePolicy(model_config(config, vocabulary)).to("mps").train()
    configure_model_runtime(model, config)
    optimizers = build_optimizers(model, config)
    before = memory()
    target = SceneTracePolicy(model_config(config, vocabulary)).to("mps").train()
    target.load_state_dict(model.state_dict())
    configure_model_runtime(target, config)
    after = memory()
    print(
        json.dumps(
            {
                "copy_before": before,
                "copy_after": after,
                "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        ),
        flush=True,
    )

    def target_forward() -> None:
        with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
            for batch in batches:
                encoded = target.encode(batch)
                target._sequence(encoded, None)

    def ema() -> None:
        with torch.no_grad():
            for destination, source in zip(target.parameters(), model.parameters(), strict=True):
                destination.lerp_(source, 0.005)

    def train() -> dict[str, float | int]:
        return update(
            model,
            optimizers,
            batches,
            precision=config.precision,
            value_loss_weight=config.value_loss_weight,
        )

    for iteration in range(args.repeats + 1):
        forward_seconds = timed(target_forward)
        ema_seconds = timed(ema)
        result: dict[str, float | int] = {}

        def measured_train() -> None:
            result.update(train())

        train_seconds = timed(measured_train)
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "forward_seconds": forward_seconds,
                    "ema_seconds": ema_seconds,
                    "train_seconds": train_seconds,
                    "sum_seconds": forward_seconds + ema_seconds + train_seconds,
                    "details": result,
                    "memory": memory(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
