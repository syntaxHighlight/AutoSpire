"""Bounded FP32 policy benchmark; model and engine timings are reported separately."""

import argparse
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import torch
import transformers

from autospire.encoding.tensors import Vocabulary, collate
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter
from autospire.policy.model import PolicyConfig, PolicyModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or not 1 <= args.batch_size <= 32:
        parser.error("steps must be 1..100 and batch size 1..32")
    if args.device == "mps" and (
        not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    ):
        raise RuntimeError("MPS must be available with CPU fallback disabled")
    torch.manual_seed(21)
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[2]
    fixtures = root / "tests/fixtures/protocol"
    samples = [
        json.loads((fixtures / name).read_text())
        for name in ("card-selection.json", "card-bundles.json", "map.json")
    ]
    samples += json.loads((fixtures / "card-rewards.json").read_text())["steps"]
    samples += json.loads((fixtures / "noncombat.json").read_text())["steps"]
    samples += json.loads((fixtures / "reward-screen.json").read_text())["steps"]
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    records = [
        (adapter.encode(s["before"]), ActionSpace.from_response(s["before"]), tuple(s["action"]))
        for s in samples
    ]
    adapter = ObservationAdapter(game_build="24724944", ascension=10)
    for sample in json.loads((fixtures / "characters.json").read_text())["characters"].values():
        records.append(
            (
                adapter.encode(sample["before"]),
                ActionSpace.from_response(sample["before"]),
                tuple(sample["action"]),
            )
        )
    vocabulary = Vocabulary.from_observations([r[0] for r in records]).with_catalog(
        json.loads((root / "data/catalog-24724944.json").read_text())
    )
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary)).to(args.device)
    # Bucket by entity count; final partial bucket is retained without fabricated padding samples.
    records.sort(key=lambda r: len(r[0].entities))
    batches = []
    prepare_start = time.perf_counter()
    for start in range(0, len(records), args.batch_size):
        bucket = records[start : start + args.batch_size]
        batches.append(
            (
                collate([r[0] for r in bucket], vocabulary).to(args.device),
                [r[1] for r in bucket],
                [r[2] for r in bucket],
            )
        )

    def sync() -> None:
        if args.device == "mps":
            torch.mps.synchronize()

    sync()
    preparation_ms = (time.perf_counter() - prepare_start) * 1000
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    elapsed = []
    count = 0
    last_loss = None
    for step in range(args.steps + 2):
        batch, spaces, actions = batches[step % len(batches)]
        sync()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(model.encode(batch), spaces, actions)
        loss.backward()
        optimizer.step()
        sync()
        duration = time.perf_counter() - started
        if step >= 2:
            elapsed.append(duration)
            count += len(spaces)
        last_loss = float(loss.detach().cpu())
    model.eval()
    inference = []
    with torch.no_grad():
        for batch, spaces, _ in batches:
            sync()
            started = time.perf_counter()
            decoded = model.act(model.encode(batch), spaces)
            sync()
            inference.append(time.perf_counter() - started)
            for space, action in zip(spaces, decoded, strict=True):
                space.command(action, revision=space.revision)
    engine_ms = {}
    if args.engine is not None:
        with EngineClient(args.engine) as client:
            commands = [
                {
                    "cmd": "start_run",
                    "character": "Ironclad",
                    "seed": "autospire-probe-01",
                    "ascension": 0,
                },
                {"cmd": "action", "action": "choose_option", "args": {"option_index": 0}},
            ]
            for name, command in zip(("start_run", "neow_choice"), commands, strict=True):
                started = time.perf_counter()
                state = client.request(command)
                engine_ms[name] = (time.perf_counter() - started) * 1000
            space = ActionSpace.from_response(state)
            started = time.perf_counter()
            state = client.submit(
                next(p for p in space.commands if p[0] == "select_map_node"),
                revision=space.revision,
            )
            engine_ms["enter_combat"] = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            client.submit(("end_turn",), revision=state["autospire"]["revision"])
            engine_ms["end_turn"] = (time.perf_counter() - started) * 1000
    report = {
        "device": args.device,
        "dtype": "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": args.batch_size,
        "samples": len(records),
        "entity_counts": [len(r[0].entities) for r in records],
        "phases": sorted(
            {
                next(e for e in r[0].entities if e.ref == "context").categories["phase"]
                for r in records
            }
        ),
        "training_steps": args.steps,
        "warmup_steps": 2,
        "final_loss": last_loss,
        "prepare_and_transfer_ms": preparation_ms,
        "train_median_step_ms": statistics.median(elapsed) * 1000,
        "train_observations_per_second": count / sum(elapsed),
        "decode_observations_per_second": len(records) / sum(inference),
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mps_allocated_bytes": torch.mps.current_allocated_memory()
        if args.device == "mps"
        else None,
        "mps_driver_bytes": torch.mps.driver_allocated_memory() if args.device == "mps" else None,
        "engine_single_samples_ms": engine_ms,
        "vocabulary_fingerprint": vocabulary.fingerprint(),
        "schema": model.policy_config.tensor_schema,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
