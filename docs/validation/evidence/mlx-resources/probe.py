"""Bounded temporary probe; never exports trained weights or edits archives."""

import argparse
import gc
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx

from policy.flow_iql import FlowIQLModel
from policy.mlx_model import MLXPolicy
from training.analysis import _scene_batch_report
from training.config import parse_args
from training.data.transitions import load_transition_sidecar
from training.flow_iql_learning import make_target, update
from training.mlx_learning import update_bc
from training.model_setup import configure_model_runtime, model_config, parameter_report
from training.optimizers import build_optimizers
from training.preprocessing.loading import load_dataset
from training.process_memory import current_process_memory
from training.resource_measurement import measure_memory, time_updates
from training.runtime import initialize_runtime

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("median", "longest", "closed"))
parser.add_argument("precision", choices=("fp32", "bf16"))
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
options = parser.parse_args()
mode, precision, data, out = options.mode, options.precision, options.dataset, options.output
if out.exists():
    raise ValueError("probe output already exists; choose a fresh path")
out.parent.mkdir(parents=True, exist_ok=True)
args = parse_args(
    [
        "--measure",
        "--set",
        f"data.dataset={data}",
        "--set",
        "output.directory=/private/tmp/autospire-resource-unused",
        "--set",
        "runtime.device=gpu",
        "--set",
        f"runtime.precision={precision}",
        "--set",
        "logging.trackio=false",
        "--set",
        "optimizer.name=adamw",
    ]
)
report = dict(
    mode=mode,
    precision=precision,
    started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    status="initializing",
)


def save() -> None:
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def checkpoint(phase: str) -> None:
    report["phase"] = phase
    print(phase, flush=True)
    save()


def boundary() -> dict[str, int]:
    memory = current_process_memory()
    if memory["physical_footprint_bytes"] > 12 * 1024**3:
        raise RuntimeError("probe footprint exceeds 12 GiB at safe update boundary")
    return memory


try:
    report["runtime"] = initialize_runtime(args)
    report["device_info"] = mx.device_info()
    report["python"] = platform.python_version()
    report["os"] = platform.platform()
    # Enforce a finite Metal allocation ceiling; no automatic history truncation.
    report["allocator_memory_limit_bytes"] = 12 * 1024**3
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    checkpoint("loading")
    t = time.perf_counter()
    inputs = load_dataset(data)
    report["metadata_load_seconds"] = time.perf_counter() - t
    lengths = inputs.trace_lengths
    report["dataset"] = inputs.fingerprint
    report["trajectories"] = len(inputs.trajectories)
    ordered = sorted((length, index) for index, length in enumerate(lengths))
    certificates = None
    if mode == "closed":
        checkpoint("certification")
        started = time.perf_counter()
        certificates = load_transition_sidecar(
            data / "transitions-v1.json", dataset_fingerprint=inputs.fingerprint
        )
        report["sidecar_read_seconds"] = time.perf_counter() - started
        _, index = min(
            (len(certificates[entry.run_hash].transitions), index)
            for index, entry in enumerate(inputs.trajectories.entries)
            if certificates[entry.run_hash].mc_returns is not None
        )
    else:
        index = ordered[-1 if mode == "longest" else len(ordered) // 2][1]
    report["vocabulary_fingerprint"] = inputs.vocabulary.fingerprint()
    t = time.perf_counter()
    trajectory = inputs.trajectories[index]
    report["trajectory_read_seconds"] = time.perf_counter() - t
    entry = inputs.trajectories.entries[index]
    report["trajectory"] = dict(
        index=index,
        run_hash=entry.run_hash,
        identity=entry.identity,
        records=len(trajectory),
        decisions=sum(not s.space.terminal for s in trajectory),
        physical_positions=lengths[index],
    )
    checkpoint("model")
    model = (
        MLXPolicy(inputs.vocabulary, model_config(args), seed=args.seed)
        if mode in ("longest", "median")
        else FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    )
    configure_model_runtime(model, args)
    policy = model if isinstance(model, MLXPolicy) else model.policy
    report["model_config"] = asdict(policy.policy_config)
    report["layout"] = _scene_batch_report(policy, trajectory)
    mx.eval(model.parameters())
    report["parameters"] = parameter_report(model, build_optimizers(model, args))
    optimizer = build_optimizers(model, args)
    report["memory_before"] = boundary()
    if mode in ("longest", "median"):

        def run() -> dict[str, float | int]:
            return update_bc(policy, optimizer, [[trajectory]], chunk_size=64, recompute=True)

        checkpoint("timing")
        timing, details = time_updates(run, device="gpu", warmup=1, steps=1)
        report["timing"] = timing
        report["details"] = details
        report["decisions_per_second"] = (
            report["trajectory"]["decisions"] / timing["seconds_median"]
        )
        report["memory_after_timing"] = boundary()
        checkpoint("memory")
        report["memory"] = measure_memory(run, device="gpu", interval_ms=10.0)
        report["updates"] = 3
    else:
        assert certificates is not None
        certificate = certificates[entry.run_hash]
        report["certificate"] = dict(
            run_hash=certificate.run_hash,
            decisions=len(certificate.transitions),
            mc_closed=certificate.mc_returns is not None,
            td_valid=sum(t.td_valid for t in certificate.transitions),
            terminated=sum(t.terminated for t in certificate.transitions),
            evidence=sorted(set(t.evidence for t in certificate.transitions)),
            metadata=certificate.metadata,
        )
        del certificates
        gc.collect()
        report["stages"] = {}
        ema = None
        for stage in ("bc", "mc", "joint"):
            checkpoint(stage)
            if stage == "joint":
                ema = make_target(model, args)

            def run() -> dict[str, float | int]:
                return update(
                    model,
                    optimizer,
                    [([trajectory], (certificate,))],
                    stage=stage,
                    args=args,
                    ema=ema,
                )

            timing, details = time_updates(run, device="gpu", warmup=0, steps=1)
            report["stages"][stage] = dict(
                timing=timing,
                details=details,
                memory=boundary(),
                peak_active_bytes=mx.get_peak_memory(),
            )
            mx.reset_peak_memory()
            save()
        report["updates"] = 3
        report["ema_updates"] = ema.update_count
    report["memory_after"] = boundary()
    report["status"] = "complete"
except BaseException as e:
    report["status"] = "failed"
    report["error"] = f"{type(e).__name__}: {e}"
    raise
finally:
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    print(out, flush=True)
