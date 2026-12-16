"""Measure one independent training or frozen collection experiment per process."""

import argparse
import asyncio
import json
import os
import platform
import resource
import shutil
import sys
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from autospire.config import ModelConfig, TrainingConfig, integer, read_config
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.training import online
from autospire.training._support import Emit
from kernels.torch_device import default_device


def peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def environment() -> dict[str, Any]:
    device = default_device()
    workers = host_workers()
    return {
        "system": platform.platform(), "architecture": platform.machine(), "cpus": os.process_cpu_count(),
        "python": platform.python_version(), "torch": str(torch.__version__), "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda": torch.version.cuda,
        "rust_workers": os.environ.get("AUTOSPIRE_RUST_WORKERS"),
        "host_workers": {"rust": workers.rust, "settle": workers.settle, "prepare": workers.prepare},
        "rust_frame_mib": os.environ.get("AUTOSPIRE_RUST_FRAME_MIB"),
        "cuda_overrides": {k: v for k, v in os.environ.items() if k in (
            "AUTOSPIRE_CUDA_GRAPH", "AUTOSPIRE_CUDA_TRITON_KERNELS", "AUTOSPIRE_CUDA_GROUPED_MM",
            "AUTOSPIRE_CUDA_GRAPH_MAX_ENTRIES", "PYTORCH_CUDA_ALLOC_CONF",
        )},
    }


def save(path: Path, result: dict[str, Any]) -> None:
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload + "\n")


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def use_round_schedule(fields: JSONObject) -> None:
    """Drop streaming-only settings when reusing a training preset for a non-streaming benchmark."""
    fields.update(rolloutSchedule="round", maxPolicyLag=0)
    fields.pop("streamMicrobatchGroups", None)


def profile_update(root: Path, target: int):
    """Instrument only the last excluded warmup update on the learner thread."""
    train = online.train_rloo
    index = 0

    def wrapped(*args, **kwargs):
        nonlocal index
        index += 1
        if index != target:
            return train(*args, **kwargs)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if default_device().type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as profiler:
            result = train(*args, **kwargs)
        averages = profiler.key_averages()
        for metric in ("self_cpu_time_total", "self_device_time_total")[:len(activities)]:
            (root / f"{metric}.txt").write_text(averages.table(sort_by=metric, row_limit=40))
        return result

    return patch.object(online, "train_rloo", wrapped)


def _archive_outputs(root: Path, archive_root: Path) -> Path:
    dest = archive_root / root.name
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("benchmark.json", "gpu-summary.json", "setup.json", "summary.txt"):
        src = root / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    return dest


def main(
    argv: Sequence[str] | None = None,
    *,
    emit: Emit = lambda _: None,
    diagnostics: AbstractContextManager[None] | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = ("online",) if diagnostics is not None else ("online", "frozen", "summarize", "summarize-ab")
    parser.add_argument("mode", choices=modes)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path, help="candidate directory for summarize-ab")
    parser.add_argument("--model", type=Path, default=Path("configs/models/scene-20m-mingru-critic.yaml"))
    parser.add_argument("--training", type=Path, default=Path("configs/training/rloo-all-characters.yaml"))
    parser.add_argument("--seed", type=int, help="override trainingSeed from training config")
    parser.add_argument("--concurrency", type=positive, help="override rolloutConcurrency from training config")
    parser.add_argument("--batch", type=positive, help="override rolloutBatchSize from training config")
    parser.add_argument("--groups", type=positive, help="override groupsPerRound from training config")
    parser.add_argument("--rounds", type=positive, help="override rounds from training config")
    parser.add_argument("--warmup", type=int, default=3, help="initial online rounds to exclude")
    parser.add_argument("--drain", type=int, default=1, help="final online rounds to validate but exclude")
    parser.add_argument("--gpu-telemetry", action="store_true", help="sample nvidia-smi GPU telemetry into gpu-summary.json")
    parser.add_argument("--archive", type=Path, help="mirror summary artifacts into ARCHIVE/<output.name>/")
    parser.add_argument("--label", default="", help="optional display label for summary output")
    parser.add_argument("--base-label", default="base", help="baseline label for summarize-ab")
    parser.add_argument("--cand-label", default="cand", help="candidate label for summarize-ab")
    parser.set_defaults(timeline=False, profile_update=False, diagnostics=False)
    if diagnostics is None:
        parser.add_argument("--timeline", action="store_true", help="trace a separate online run, excluded from throughput")
        parser.add_argument("--profile-update", action="store_true", help="profile last Lag 0 warmup update")
        parser.add_argument("--diagnostics", action="store_true", help="instrument graph keys and learner update windows")
    else:
        parser.add_argument("--diagnostics", action="store_true", help="instrument graph keys and learner update windows")
    parser.add_argument("--schedule", choices=("round", "streaming"), help="override rolloutSchedule from training config")
    parser.add_argument("--lag", type=int, help="override maxPolicyLag from training config")
    parser.add_argument("--microbatch", type=positive, help="override streamMicrobatchGroups from training config")
    parser.add_argument("--objective", choices=("ppo", "cispo"), help="override policyObjective from training config")
    parser.add_argument("--fixed-openings", action="store_true", help="rotate characters without adaptive role sampling")
    if diagnostics is None:
        parser.add_argument("--games", type=positive, default=8)
        parser.add_argument("--widths", nargs="+", type=positive, default=[1, 4, 16])
        parser.add_argument("--repeats", type=positive, default=5, help="minimum replay batches, rounded up to full passes")
    args = parser.parse_args(argv)
    root = args.output
    if args.mode == "summarize":
        from autospire.bench_online import summarize_online
        print(json.dumps(summarize_online(root, args.warmup, args.drain), ensure_ascii=False, allow_nan=False))
        return
    if args.mode == "summarize-ab":
        if args.candidate is None:
            parser.error("summarize-ab requires BASE_DIR and CAND_DIR")
        from autospire.bench_online import format_ab_summary, format_run_summary

        def _load_opt(path: Path) -> dict[str, Any] | None:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

        base_bench = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
        cand_bench = json.loads((args.candidate / "benchmark.json").read_text(encoding="utf-8"))
        base_gpu, cand_gpu = _load_opt(root / "gpu-summary.json"), _load_opt(args.candidate / "gpu-summary.json")
        base_setup, cand_setup = _load_opt(root / "setup.json"), _load_opt(args.candidate / "setup.json")
        print("\n\n".join((
            format_run_summary(f"BASE ({args.base_label})", base_bench, base_gpu, base_setup),
            format_run_summary(f"CAND ({args.cand_label})", cand_bench, cand_gpu, cand_setup),
            format_ab_summary(args.base_label, base_bench, args.cand_label, cand_bench, base_gpu, cand_gpu),
        )))
        return

    fields = read_config(args.training)
    if args.seed is None and "trainingSeed" in fields:
        args.seed = integer(fields, "trainingSeed", minimum=0)
    if args.seed is None or not 0 <= args.seed < 2**63:
        parser.error("provide --seed in [0, 2**63) or set trainingSeed in --training")

    if args.mode == "online":
        if args.schedule is None:
            args.schedule = str(fields.get("rolloutSchedule", "round"))
        if args.lag is None:
            args.lag = 0 if args.schedule == "round" else (
                integer(fields, "maxPolicyLag", minimum=0) if "maxPolicyLag" in fields else 1
            )
        if args.concurrency is None:
            args.concurrency = integer(fields, "rolloutConcurrency") if "rolloutConcurrency" in fields else 4
        if args.batch is None:
            args.batch = integer(fields, "rolloutBatchSize") if "rolloutBatchSize" in fields else 4
        if args.rounds is None:
            args.rounds = integer(fields, "rounds") if "rounds" in fields else 10
        if args.groups is None:
            args.groups = integer(fields, "groupsPerRound") if args.schedule == "streaming" else 1
        if args.timeline and args.profile_update:
            parser.error("--timeline requires online mode without --profile-update")
        if args.profile_update and (args.lag or args.warmup < 1):
            parser.error("--profile-update requires online Lag 0 with warmup")
        if args.drain < 0 or not 0 <= args.warmup < args.rounds - args.drain:
            parser.error("warmup and drain must leave at least one measured round")
        if args.schedule == "round" and args.lag != 0:
            parser.error("round requires --lag 0")
        if args.schedule == "streaming" and args.lag < 1:
            parser.error("streaming requires --lag >= 1")
    else:
        if args.timeline or args.profile_update:
            parser.error("--timeline and --profile-update require online mode")
        if args.concurrency is None:
            args.concurrency = 4
        if args.batch is None:
            args.batch = 4

    fields.update(trainingSeed=args.seed, rolloutConcurrency=args.concurrency,
                  rolloutBatchSize=args.batch, onlineMaximumInFlight=args.concurrency)
    if args.mode == "frozen" or args.schedule == "round":
        use_round_schedule(fields)
    else:
        fields.update(rolloutSchedule=args.schedule, maxPolicyLag=args.lag)
    if args.mode == "online":
        if isinstance(evaluation := fields.get("evaluation"), dict):
            evaluation["everyRounds"] = args.rounds + 1
        if args.fixed_openings and isinstance(curriculum := fields.get("curriculum"), dict):
            curriculum.pop("roleSampling", None)
        fields.update(rounds=args.rounds, groupsPerRound=args.groups, criticWarmupRounds=0)
        if args.microbatch is not None:
            fields["streamMicrobatchGroups"] = args.microbatch
        if args.objective is not None:
            fields["policyObjective"] = args.objective
    config = TrainingConfig.from_json(fields)
    fields["trainingMemoryBudgetMiB"] = config.training_memory_budget_mib
    model = ModelConfig.from_json(read_config(args.model))
    root.mkdir(parents=True)
    setup_payload = {
        "environment": environment(), "model": model.to_json(), "training": fields,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    save(root / "setup.json", setup_payload)
    start = perf_counter()

    recorder = None
    if args.mode == "online" and args.gpu_telemetry and diagnostics is None:
        from autospire.bench_gpu import GpuTelemetryRecorder
        recorder = GpuTelemetryRecorder()

    def progress_emit(row: Any) -> None:
        emit(row)
        if recorder is not None:
            recorder.on_event(row)
        if isinstance(row, dict) and row.get("type") == "rloo_round_committed":
            summary = row.get("summary")
            cap_s = summary.get("capture_seconds", 0.0) if isinstance(summary, dict) else 0.0
            upd_s = summary.get("update_seconds", 0.0) if isinstance(summary, dict) else 0.0
            ovl_s = row.get("capture_update_overlap_seconds", 0.0)
            rate = row.get("committed_policy_decisions_per_second", 0.0)
            decs = row.get("committed_policy_decisions", 0)
            interval = row.get("commit_interval_seconds", 0.0)
            elapsed = row.get("elapsed_seconds", 0.0)
            rss_mib = peak_rss_bytes() / 2**20
            extras: list[str] = []
            if ovl_s:
                extras.append(f"ovl={ovl_s:.2f}s")
            if isinstance(summary, dict):
                mean_lag = summary.get("mean_group_lag")
                max_lag = summary.get("max_group_lag")
                if mean_lag is not None and max_lag is not None:
                    extras.append(f"lag={mean_lag:.1f}/{max_lag}")
                vt = summary.get("vtrace_episodes")
                if vt:
                    extras.append(f"vt={vt}")
                vis = summary.get("critic_visible")
                if isinstance(vis, dict) and vis.get("stored_rows"):
                    extras.append(f"vis={vis.get('reused_rows', 0)}/{vis['stored_rows']}")
            suffix = (" " + " ".join(extras)) if extras else ""
            print(
                f"[bench] round {row['round']}/{args.rounds} "
                f"dec={decs} rate={rate:.1f}/s int={interval:.2f}s "
                f"cap={cap_s:.2f}s upd={upd_s:.2f}s{suffix} "
                f"elapsed={elapsed:.1f}s peak_rss={rss_mib:.0f}MiB",
                file=sys.stderr, flush=True,
            )

    gpu_summary: dict[str, Any] | None = None
    if args.mode == "online":
        from autospire.bench_gpu import monitor_gpu, save_gpu_summary
        from autospire.bench_timeline import timeline

        diag_ctx = (
            diagnostics if diagnostics is not None and args.diagnostics
            else recorder.diagnostics() if recorder is not None and args.diagnostics
            else nullcontext()
        )
        with (
            monitor_gpu() if recorder is not None else nullcontext() as gpu_samples,
            diag_ctx,
            profile_update(root, args.warmup) if args.profile_update else nullcontext(),
            timeline() if args.timeline else nullcontext() as trace,
        ):
            asyncio.run(online.train_configured_online(model, config, root, emit=progress_emit))
        from autospire.bench_online import _summarize, format_run_summary
        result = _summarize(root, args.warmup, args.drain)
        if trace is not None:
            save(root / "timeline.json", {"spans": trace})
            print(root / "timeline.json")
            return
        result.update(process_peak_rss_bytes=peak_rss_bytes(), elapsed_seconds=perf_counter() - start)
        save(root / "benchmark.json", result)
        if recorder is not None and gpu_samples is not None:
            gpu_summary = save_gpu_summary(root, recorder.snapshot(gpu_samples))
        label = args.label or root.name
        summary_text = format_run_summary(label, result, gpu_summary, setup_payload)
        (root / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
        print("\n" + summary_text, file=sys.stderr, flush=True)
        if args.archive is not None:
            archived = _archive_outputs(root, args.archive)
            print(f"[bench] archived -> {archived}", file=sys.stderr, flush=True)
        print(root / "benchmark.json")
        return
    else:
        from autospire.bench_frozen import measure_frozen
        print(
            f"[bench] frozen start games={args.games} concurrency={args.concurrency} "
            f"batch={args.batch} widths={args.widths}",
            file=sys.stderr, flush=True,
        )
        result = asyncio.run(measure_frozen(model, config, args.games, args.widths, args.repeats))
        steady = result.get("phases", {}).get("steady", {}) if isinstance(result, dict) else {}
        print(
            f"[bench] frozen done steady_dec_s={steady.get('decisions_per_second') or 0.0:.1f}/s "
            f"elapsed={perf_counter() - start:.1f}s peak_rss={peak_rss_bytes() / 2**20:.0f}MiB",
            file=sys.stderr, flush=True,
        )
    result.update(process_peak_rss_bytes=peak_rss_bytes(), elapsed_seconds=perf_counter() - start)
    save(root / "benchmark.json", result)
    print(root / "benchmark.json")


if __name__ == "__main__":
    main()
