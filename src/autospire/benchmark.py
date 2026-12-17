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
from autospire.presets import PROJECT_CONFIG, preset_paths
from autospire.training import online
from autospire.training._support import Emit
from kernels.torch_device import default_device


def peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def environment() -> dict[str, Any]:
    device = default_device()
    workers = host_workers()
    return {
        "commit": os.getenv("AUTOSPIRE_REVISION"),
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


def main(
    argv: Sequence[str] | None = None,
    *,
    project_config: Path = PROJECT_CONFIG,
    emit: Emit = lambda _: None,
    archive_root: Path | None = None,
    archive_remote: Any = None,
    diagnostics: AbstractContextManager[None] | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = ("online",) if diagnostics is not None else ("online", "frozen", "summarize", "summarize-ab")
    parser.add_argument("mode", choices=modes)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path, help="candidate directory for summarize-ab")
    parser.add_argument("--model", type=Path, help="override the project model configuration")
    parser.add_argument("--training", type=Path, help="override the project training configuration")
    parser.add_argument("--seed", type=int, help="override trainingSeed from training config")
    parser.add_argument("--concurrency", type=positive, help="override rolloutConcurrency from training config")
    parser.add_argument("--batch", type=positive, help="override rolloutBatchSize from training config")
    parser.add_argument("--groups", type=positive, help="override groupsPerRound from training config")
    parser.add_argument("--rounds", type=positive, help="override rounds from training config")
    parser.add_argument("--warmup", type=int, default=3, help="initial online rounds to exclude")
    parser.add_argument("--drain", type=int, default=1, help="final online rounds to validate but exclude")
    parser.add_argument("--gpu-telemetry", action="store_true", help="sample nvidia-smi GPU telemetry into gpu-summary.json")
    parser.add_argument("--archive", type=Path, default=archive_root, help="mirror summary artifacts into ARCHIVE/<output.name>/")
    parser.add_argument("--label", default="", help="optional display label for summary output")
    parser.add_argument("--base-label", default="base", help="baseline label for summarize-ab")
    parser.add_argument("--cand-label", default="cand", help="candidate label for summarize-ab")
    parser.set_defaults(timeline=False, profile_update=False, diagnostics=False)
    if diagnostics is None:
        parser.add_argument("--timeline", action="store_true", help="trace a separate online run, excluded from throughput")
        parser.add_argument("--profile-update", action="store_true", help="profile last warmup update")
        parser.add_argument("--diagnostics", action="store_true", help="instrument graph keys and learner update windows")
    else:
        parser.add_argument("--diagnostics", action="store_true", help="instrument graph keys and learner update windows")
    parser.add_argument("--bootstrap-rounds", type=int, help="initial full-episode RLOO updates")
    parser.add_argument("--rloo-every-rounds", type=int, help="RLOO period after bootstrap (0 for GAE only)")
    parser.add_argument("--gae-horizon", type=positive, help="decisions collected per GAE environment")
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

    paths = preset_paths(project_config, model=args.model, training=args.training)
    args.model, args.training = paths["model"], paths["training"]
    fields = read_config(args.training)
    if args.seed is None and "trainingSeed" in fields:
        args.seed = integer(fields, "trainingSeed", minimum=0)
    if args.seed is None or not 0 <= args.seed < 2**63:
        parser.error("provide --seed in [0, 2**63) or set trainingSeed in --training")

    if args.mode == "online":
        if args.concurrency is None:
            args.concurrency = integer(fields, "rolloutConcurrency") if "rolloutConcurrency" in fields else 4
        if args.batch is None:
            args.batch = integer(fields, "rolloutBatchSize") if "rolloutBatchSize" in fields else 4
        if args.rounds is None:
            args.rounds = integer(fields, "rounds") if "rounds" in fields else 10
        if args.groups is None:
            args.groups = integer(fields, "groupsPerRound")
        if args.timeline and args.profile_update:
            parser.error("--timeline requires online mode without --profile-update")
        if args.profile_update and args.warmup < 1:
            parser.error("--profile-update requires at least one warmup round")
        if args.drain < 0 or not 0 <= args.warmup < args.rounds - args.drain:
            parser.error("warmup and drain must leave at least one measured round")
    else:
        if args.timeline or args.profile_update:
            parser.error("--timeline and --profile-update require online mode")
        if args.concurrency is None:
            args.concurrency = 4
        if args.batch is None:
            args.batch = 4

    fields.update(trainingSeed=args.seed, rolloutConcurrency=args.concurrency,
                  rolloutBatchSize=args.batch, onlineMaximumInFlight=args.concurrency)
    if args.mode == "online":
        if isinstance(evaluation := fields.get("evaluation"), dict):
            evaluation["everyRounds"] = args.rounds + 1
        if args.fixed_openings and isinstance(curriculum := fields.get("curriculum"), dict):
            curriculum.pop("roleSampling", None)
        fields.update(rounds=args.rounds, groupsPerRound=args.groups)
        for key, value in (("bootstrapRounds", args.bootstrap_rounds), ("rlooEveryRounds", args.rloo_every_rounds),
                           ("gaeHorizon", args.gae_horizon)):
            if value is not None:
                fields[key] = value
    config = TrainingConfig.from_json(fields)
    fields["trainingMemoryBudgetMiB"] = config.training_memory_budget_mib
    model = ModelConfig.from_json(read_config(args.model))
    archive = args.archive / root.name if args.archive and args.archive.resolve() != root.resolve().parent else None
    if archive and archive.exists():
        parser.error(f"archive already exists: {archive}. Choose a new output name.")
    if archive_remote is not None and archive_remote.exists(f"bench/{root.name}"):
        parser.error(f"remote archive already exists: {archive_remote.target(f'bench/{root.name}')}. Choose a new output name.")

    def finish(filename: str) -> None:
        summary_files = (filename, "setup.json", "summary.txt", "gpu-summary.json", "events.jsonl",
                         "self_cpu_time_total.txt", "self_device_time_total.txt")
        if archive:
            archive.mkdir(parents=True)
            for name in summary_files:
                if (root / name).is_file():
                    shutil.copyfile(root / name, archive / name)
            print(f"[bench] archived -> {archive}", file=sys.stderr, flush=True)
        if archive_remote is not None:
            from autospire.storage import publish_benchmark_snapshot

            remote_dir = f"bench/{root.name}"
            for name in summary_files:
                if (root / name).is_file():
                    archive_remote.upload_file(root / name, f"{remote_dir}/{name}")
            publish_benchmark_snapshot(archive_remote, root.name, root)
            print(f"[bench] archived -> {archive_remote.target(remote_dir)}", file=sys.stderr, flush=True)
        print(root / filename)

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
            rate = row.get("committed_policy_decisions_per_second", 0.0)
            decs = row.get("committed_policy_decisions", 0)
            interval = row.get("commit_interval_seconds", 0.0)
            elapsed = row.get("elapsed_seconds", 0.0)
            rss_mib = peak_rss_bytes() / 2**20
            extras: list[str] = []
            if isinstance(summary, dict):
                extras.append(f"terminal={summary['terminal_runs']}")
                vis = summary.get("critic_visible")
                if isinstance(vis, dict) and vis.get("stored_rows"):
                    extras.append(f"vis={vis.get('reused_rows', 0)}/{vis['stored_rows']}")
            suffix = (" " + " ".join(extras)) if extras else ""
            print(
                f"[bench] round {row['round']}/{args.rounds} {row['credit_mode'].upper()} "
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
            finish("timeline.json")
            return
        result.update(process_peak_rss_bytes=peak_rss_bytes(), elapsed_seconds=perf_counter() - start)
        save(root / "benchmark.json", result)
        if recorder is not None and gpu_samples is not None:
            gpu_summary = save_gpu_summary(root, recorder.snapshot(gpu_samples))
        label = args.label or root.name
        summary_text = format_run_summary(label, result, gpu_summary, setup_payload)
        (root / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
        print("\n" + summary_text, file=sys.stderr, flush=True)
        finish("benchmark.json")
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
    finish("benchmark.json")


if __name__ == "__main__":
    main()
