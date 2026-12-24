"""Measure one independent training or frozen collection experiment per process."""

import argparse
import asyncio
import gzip
import json
import os
import platform
import resource
import shutil
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from autospire.cli.bench import add_bench_arguments
from autospire.config import PROJECT_CONFIG, ModelConfig, TrainingConfig, integer, preset_paths, read_config
from autospire.host_workers import host_workers
from autospire.training import online as training_online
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


def profile_update(root: Path, target: int):
    """Instrument only the last excluded warmup update on the learner thread."""
    from autospire.bench.profiling import _on_nth_update

    def capture(run):
        activities = [torch.profiler.ProfilerActivity.CPU]
        if default_device().type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=True,
        ) as profiler:
            result = run()
        averages = profiler.key_averages()
        for metric in ("self_cpu_time_total", "self_device_time_total")[:len(activities)]:
            (root / f"{metric}.txt").write_text(averages.table(sort_by=metric, row_limit=40))
        raw_trace = root / "update_trace.json"
        profiler.export_chrome_trace(str(raw_trace))
        with raw_trace.open("rb") as src, gzip.open(root / "update_trace.json.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        raw_trace.unlink(missing_ok=True)
        return result

    return _on_nth_update(target, capture)


def main(
    argv: Sequence[str] | None = None,
    *,
    project_config: Path = PROJECT_CONFIG,
    emit: Emit = lambda _: None,
    archive_root: Path | None = None,
    archive_remote: Any = None,
    dashboard_remote: Any = None,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_bench_arguments(parser, archive_root=archive_root)
    args = parser.parse_args(argv)
    run_benchmark(
        args,
        parser=parser,
        project_config=project_config,
        emit=emit,
        archive_root=archive_root,
        archive_remote=archive_remote,
        dashboard_remote=dashboard_remote,
    )


def run_benchmark(
    args: argparse.Namespace,
    *,
    parser: argparse.ArgumentParser,
    project_config: Path = PROJECT_CONFIG,
    emit: Emit = lambda _: None,
    archive_root: Path | None = None,
    archive_remote: Any = None,
    dashboard_remote: Any = None,
) -> None:
    if args.archive is None and archive_root is not None:
        args.archive = archive_root
    root = args.output
    if args.mode == "summarize":
        from autospire.bench.online import summarize_online
        print(json.dumps(summarize_online(root, args.warmup, args.drain), ensure_ascii=False, allow_nan=False))
        return
    if args.mode == "summarize-ab":
        if args.candidate is None:
            parser.error("summarize-ab requires BASE_DIR and CAND_DIR")
        from autospire.bench.online import format_ab_summary, format_run_summary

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
        args.gpu_telemetry = args.gpu_telemetry or os.getenv("AUTOSPIRE_GPU_TELEMETRY") == "1"
        if args.diagnostics and not args.gpu_telemetry:
            parser.error("--diagnostics requires --gpu-telemetry")
        args.nvtx = args.nvtx or os.getenv("AUTOSPIRE_NVTX") == "1"
        if args.concurrency is None or args.batch is None:
            parsed_defaults = TrainingConfig.from_json(fields)
            if args.concurrency is None:
                args.concurrency = parsed_defaults.rollout.concurrency
            if args.batch is None:
                args.batch = parsed_defaults.rollout.batch_size
        if args.rounds is None:
            args.rounds = integer(fields, "rounds") if "rounds" in fields else 10
        if args.groups is None:
            args.groups = integer(fields, "groupsPerRound")
        if args.timeline and args.profile_update:
            parser.error("--timeline requires online mode without --profile-update")
        if args.profile_update and args.warmup < 1:
            parser.error("--profile-update requires at least one warmup round")
        if args.memory_snapshot and args.warmup < 1:
            parser.error("--memory-snapshot requires at least one warmup round")
        if (args.cuda_profile_round is not None or args.cuda_profile_end_round is not None) and args.cuda_profile_range is None:
            parser.error("--cuda-profile-round and --cuda-profile-end-round require --cuda-profile-range")
        if args.cuda_profile_range is not None:
            if args.timeline or args.profile_update or args.memory_snapshot or args.cpu_profile:
                parser.error("--cuda-profile-range cannot be combined with --timeline, --profile-update, --memory-snapshot, or --cpu-profile")
            if args.cuda_profile_round is None:
                args.cuda_profile_round = args.warmup + 1
            if args.cuda_profile_end_round is None:
                args.cuda_profile_end_round = args.cuda_profile_round
            if not 1 <= args.cuda_profile_round <= args.rounds:
                parser.error("--cuda-profile-round must be within [1, rounds]")
            if not args.cuda_profile_round <= args.cuda_profile_end_round <= args.rounds:
                parser.error("--cuda-profile-end-round must be within [cuda_profile_round, rounds]")
        if args.drain < 0 or not 0 <= args.warmup < args.rounds - args.drain:
            parser.error("warmup and drain must leave at least one measured round")
    else:
        if (
            args.timeline or args.profile_update or args.nvtx
            or args.cuda_profile_range is not None or args.cuda_profile_round is not None
            or args.cuda_profile_end_round is not None
            or args.memory_snapshot or args.cpu_profile or args.checkpoint is not None
        ):
            parser.error("profiling and checkpoint options require online mode")
        if args.concurrency is None:
            args.concurrency = 4
        if args.batch is None:
            args.batch = 4

    fields.update(trainingSeed=args.seed, rolloutConcurrency=args.concurrency,
                  rolloutBatchSize=args.batch, onlineMaximumInFlight=args.concurrency)
    archive = args.archive / root.name if args.archive and args.archive.resolve() != root.resolve().parent else None
    if archive and archive.exists():
        parser.error(f"archive already exists: {archive}. Choose a new output name.")
    if archive_remote is not None and archive_remote.exists(f"bench/{root.name}"):
        parser.error(f"remote archive already exists: {archive_remote.target(f'bench/{root.name}')}. Choose a new output name.")

    restored = None
    start_round = 0
    if args.mode == "online":
        if args.checkpoint is not None:
            from autospire.training.checkpoint_store import restore_checkpoint

            restored = restore_checkpoint(args.checkpoint, root)
            start_round = restored.completed_rounds
        if isinstance(evaluation := fields.get("evaluation"), dict):
            evaluation["everyRounds"] = start_round + args.rounds + 1
        if args.fixed_openings and isinstance(curriculum := fields.get("curriculum"), dict):
            curriculum.pop("roleSampling", None)
        fields.update(rounds=start_round + args.rounds, groupsPerRound=args.groups)
    config = TrainingConfig.from_json(fields)
    fields["trainingMemoryBudgetMiB"] = config.training_memory_budget_mib
    model = ModelConfig.from_json(read_config(args.model))

    def finish(filename: str) -> None:
        summary_files = (filename, "setup.json", "summary.txt", "gpu-summary.json", "events.jsonl",
                         "self_cpu_time_total.txt", "self_device_time_total.txt",
                         "update_trace.json.gz", "memory_snapshot.pickle", "memory_summary.json",
                         "cpu_profile.json", "cpu_profile.md")
        if archive:
            archive.mkdir(parents=True)
            for name in summary_files:
                if (root / name).is_file():
                    shutil.copyfile(root / name, archive / name)
            print(f"[bench] archived -> {archive}", file=sys.stderr, flush=True)
        if archive_remote is not None:
            remote_dir = f"bench/{root.name}"
            archive_remote.upload_files([
                (root / name, f"{remote_dir}/{name}") for name in summary_files if (root / name).is_file()
            ])
            print(f"[bench] archived -> {archive_remote.target(remote_dir)}", file=sys.stderr, flush=True)
        if dashboard_remote is not None:
            from autospire.training.dashboard_publish import publish_benchmark_snapshot

            publish_benchmark_snapshot(dashboard_remote, root.name, root)
        print(root / filename)

    if restored is None:
        root.mkdir(parents=True)
    setup_payload = {
        "environment": environment(), "model": model.to_json(), "training": fields,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not callable(v)},
    }
    save(root / "setup.json", setup_payload)
    start = perf_counter()

    recorder = None
    if args.mode == "online" and args.gpu_telemetry:
        from autospire.bench.gpu_diagnostics import GpuTelemetryRecorder
        recorder = GpuTelemetryRecorder()

    cuda_window = None
    if args.mode == "online" and args.cuda_profile_range is not None:
        from autospire.bench.profiling import CudaProfileWindow
        if args.cuda_profile_end_round != args.cuda_profile_round:
            cuda_window = CudaProfileWindow(
                args.cuda_profile_range,
                start_round + args.cuda_profile_round,
                end_round=start_round + args.cuda_profile_end_round,
            )
        else:
            cuda_window = CudaProfileWindow(args.cuda_profile_range, start_round + args.cuda_profile_round)

    cpu_sampler = None
    if args.mode == "online" and args.cpu_profile:
        from autospire.bench.profiling import CpuSampler
        cpu_sampler = CpuSampler(start_round + args.warmup + 1)

    def progress_emit(row: Any) -> None:
        emit(row)
        if recorder is not None:
            recorder.on_event(row)
        if cuda_window is not None:
            cuda_window.on_event(row)
        if cpu_sampler is not None:
            cpu_sampler.on_event(row)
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
                f"[bench] round {row['round']}/{start_round + args.rounds} "
                f"dec={decs} rate={rate:.1f}/s int={interval:.2f}s "
                f"cap={cap_s:.2f}s upd={upd_s:.2f}s{suffix} "
                f"elapsed={elapsed:.1f}s peak_rss={rss_mib:.0f}MiB",
                file=sys.stderr, flush=True,
            )

    gpu_summary: dict[str, Any] | None = None
    if args.mode == "online":
        from autospire.bench.gpu_diagnostics import save_gpu_summary
        from autospire.bench.profiling import memory_snapshot_update, nvtx_instrument
        from autospire.bench.timeline import timeline
        from autospire.gpu_telemetry import monitor_gpu

        diag_ctx = recorder.diagnostics() if recorder is not None and args.diagnostics else nullcontext()
        with (
            monitor_gpu() if recorder is not None else nullcontext() as gpu_samples,
            diag_ctx,
            nvtx_instrument(enabled=args.nvtx),
            cuda_window.context() if cuda_window is not None else nullcontext(),
            cpu_sampler.context(root) if cpu_sampler is not None else nullcontext(),
            profile_update(root, args.warmup) if args.profile_update else nullcontext(),
            memory_snapshot_update(root, args.warmup) if args.memory_snapshot else nullcontext(),
            timeline() if args.timeline else nullcontext() as trace,
        ):
            asyncio.run(training_online.train_configured_online(model, config, root, emit=progress_emit, restored=restored))
        from autospire.bench.online import _summarize, format_run_summary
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
        from autospire.bench.frozen import measure_frozen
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
