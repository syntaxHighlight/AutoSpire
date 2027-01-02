from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire import bench as benchmark
from autospire.bench import cuda_profile, profiling
from autospire.training import rloo


def test_nvtx_instrument_balances_push_pop_and_restores_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(profiling, "_cuda_active", lambda: True)
    monkeypatch.setattr(profiling, "_nvtx_push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(profiling, "_nvtx_pop", lambda: events.append(("pop", "")))

    orig_prepare = rloo._prepare

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(rloo, "_prepare", boom)
    with pytest.raises(RuntimeError, match="boom"), profiling.nvtx_instrument(enabled=True):
        rloo._prepare()

    assert rloo._prepare is boom
    assert events == [("push", "learner/prepare"), ("pop", "")]

    # Restore original for cleanliness.
    monkeypatch.setattr(rloo, "_prepare", orig_prepare)


@pytest.mark.parametrize("mode", ["round", "capture", "update"])
def test_cuda_profile_window_brackets_target_phase(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    log: list[str] = []
    monkeypatch.setattr(profiling, "_cuda_sync", lambda: log.append("sync"))
    monkeypatch.setattr(profiling, "_cuda_profiler_start", lambda: log.append("start"))
    monkeypatch.setattr(profiling, "_cuda_profiler_stop", lambda: log.append("stop"))

    calls: list[int] = []
    monkeypatch.setattr(profiling.online, "train_rloo", lambda *a, **kw: calls.append(len(calls) + 1) or "ok")

    window = profiling.CudaProfileWindow(mode, target_round=2)  # type: ignore[arg-type]
    with window.context():
        for rnd in (1, 2, 3):
            window.on_event({"type": "rloo_round_started", "round": rnd})
            window.on_event({"type": "rloo_update_started", "round": rnd})
            profiling.online.train_rloo()
            window.on_event({"type": "rloo_round_committed", "round": rnd})

    assert log == ["sync", "start", "sync", "stop"]
    assert calls == [1, 2, 3]


def test_cuda_profile_window_supports_multi_round_range(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[tuple[str, int]] = []
    current = 0
    monkeypatch.setattr(profiling, "_cuda_sync", lambda: None)
    monkeypatch.setattr(profiling, "_cuda_profiler_start", lambda: log.append(("start", current)))
    monkeypatch.setattr(profiling, "_cuda_profiler_stop", lambda: log.append(("stop", current)))

    window = profiling.CudaProfileWindow("round", target_round=2, end_round=4)
    with window.context():
        for rnd in (1, 2, 3, 4, 5):
            current = rnd
            window.on_event({"type": "rloo_round_started", "round": rnd})
            window.on_event({"type": "rloo_round_committed", "round": rnd})

    assert log == [("start", 2), ("stop", 4)]


def test_nvtx_instrument_patches_native_capture_and_publish_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(profiling, "_cuda_active", lambda: True)
    monkeypatch.setattr(profiling, "_nvtx_push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(profiling, "_nvtx_pop", lambda: events.append(("pop", "")))

    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.recipe_policy import RecipePolicy

    monkeypatch.setattr(ActorGraphs, "prepare_native_batch", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(RecipePolicy, "publish_compute_weights", lambda *_a, **_kw: None)
    with profiling.nvtx_instrument(enabled=True):
        ActorGraphs.prepare_native_batch(None, None, None)  # type: ignore[arg-type]
        RecipePolicy.publish_compute_weights(None)  # type: ignore[arg-type]

    assert events == [
        ("push", "actor/prepare_native"),
        ("pop", ""),
        ("push", "model/publish_weights"),
        ("pop", ""),
    ]


def test_summarize_memory_snapshot_tracks_peak_and_frames() -> None:
    snapshot = {
        "segments": [
            {"total_size": 10 * 2**20, "allocated_size": 6 * 2**20},
            {"total_size": 10 * 2**20, "allocated_size": 2 * 2**20},
        ],
        "device_traces": [
            [
                {"action": "segment_alloc", "size": 20 * 2**20},
                {
                    "action": "alloc",
                    "addr": 1,
                    "size": 4 * 2**20,
                    "frames": [{"filename": "/repo/src/autospire/training/rloo.py", "line": 10, "name": "train_rloo"}],
                },
                {
                    "action": "alloc",
                    "addr": 2,
                    "size": 12 * 2**20,
                    "frames": [{"filename": "/repo/src/kernels/torch_scene_attention.py", "line": 42, "name": "attn"}],
                },
                {"action": "free_completed", "addr": 2, "size": 12 * 2**20},
            ]
        ],
    }
    summary = profiling.summarize_memory_snapshot(snapshot)
    assert summary["peak_allocated_bytes"] == 20 * 2**20
    assert summary["peak_reserved_bytes"] == 20 * 2**20
    assert summary["fragmentation_ratio"] == pytest.approx(0.0, abs=1e-4)
    assert summary["top_allocations_at_peak"][0]["frame"] == "torch_scene_attention.py:42:attn"
    assert summary["top_allocations_at_peak"][0]["mib"] == 12.0


def test_summarize_memory_snapshot_accounts_for_initial_live_vram() -> None:
    # 100 MiB already live before recording starts; transient 50 MiB spike during trace.
    snapshot = {
        "segments": [{"total_size": 200 * 2**20, "allocated_size": 100 * 2**20}],
        "device_traces": [
            [
                {"action": "alloc", "addr": 10, "size": 50 * 2**20, "frames": []},
                {"action": "free_completed", "addr": 10, "size": 50 * 2**20},
            ]
        ],
    }
    summary = profiling.summarize_memory_snapshot(snapshot)
    assert summary["peak_allocated_bytes"] == 150 * 2**20
    assert summary["peak_reserved_bytes"] == 200 * 2**20


def test_benchmark_profile_update_writes_gzipped_chrome_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online as training_online

    monkeypatch.setattr(benchmark, "default_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(training_online, "train_rloo", lambda: "updated")

    class FakeAverages:
        def table(self, *, sort_by: str, row_limit: int) -> str:
            return f"table:{sort_by}:{row_limit}"

    class FakeProfiler:
        def key_averages(self) -> FakeAverages:
            return FakeAverages()

        def export_chrome_trace(self, path: str) -> None:
            Path(path).write_text('{"traceEvents":[{"name":"op"}]}', encoding="utf-8")

    monkeypatch.setattr(benchmark.torch.profiler, "profile", lambda **_kw: nullcontext(FakeProfiler()))

    with benchmark.profile_update(tmp_path, target=1):
        assert training_online.train_rloo() == "updated"

    assert (tmp_path / "self_cpu_time_total.txt").read_text() == "table:self_cpu_time_total:40"
    assert not (tmp_path / "update_trace.json").exists()
    gz = tmp_path / "update_trace.json.gz"
    assert gz.is_file()
    assert json.loads(gzip.decompress(gz.read_bytes()))["traceEvents"][0]["name"] == "op"


def test_benchmark_cli_rejects_invalid_profiling_combinations(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(["online", str(tmp_path / "a"), "--cuda-profile-round", "2"])
    with pytest.raises(SystemExit, match="2"):
        benchmark.main([
            "online", str(tmp_path / "b"), "--rounds", "5", "--warmup", "3",
            "--cuda-profile-range", "update", "--profile-update",
        ])
    with pytest.raises(SystemExit, match="2"):
        benchmark.main([
            "online", str(tmp_path / "c"), "--rounds", "3", "--warmup", "1",
            "--cuda-profile-range", "round", "--cuda-profile-round", "5",
        ])
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(["frozen", str(tmp_path / "d")])


def test_benchmark_checkpoint_offsets_rounds_and_profilers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "run"
    fake_restored = SimpleNamespace(completed_rounds=100, directory=out_dir / "checkpoints" / "round-0100")

    def fake_restore(store: Path, experiment: Path):
        assert store == ckpt_dir
        experiment.mkdir(parents=True)
        return fake_restored

    seen: dict[str, object] = {}

    async def fake_train(model, config, root, *, emit, restored=None):
        seen["rounds"] = config.fields["rounds"]
        seen["eval_every"] = config.fields["evaluation"]["everyRounds"]
        seen["restored"] = restored

    from autospire.training import online as training_online

    monkeypatch.setattr("autospire.training.checkpoint_store.restore_checkpoint", fake_restore)
    monkeypatch.setattr(training_online, "train_configured_online", fake_train)
    monkeypatch.setattr(
        "autospire.bench.online._summarize",
        lambda *_a, **_kw: {
            "committed_policy_decisions_per_second": 1.0,
            "update_decisions_per_second": 1.0,
            "capture_decisions_per_second": 1.0,
            "commit_interval_seconds": 1.0,
            "capture_seconds": 0.5,
            "update_seconds": 0.5,
            "verification": {"terminal_runs": 1, "budget_exhausted": 0},
        },
    )
    monkeypatch.setattr("autospire.bench.online.format_run_summary", lambda *_a, **_kw: "summary")

    orig_cuda_window = profiling.CudaProfileWindow
    orig_cpu_sampler = profiling.CpuSampler

    def track_cuda(mode, target_round):
        seen["cuda_target"] = target_round
        return orig_cuda_window(mode, target_round)

    def track_cpu(target_round):
        seen["cpu_target"] = target_round
        return orig_cpu_sampler(target_round)

    monkeypatch.setattr(profiling, "CudaProfileWindow", track_cuda)
    monkeypatch.setattr(profiling, "CpuSampler", track_cpu)

    benchmark.main([
        "online", str(out_dir),
        "--checkpoint", str(ckpt_dir),
        "--rounds", "4", "--warmup", "2", "--drain", "0",
        "--cuda-profile-range", "round", "--cuda-profile-round", "3",
    ])

    assert seen["rounds"] == 104
    assert seen["eval_every"] == 105
    assert seen["restored"] is fake_restored
    assert seen["cuda_target"] == 103

    benchmark.main([
        "online", str(tmp_path / "run-cpu"),
        "--checkpoint", str(ckpt_dir),
        "--rounds", "4", "--warmup", "2", "--drain", "0",
        "--cpu-profile",
    ])
    assert seen["cpu_target"] == 103


def test_profile_cuda_analyzers_on_synthetic_nsys_and_ncu(tmp_path: Path) -> None:
    mod = cuda_profile

    # Synthetic Nsight Systems SQLite database.
    db = tmp_path / "profile.sqlite"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        INSERT INTO StringIds VALUES (1, 'triton_scene_attn'), (2, 'cudaStreamSynchronize');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000, 3000, 1, 7), (2500, 4500, 1, 0);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (4500, 5000, 1048576, 1);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1000, 5000, 2);
        INSERT INTO NVTX_EVENTS VALUES (1000, 5000, 'learner/joint_microbatch', NULL);
    """)
    conn.commit()
    conn.close()

    nsys_summary = mod.analyze_nsys_sqlite(db)
    assert nsys_summary["kernel_launches"] == 2
    assert nsys_summary["gpu_kernel_busy_pct"] == pytest.approx(87.5, abs=0.1)
    assert nsys_summary["gpu_total_busy_pct"] == pytest.approx(100.0, abs=0.1)
    assert nsys_summary["top_kernels"][0]["name"] == "triton_scene_attn"
    assert nsys_summary["top_kernels"][0]["graph_launches"] == 1
    assert nsys_summary["nvtx_ranges"][0]["name"] == "learner/joint_microbatch"
    assert "Nsight Systems Summary" in mod.format_nsys_markdown(nsys_summary)

    # Synthetic Nsight Compute CSV output with ==PROF== preamble and duplicate Memory Throughput units.
    csv_text = "\n".join([
        "==PROF== Connected to process 1234",
        '"ID","Process ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
        '"0","1234","triton_scene_attn","Duration","us","120.5"',
        '"0","1234","triton_scene_attn","Compute (SM) Throughput","%","62.0"',
        '"0","1234","triton_scene_attn","Memory Throughput","%","78.4"',
        '"0","1234","triton_scene_attn","Memory Throughput","byte/s","235000000000"',
        '"0","1234","triton_scene_attn","DRAM Throughput","%","71.0"',
        '"0","1234","triton_scene_attn","L2 Cache Throughput","%","55.2"',
        '"0","1234","triton_scene_attn","Achieved Occupancy","%","48.5"',
        '"0","1234","triton_scene_attn","Theoretical Occupancy","%","50.0"',
        '"0","1234","triton_scene_attn","Registers Per Thread","register/thread","64"',
        '"0","1234","triton_scene_attn","Block Limit Registers","block","2"',
        '"0","1234","triton_scene_attn","Block Limit Shared Mem","block","3"',
        '"0","1234","triton_scene_attn","No Eligible","%","41.2"',
    ])
    ncu_summary = mod.parse_ncu_csv(csv_text)
    assert ncu_summary["total_launches"] == 1
    k = ncu_summary["kernels"][0]
    assert k["kernel"] == "triton_scene_attn"
    assert k["avg_duration_us"] == 120.5
    assert k["sm_throughput_pct"] == 62.0
    assert k["mem_throughput_pct"] == 78.4
    assert k["mem_bandwidth_gb_s"] == 235.0
    assert k["block_limit_reg_smem"] == "2/3"
    assert k["no_eligible_pct"] == 41.2
    assert "Nsight Compute Summary" in mod.format_ncu_markdown(ncu_summary)


def test_cpu_sampler_writes_phase_separated_summary(tmp_path: Path) -> None:
    import time

    sampler = profiling.CpuSampler(target_round=2, interval_seconds=0.001)
    with sampler.context(tmp_path):
        sampler.on_event({"type": "rloo_round_started", "round": 2})
        time.sleep(0.015)
        sampler.on_event({"type": "rloo_update_started", "round": 2})
        time.sleep(0.015)
        sampler.on_event({"type": "rloo_round_committed", "round": 2})

    data = json.loads((tmp_path / "cpu_profile.json").read_text(encoding="utf-8"))
    assert data["target_round"] == 2
    assert data["phases"]["capture"]["ticks"] >= 1
    assert data["phases"]["update"]["ticks"] >= 1
    assert (tmp_path / "cpu_profile.md").is_file()


def test_nsys_analyzer_extracts_streams_and_idle_gaps(tmp_path: Path) -> None:
    db = tmp_path / "streams.sqlite"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER, streamId INTEGER);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k_actor'), (2, 'k_learner');
        -- Two overlapping streams at [0..200_000] and [100_000..300_000], then a 500_000 ns idle gap, then [800_000..1_000_000]
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (0, 200000, 1, 1, 7),
            (100000, 300000, 2, 0, 14),
            (800000, 1000000, 2, 0, 14);
        INSERT INTO NVTX_EVENTS VALUES
            (0, 1000000, 'learner/train_rloo', NULL),
            (250000, 850000, 'model/prepare_training_batch', NULL);
    """)
    conn.commit()
    conn.close()

    summary = cuda_profile.analyze_nsys_sqlite(db)
    assert len(summary["streams"]) == 2
    assert summary["multi_stream_overlap_ms"] == pytest.approx(0.1, abs=1e-3)
    assert summary["idle_gaps"]["count"] == 1
    assert summary["idle_gaps"]["total_ms"] == pytest.approx(0.5, abs=1e-3)
    assert summary["idle_gaps"]["by_nvtx"][0]["stage"] == "model/prepare_training_batch"
    md = cuda_profile.format_nsys_markdown(summary)
    assert "## GPU Stream Concurrency" in md
    assert "## GPU Idle Gaps (>100 us) by NVTX Stage" in md


def test_nsys_analyzer_distinguishes_unknown_stream_from_real_stream_zero(tmp_path: Path) -> None:
    # 1) Missing streamId column -> unknown stream, overlap/saved are None (not 0.0).
    db_missing = tmp_path / "missing_stream.sqlite"
    conn = sqlite3.connect(str(db_missing))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k_a');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 200000, 1, 0), (100000, 300000, 1, 0);
    """)
    conn.commit()
    conn.close()

    missing_summary = cuda_profile.analyze_nsys_sqlite(db_missing)
    assert missing_summary["streams"] == [{
        "stream_id": None,
        "kernel_launches": 2,
        "total_ms": 0.4,
        "merged_ms": 0.3,
    }]
    assert missing_summary["multi_stream_overlap_ms"] is None
    assert missing_summary["multi_stream_parallel_saved_ms"] is None
    missing_md = cuda_profile.format_nsys_markdown(missing_summary)
    assert "| unknown |" in missing_md
    assert "**n/a**" in missing_md

    # 2) NULL streamId rows mixed with known stream -> unknown row present, overlap/saved are None.
    db_null = tmp_path / "null_stream.sqlite"
    conn = sqlite3.connect(str(db_null))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER, streamId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k_a'), (2, 'k_b');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 200000, 1, 0, 7), (100000, 300000, 2, 0, NULL);
    """)
    conn.commit()
    conn.close()

    null_summary = cuda_profile.analyze_nsys_sqlite(db_null)
    assert {row["stream_id"] for row in null_summary["streams"]} == {7, None}
    assert null_summary["multi_stream_overlap_ms"] is None
    assert null_summary["multi_stream_parallel_saved_ms"] is None

    # 3) Explicitly observed stream 0 -> stream_id is 0 and deterministic 0.0 ms overlap.
    db_zero = tmp_path / "real_zero.sqlite"
    conn = sqlite3.connect(str(db_zero))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER, streamId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k_a');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 200000, 1, 0, 0), (200000, 400000, 1, 0, 0);
    """)
    conn.commit()
    conn.close()

    zero_summary = cuda_profile.analyze_nsys_sqlite(db_zero)
    assert zero_summary["streams"] == [{
        "stream_id": 0,
        "kernel_launches": 2,
        "total_ms": 0.4,
        "merged_ms": 0.4,
    }]
    assert zero_summary["multi_stream_overlap_ms"] == 0.0
    assert zero_summary["multi_stream_parallel_saved_ms"] == 0.0
    zero_md = cuda_profile.format_nsys_markdown(zero_summary)
    assert "| 0 |" in zero_md
    assert "**0.00 ms**" in zero_md


def test_cuda_profile_cli_rejects_option_abbreviations(tmp_path: Path) -> None:
    from autospire.cli import main as cli_main

    for argv in (
        ["nsys", str(tmp_path / "out"), "--rou", "5"],
        ["nsys", str(tmp_path / "out"), "--war", "3"],
        ["ncu", str(tmp_path / "out"), "--ker", "attn"],
        ["analyze-nsys", str(tmp_path / "p.sqlite"), "--out", str(tmp_path / "d")],
    ):
        with pytest.raises(SystemExit) as exc:
            cuda_profile.main(argv)
        assert exc.value.code == 2

    for cli_argv in (
        ["bench", "profile", "nsys", str(tmp_path / "out"), "--rou", "5"],
        ["bench", "profile", "nsys", str(tmp_path / "out"), "--war", "3"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli_main(cli_argv)
        assert exc.value.code == 2

    # Full option names still work end-to-end through `autospire bench profile`.
    db = tmp_path / "ok.sqlite"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, streamId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 100000, 0);
    """)
    conn.commit()
    conn.close()
    out_dir = tmp_path / "analyzed"
    assert cli_main(["bench", "profile", "analyze-nsys", str(db), "--out-dir", str(out_dir)]) == 0
    assert (out_dir / "nsys_summary.json").is_file()


def test_nvtx_targets_all_exist_and_are_callable() -> None:
    assert profiling._NVTX_TARGETS
    for owner, method_name, label in profiling._NVTX_TARGETS:
        assert isinstance(label, str) and label
        assert hasattr(owner, method_name), f"Missing NVTX target {owner!r}.{method_name}"
        assert callable(getattr(owner, method_name)), f"Non-callable NVTX target {owner!r}.{method_name}"


def test_profiler_hooks_composes_multiple_update_wrappers_without_nested_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.bench.gpu_diagnostics import GpuTelemetryRecorder

    order: list[str] = []
    monkeypatch.setattr(profiling, "_cuda_sync", lambda: order.append("sync"))
    monkeypatch.setattr(profiling, "_cuda_profiler_start", lambda: order.append("start"))
    monkeypatch.setattr(profiling, "_cuda_profiler_stop", lambda: order.append("stop"))

    hooks = profiling.ProfilerHooks()
    recorder = GpuTelemetryRecorder()
    window = profiling.CudaProfileWindow("update", target_round=2)

    orig_train_rloo = profiling.online.train_rloo
    with recorder.diagnostics(hooks=hooks), window.context(hooks=hooks):
        # Neither helper monkeypatches online.train_rloo directly when `hooks` is provided.
        assert profiling.online.train_rloo is orig_train_rloo
        assert hooks.has_update_hooks
        wrapped = hooks.wrap_update(lambda rnd: order.append(f"train:{rnd}") or rnd)
        for rnd in (1, 2, 3):
            window.on_event({"type": "rloo_update_started", "round": rnd})
            assert wrapped(rnd) == rnd

    assert len(recorder.updates) == 3
    assert order == ["train:1", "sync", "start", "train:2", "sync", "stop", "train:3"]


def test_cuda_profile_report_module_is_pure_stdlib() -> None:
    import ast

    report_path = Path(__file__).resolve().parents[2] / "src/autospire/bench/cuda_profile_report.py"
    tree = ast.parse(report_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"torch", "numpy", "autospire", "kernels"})
