import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from autospire.bench.online import format_ab_summary, format_run_summary, summarize_online
from autospire.training import online as training_online


@pytest.mark.parametrize(("args", "groups"), [([], 256), (["--groups", "24"], 24)])
def test_full_episode_benchmark_options_reach_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], groups: int,
) -> None:
    from autospire import bench as benchmark
    from autospire.config import TrainingConfig

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit, restored=None) -> None:
        assert config.fields["rolloutConcurrency"] == groups * 4
        assert "onlineMaximumInFlight" not in config.fields
        assert config.fields["groupsPerRound"] == groups and config.fields["rolloutBatchSize"] == 32
        assert config.rloo_options.critic_warmup_rounds == 0
        assert config.rollout_ascensions["Defect"] == 10 and config.rollout_ascensions["Silent"] == 10
        assert len(config.rollout_characters) == 6 and "Fool" in config.rollout_characters
        assert model.character_experts is not None and model.character_experts.characters == config.rollout_characters
        assert config.evaluation is not None and config.evaluation.every_rounds == 51
        raise Configured

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setattr(sys, "argv", [
        "bench_gpu.py", "online", str(tmp_path / "run"), "--seed", "7",
        "--rounds", "50", *args, "--concurrency", str(groups * 4), "--batch", "32",
    ])
    monkeypatch.setattr(training_online, "train_configured_online", inspect)
    with pytest.raises(Configured):
        benchmark.main()


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


@pytest.mark.parametrize("mode", ["online", "timeline"])
def test_benchmark_storage_keeps_results_across_fresh_workspaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from autospire.bench import timeline as bench_timeline
    from autospire.cli import main

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    root, drive = tmp_path / "trial", tmp_path / "drive"

    async def collect(*args, **kwargs):
        _run(root)
        (root / "self_cpu_time_total.txt").write_text("profile")

    run = AsyncMock(side_effect=collect)
    monkeypatch.setattr(training_online, "train_configured_online", run)
    monkeypatch.setattr(bench_timeline, "timeline", lambda **_: nullcontext([{"name": "span"}]))
    args = ["bench", "online"]
    options = ["--storage", str(drive), *(["--timeline"] if mode == "timeline" else [])]
    assert main([*args, str(root), "--rounds", "3", "--warmup", "1", *options]) == 0
    archived = drive / "bench/trial"
    result = "timeline.json" if mode == "timeline" else "benchmark.json"
    expected = {result, "setup.json", "events.jsonl", "self_cpu_time_total.txt"}
    if mode == "online":
        expected.add("summary.txt")
    assert {entry.name for entry in archived.iterdir()} == expected
    for name in expected:
        assert (archived / name).read_bytes() == (root / name).read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main([*args, str(tmp_path / "fresh/trial"), *options])
    run.assert_awaited_once()
    assert not (tmp_path / "fresh").exists()


def _run(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [{
        "type": "rloo_started", "completed_rounds": 0, "rounds": 3, "optimizer_updates": 0,
        "groups_per_round": 1, "group_size": 2, "rollout_concurrency": 2,
        "policy_id": "policy:0", "training_seed": "10",
    }]
    elapsed = 1.0
    for n in (1, 2, 3):
        updates = max(0, n - 2)
        behavior = f"policy:{updates}"
        updated = n != 3
        summary = {
            "planned_runs": 2, "valid_runs": 2, "capture_seconds": 2, "update_seconds": 1, "did_update": updated,
            "policy_decision_count": 10 * n, "policy_objective_decision_count": 9 * n,
            "device_batch_count": 1, "max_episode_batch_width": 2, "estimated_peak_active_bytes": 100 * n,
        }
        summary.update(critic_explained_variance=-0.1, policy_loss=0.3, critic_value_loss=1.0,
                       mean_return=0.02, terminal_runs=2, budget_exhausted=0,
                       actor_gradient_norm=4, actor_gradient_clip_scale=0.75,
                       critic_gradient_norm=3, critic_gradient_clip_scale=0.5,
                       critic_trunk_grad_cos=-0.3, critic_trunk_grad_ratio=1.2)
        actor = {
            "batch_triggers": {"native": 10},
            "requests": 10 * n, "batches": 10, "batch_widths": {str(n): 10},
            "sample_service_ms": 5, "host_prepare_service_ms": 5,
            "native_take_ms": None, "native_wait_ms": None, "native_submit_ms": None,
            "graph_buckets": {}, "resident_eager_batches": 0,
        }
        directory = path / "rollouts" / f"attempt-{n}"
        directory.mkdir(parents=True)
        slot = {"stop": "terminal", "failure_code": None, "steps": 6 * n, "policy_decisions": 5 * n}
        (directory / "groups.json").write_text(json.dumps({"groups": [{
            "model": {"policy_id": behavior},
            "lanes": [dict(run_id=f"r{n}-{i}", seed=f"GRP-A-{n}-1", character="Ironclad", ascension=0,
                           stop="terminal", failure=None, counts={"trusted_successors": 6 * n, "substantive": 5 * n})
                      for i in range(2)],
            "group": {"slots": [dict(slot, group_slot=i, run_id=f"r{n}-{i}") for i in range(2)],
                      "retried_slots": 0, "failures": {}, "retry_reasons": {}},
        }]}))
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps({
            "round": n, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": updates,
            "learnerOptimizerUpdatesBefore": n - 1, "captureAndQualificationWallSeconds": 2,
            "updateWallSeconds": 1, "summary": summary,
            "onlineRecipeBatching": actor,
        }))
        interval = 2 * n + 1
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n},
            {"type": "rloo_update_started", "round": n},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary,
                "behavior_policy_id": behavior, "behavior_optimizer_updates": updates, "optimizer_updates": min(n, 2),
                "policy_id": f"policy:{min(n, 2)}", "metrics": str(metrics), "committed_policy_decisions": 9 * n if updated else 0,
                "commit_interval_seconds": interval,
                "round_wall_seconds": 3, "elapsed_seconds": elapsed,
                "committed_policy_decisions_per_second": (9 * n if updated else 0) / interval,
                "checkpoint_wall_seconds": 0.2, "round_peak_device_active_bytes": 80 * n,
            },
        ])
    events.append({"type": "rloo_checkpoint_saved", "reason": "final", "round": 3, "policy_id": "policy:2"})
    _write(path, events)
    return events


def test_commit_intervals_include_skips_and_exclude_warmup(tmp_path: Path) -> None:
    _run(tmp_path)
    result = summarize_online(tmp_path, 1)
    assert result["committed_policy_decisions"] == 18
    assert result["eligible_policy_decisions"] == result["substantive_decisions"] == 50
    assert result["trusted_successors"] == 60
    assert result["updates"] == result["no_update_rounds"] == 1
    assert result["commit_interval_seconds"] == 12
    assert result["committed_policy_decisions_per_second"] == 18 / (12)
    assert result["update_decisions_per_second"] == 9
    assert result["memory"] == {"round_peak_active_bytes": 240, "estimated_peak_active_bytes": 300}
    assert result["actor"]["batch_widths"] == {"2": 10, "3": 10}
    assert result["actor"]["batch_triggers"] == {"native": 20}
    assert result["actor"]["sample_service_ms"] == 10
    assert result["actor"]["host_prepare_service_ms"] == 10
    assert result["actor"]["graph_fill_fraction"] is None
    assert result["actor"]["native_take_ms"] is None
    assert summarize_online(tmp_path, 2)["committed_policy_decisions_per_second"] == 0


def test_native_services_and_graph_fill_use_measured_totals(tmp_path: Path) -> None:
    _run(tmp_path)
    for n in (1, 2, 3):
        path = tmp_path / f"rollouts/attempt-{n}/metrics.json"
        data = json.loads(path.read_text())
        actor = data["onlineRecipeBatching"]
        actor.update(
            batch_triggers={"native": 10},
            native_take_ms=2 * n, native_wait_ms=4 * n, native_submit_ms=n,
            resident_eager_batches=10 - n,
            graph_buckets={"4": {"replays": n, "valid_rows": 128, "capacity_rows": n * 256}},
        )
        if n == 3:
            actor["graph_buckets"]["64@3072"] = {"replays": 1, "valid_rows": 2304, "capacity_rows": 3072}
            actor["resident_eager_batches"] -= 1
        path.write_text(json.dumps(data))

    summary = summarize_online(tmp_path, 1)["actor"]
    assert summary["native_take_ms"] == 10
    assert summary["native_wait_ms"] == 20
    assert summary["native_submit_ms"] == 5
    assert summary["host_prepare_service_ms"] == summary["sample_service_ms"] == 10
    assert summary["resident_eager_batches"] == 14
    assert summary["graph_buckets"]["4"] == {
        "replays": 5, "valid_rows": 256, "capacity_rows": 1280, "fill_fraction": 0.2,
    }
    assert summary["graph_buckets"]["64@3072"]["fill_fraction"] == 0.75
    assert summary["graph_replays"] == 6
    assert summary["graph_valid_rows"] == 2560
    assert summary["graph_capacity_rows"] == 4352
    assert summary["graph_fill_fraction"] == 2560 / 4352
    assert summarize_online(tmp_path, 1, 1)["actor"]["graph_fill_fraction"] == 128 / 512


def test_summary_reports_device_and_only_shows_vram_for_cuda(tmp_path: Path) -> None:
    _run(tmp_path)
    result = summarize_online(tmp_path, 1)
    cpu = format_run_summary("run", result, setup={"environment": {"device": "cpu", "accelerator": "arm"}})
    assert "cpu" in cpu and "peak_rss" in cpu and "vram" not in cpu
    gpu = format_run_summary("run", result, setup={"environment": {"device": "cuda:1", "accelerator": "L4"}})
    assert "cuda:1" in gpu and "L4" in gpu and "peak_vram_alloc" in gpu


def test_full_episodes_verify_terminal_runs_and_gradient_metrics(tmp_path: Path) -> None:
    _run(tmp_path)
    bench = summarize_online(tmp_path, 0)
    assert bench["verification"] == {"terminal_runs": 6, "budget_exhausted": 0}
    assert bench["committed_policy_decisions_per_second"] == 27 / (3 + 5 + 7)
    assert "terminal=6 budget_exhausted=0" in format_run_summary("run", bench)
    row = bench["rounds"][0]
    assert row["actor_gradient_clip_scale"] == 0.75 and row["critic_gradient_clip_scale"] == 0.5
    assert row["actor_gradient_norm"] == 4 and row["critic_gradient_norm"] == 3


@pytest.mark.parametrize("field", ["terminal_runs", "budget_exhausted", "planned_runs", "valid_runs"])
def test_inconsistent_run_totals_are_rejected(tmp_path: Path, field: str) -> None:
    events = _run(tmp_path)
    event = next(e for e in events if e["type"] == "rloo_round_committed")
    event["summary"][field] += 1
    path = Path(event["metrics"])
    data = json.loads(path.read_text())
    data["summary"] = event["summary"]
    path.write_text(json.dumps(data))
    _write(tmp_path, events)
    with pytest.raises(ValueError, match="Incomplete rollouts"):
        summarize_online(tmp_path, 0)


@pytest.mark.parametrize("field", ["steps", "policy_decisions", "retry_reasons"])
def test_benchmark_rejects_conflicting_evidence(tmp_path: Path, field: str) -> None:
    _run(tmp_path)
    path = tmp_path / "rollouts/attempt-1/groups.json"
    evidence = json.loads(path.read_text())
    group = evidence["groups"][0]["group"]
    if field == "retry_reasons":
        group[field] = {"budget": 1}
    else:
        group["slots"][0][field] = 999
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="(counts|retried)"):
        summarize_online(tmp_path, 1)


@pytest.mark.parametrize("corruption", ["missing", "partial", "extra"])
def test_group_evidence_must_match_frozen_round(tmp_path: Path, corruption: str) -> None:
    _run(tmp_path)
    path = tmp_path / "rollouts/attempt-1/groups.json"
    evidence = json.loads(path.read_text())
    evidence["groups"] = {"missing": [], "partial": [None], "extra": evidence["groups"] * 2}[corruption]
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="group"):
        summarize_online(tmp_path, 1)


@pytest.mark.parametrize("failure", ["commit", "checkpoint", "count", "opening", "version", "roots", "duration", "clock", "duplicate", "evaluation", "error", "budget"])
def test_inconsistent_or_incomplete_runs(tmp_path: Path, failure: str) -> None:
    events = _run(tmp_path)
    match failure:
        case "commit":
            events.pop(-2)
        case "checkpoint":
            events.pop()
        case "count":
            events[-2]["committed_policy_decisions"] = 27
        case "opening":
            path = tmp_path / "rollouts/attempt-1/groups.json"
            data = json.loads(path.read_text())
            data["groups"][0]["lanes"][1]["seed"] = "other"
            path.write_text(json.dumps(data))
        case "version":
            events[6]["behavior_policy_id"] = "policy:999"
        case "roots":
            path = tmp_path / "rollouts/attempt-2/metrics.json"
            data = json.loads(path.read_text())
            data["onlineRecipeBatching"]["requests"] += 1
            path.write_text(json.dumps(data))
        case "duration":
            events[3]["commit_interval_seconds"] = 0
        case "clock":
            events[6]["commit_interval_seconds"] = 2
            events[6]["committed_policy_decisions_per_second"] = 9
        case "duplicate":
            path = tmp_path / "rollouts/attempt-1/groups.json"
            path.write_text(path.read_text().replace("r1-1", "r1-0"))
        case "evaluation":
            events.append({"type": "rloo_evaluation_started", "round": 3})
        case "error":
            events.append({"type": "rloo_failed"})
        case "budget":
            path = tmp_path / "rollouts/attempt-1/groups.json"
            path.write_text(path.read_text().replace("terminal", "budget"))
    _write(tmp_path, events)
    with pytest.raises(ValueError):
        summarize_online(tmp_path, 1)


def test_timeline_run_cannot_be_resummarized_as_throughput(tmp_path: Path) -> None:
    _run(tmp_path)
    (tmp_path / "setup.json").write_text(json.dumps({"args": {"timeline": True}}))
    with pytest.raises(ValueError, match="timeline"):
        summarize_online(tmp_path, 1)


def test_concurrent_evaluation_panels_finish_out_of_order(tmp_path: Path) -> None:
    events = _run(tmp_path)
    for name in ("Silent", "Defect"):
        events.append(dict(type="rloo_evaluation_started", round=3, character=name))
    for name in ("Defect", "Silent"):
        events.append(dict(type="rloo_evaluation", round=3, character=name,
                           status="completed", attempts=1, verified_terminal_runs=1))
    _write(tmp_path, events)
    assert summarize_online(tmp_path, 1)["updates"] == 1
    events[-1]["character"] = "Defect"
    _write(tmp_path, events)
    with pytest.raises(ValueError, match="Unexpected evaluation"):
        summarize_online(tmp_path, 1)


def test_drain_excluded_but_still_validated(tmp_path: Path) -> None:
    events = _run(tmp_path)
    result = summarize_online(tmp_path, 1, 1)
    assert result["measured_rounds"] == 1 and len(result["rounds"]) == 3
    assert result["no_update_rounds"] == 0
    assert result["committed_policy_decisions"] == 18
    assert result["commit_interval_seconds"] == result["rounds"][1]["commit_interval_seconds"]
    assert result["actor"]["batch_widths"] == {"2": 10}
    for drain in (-1, 2):
        with pytest.raises(ValueError, match="drain"):
            summarize_online(tmp_path, 1, drain)
    events[-2]["committed_policy_decisions"] = 1
    _write(tmp_path, events)
    with pytest.raises(ValueError, match="Inconsistent committed"):
        summarize_online(tmp_path, 1, 1)


def test_ab_requires_same_measured_window_and_group_size(tmp_path: Path) -> None:
    _run(tmp_path)
    base = summarize_online(tmp_path, 1, 0)
    shifted = summarize_online(tmp_path, 0, 1)
    assert base["opening_sha256"] == shifted["opening_sha256"]
    assert base["measured_rounds"] == shifted["measured_rounds"] == 2
    assert base["committed_policy_decisions"] != shifted["committed_policy_decisions"]
    for candidate in (shifted, summarize_online(tmp_path, 1, 1), summarize_online(tmp_path, 0, 0)):
        with pytest.raises(ValueError, match="window"):
            format_ab_summary("base", base, "candidate", candidate)
    for field in ("group_size", "groups_per_round"):
        different_group = {**base, "configuration": {**base["configuration"], field: 4}}
        with pytest.raises(ValueError, match=field):
            format_ab_summary("base", base, "candidate", different_group)
    stale = {**base, "measured_rounds": 1}
    with pytest.raises(ValueError, match="window"):
        format_ab_summary("base", stale, "candidate", stale)
    with pytest.raises(ValueError, match="opening"):
        format_ab_summary("base", base, "candidate", {**base, "opening_sha256": "different"})
    with pytest.raises(ValueError, match="opening"):
        format_ab_summary("base", {**base, "opening_sha256": None}, "candidate", {**base, "opening_sha256": None})
    full_run = {"window": {"utilization.gpu": 95}}
    with pytest.raises(ValueError, match="GPU"):
        format_ab_summary("base", base, "candidate", base, full_run, full_run)


@pytest.mark.parametrize("flags", [[], ["--gpu-telemetry"]])
def test_environment_telemetry_uses_one_benchmark_window(tmp_path, monkeypatch, flags):
    from autospire import bench as benchmark
    from autospire import gpu_telemetry as bench_gpu
    from autospire.bench import gpu_diagnostics
    from autospire.training import online as training_online

    monkeypatch.setenv("AUTOSPIRE_GPU_TELEMETRY", "1")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    samples = {"fields": ["utilization.gpu"], "samples": [[1, 99], [3, 12], [5, 90]]}
    monitor = Mock(return_value=nullcontext(samples))
    monkeypatch.setattr(bench_gpu, "monitor_gpu", monitor)
    monkeypatch.setattr(gpu_diagnostics, "perf_counter", iter([0, 2, 2, 4, 4, 6]).__next__)
    configured = training_online.train_configured_online

    class TrainingStarted(Exception):
        pass

    # Enter the actual training contexts to detect a second monitor, then replace game execution.
    monkeypatch.setattr(training_online, "_round_json_writer", Mock(side_effect=TrainingStarted))

    async def train(model, config, root, *, emit, restored=None):
        with pytest.raises(TrainingStarted):
            await configured(model, config, root, emit=emit)
        for event in _run(root):
            emit(event)

    monkeypatch.setattr(training_online, "train_configured_online", train)
    root = tmp_path / "online"
    benchmark.main(["online", str(root), "--rounds", "3", "--warmup", "1", "--drain", "1", *flags])
    monitor.assert_called_once()
    gpu = json.loads((root / "gpu-summary.json").read_bytes())
    bench = json.loads((root / "benchmark.json").read_bytes())
    assert gpu["window"] == {"samples": 1, "utilization.gpu": 12}
    assert "gpu_util" in format_ab_summary("a", bench, "b", bench, gpu, gpu)


def test_bench_online_diagnostics_requires_gpu_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from autospire import bench as benchmark

    monkeypatch.delenv("AUTOSPIRE_GPU_TELEMETRY", raising=False)
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["online", str(tmp_path / "diag"), "--diagnostics"])
    assert exc.value.code == 2
    assert "--diagnostics requires --gpu-telemetry" in capsys.readouterr().err


def test_nonoverlapping_update_clock(tmp_path: Path) -> None:
    events = _run(tmp_path)
    _write(tmp_path, events)
    assert "critic_visible" not in summarize_online(tmp_path, 1)
    events[6]["round_wall_seconds"] = 2.9
    _write(tmp_path, events)
    with pytest.raises(ValueError, match="commit clock"):
        summarize_online(tmp_path, 1)


@pytest.mark.parametrize("custom_project", [False, True])
def test_autospire_bench_inherits_project_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_project: bool,
) -> None:
    from autospire import cli
    from autospire.config import ModelConfig, TrainingConfig, preset_paths, read_config
    from autospire.json_types import json_object

    project = Path(__file__).resolve().parents[2] / "configs/autospire.yaml"
    paths = preset_paths(project, model=None, training=None)
    model_fields = {**read_config(paths["model"]), "logitSoftcap": 10.0}
    fields = read_config(paths["training"])
    fields.update(rounds=50, trainingSeed=1234)
    configs = tmp_path / ("custom" if custom_project else "configs")
    configs.mkdir()
    (configs / "autospire.yaml").write_text("model: m.json\ntraining: t.json\n")
    (configs / "m.json").write_text(json.dumps(model_fields))
    (configs / "t.json").write_text(json.dumps(fields))
    monkeypatch.chdir(tmp_path)

    json_object(fields["evaluation"], "evaluation")["everyRounds"] = 51
    fields["criticWarmupRounds"] = 0
    fields["curriculum"] = None
    fields["restartFraction"] = 0.0
    preset = TrainingConfig.from_json(fields)
    preset.fields["trainingMemoryBudgetMiB"] = preset.training_memory_budget_mib

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit, restored=None) -> None:
        assert model == ModelConfig.from_json(model_fields)
        assert config == preset
        raise Configured

    monkeypatch.setattr(training_online, "train_configured_online", inspect)
    options = ["--config", str(configs / "autospire.yaml")] if custom_project else []
    with pytest.raises(Configured):
        cli.main(["bench", "online", str(tmp_path / "project-defaults"), *options])


def test_autospire_bench_summarize_ab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from autospire import bench as benchmark

    base_dir, cand_dir = tmp_path / "base", tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    base = {
        "opening_sha256": "abcdef0123456789",
        "configuration": {"group_size": 2, "groups_per_round": 1, "rounds": 10},
        "measured_rounds": 6, "warmup_rounds": 3, "drain_rounds": 1,
        "committed_policy_decisions_per_second": 1500.0,
        "update_decisions_per_second": 1600.0,
        "capture_decisions_per_second": 2100.0,
        "commit_interval_seconds": 15.0,
        "update_seconds": 14.0,
        "capture_seconds": 11.0,
        "verification": {"terminal_runs": 8, "budget_exhausted": 0},
        "memory": {"round_peak_active_bytes": 7 * 1024**3},
        "process_peak_rss_bytes": 3 * 1024**3,
    }
    cand = {**base, "committed_policy_decisions_per_second": 1650.0}
    (base_dir / "benchmark.json").write_text(json.dumps(base))
    (cand_dir / "benchmark.json").write_text(json.dumps(cand))
    benchmark.main(["summarize-ab", str(base_dir), str(cand_dir), "--base-label", "old", "--cand-label", "new"])
    out = capsys.readouterr().out
    assert "A/B Comparison (old -> new)" in out and "+10.0%" in out


@pytest.mark.parametrize(("epochs", "minibatches"), [(2, 1), (1, 2)])
def test_summarize_online_supports_async_pipeline_and_multiple_updates(
    tmp_path: Path, epochs: int, minibatches: int,
) -> None:
    events: list[dict[str, object]] = [{
        "type": "rloo_started", "completed_rounds": 0, "rounds": 3, "groups_per_round": 1, "group_size": 2,
        "training_seed": "10", "policy_id": "policy:0", "optimizer_updates": 0,
        "async_pipeline_lag": 1, "ppo_epochs": epochs, "update_minibatches": minibatches,
    }]
    elapsed = 0.0
    for n in (1, 2, 3):
        # Two updates per round with one round of lag.
        # Round 1 uses policy:0 (0), updates 0->2
        # Round 2 uses policy:0 (0), updates 2->4
        # Round 3 uses policy:2 (2), updates 4->6
        behavior_updates = 0 if n <= 2 else 2
        behavior = f"policy:{behavior_updates}"
        learner_before = 2 * (n - 1)
        after_updates = 2 * n
        summary = dict(planned_runs=2, valid_runs=2, terminal_runs=2, budget_exhausted=0,
                       capture_seconds=2.0, update_seconds=2.5, did_update=True,
                       policy_decision_count=10 * n, policy_objective_decision_count=9 * n,
                       device_batch_count=1, max_episode_batch_width=2, estimated_peak_active_bytes=100 * n,
                       critic_explained_variance=0.4, policy_loss=-0.1, critic_value_loss=1.0,
                       mean_return=0.2, actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
                       critic_gradient_norm=1.0, critic_gradient_clip_scale=1.0,
                       critic_trunk_grad_cos=0.1, critic_trunk_grad_ratio=0.2,
                       difference_loss=0.3, difference_grad_cos=-0.1, difference_grad_conflict_fraction=0.5,
                       difference_grad_raw_ratio=0.8, difference_grad_effective_ratio=0.2)
        actor = {
            "batch_triggers": {"native": 10}, "requests": 10 * n, "batches": 10,
            "batch_widths": {str(n): 10},
            "sample_service_ms": 1, "host_prepare_service_ms": 1,
            "native_take_ms": None, "native_wait_ms": None, "native_submit_ms": None,
            "graph_buckets": {}, "resident_eager_batches": 0,
        }
        directory = tmp_path / "rollouts" / f"attempt-{n}"
        directory.mkdir(parents=True)
        slot = {"stop": "terminal", "failure_code": None, "steps": 6 * n, "policy_decisions": 5 * n}
        (directory / "groups.json").write_text(json.dumps({"groups": [{
            "model": {"policy_id": behavior},
            "lanes": [dict(run_id=f"r{n}-{i}", seed=f"GRP-A-{n}-1", character="Ironclad", ascension=0,
                           stop="terminal", failure=None, counts={"trusted_successors": 6 * n, "substantive": 5 * n})
                      for i in range(2)],
            "group": {"slots": [dict(slot, group_slot=i, run_id=f"r{n}-{i}") for i in range(2)],
                      "retried_slots": 0, "failures": {}, "retry_reasons": {}},
        }]}))
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps({
            "round": n, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": behavior_updates,
            "learnerOptimizerUpdatesBefore": learner_before, "captureAndQualificationWallSeconds": 2.0,
            "updateWallSeconds": 2.5, "summary": summary,
            "onlineRecipeBatching": actor,
        }))
        # Overlapped async interval (3.0s) < round_wall_seconds (4.5s)
        interval = 4.5 if n == 1 else 3.0
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n},
            {"type": "rloo_update_started", "round": n},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary,
                "behavior_policy_id": behavior, "behavior_optimizer_updates": behavior_updates,
                "optimizer_updates": after_updates, "policy_id": f"policy:{after_updates}",
                "metrics": str(metrics), "committed_policy_decisions": 9 * n,
                "commit_interval_seconds": interval, "round_wall_seconds": 4.5,
                "elapsed_seconds": elapsed, "committed_policy_decisions_per_second": (9 * n) / interval,
                "checkpoint_wall_seconds": 0.0, "round_peak_device_active_bytes": 80 * n,
            },
        ])
    events.append({"type": "rloo_checkpoint_saved", "reason": "final", "round": 3, "policy_id": "policy:6"})
    _write(tmp_path, events)
    result = summarize_online(tmp_path, warmup=1, drain=1)
    assert result["measured_rounds"] == 1
    assert result["updates"] == 1
    assert result["committed_policy_decisions"] == 18
    assert result["commit_interval_seconds"] == 3.0


def test_ab_summary_validates_segment_rounds_after_checkpoint_resume(tmp_path: Path) -> None:
    def _build_resumed(root: Path, *, completed_rounds: int, segment_rounds: int) -> dict[str, Any]:
        target_rounds = completed_rounds + segment_rounds
        events: list[dict[str, Any]] = [{
            "type": "rloo_started",
            "completed_rounds": completed_rounds,
            "rounds": target_rounds,
            "optimizer_updates": completed_rounds,
            "groups_per_round": 1,
            "group_size": 2,
            "rollout_concurrency": 2,
            "policy_id": f"policy:{completed_rounds}",
            "training_seed": "10",
        }]
        elapsed = 0.0
        for step, rnd in enumerate(range(completed_rounds + 1, target_rounds + 1), start=1):
            behavior_updates = completed_rounds + max(0, step - 2)
            behavior = f"policy:{behavior_updates}"
            learner_before = completed_rounds + step - 1
            after_updates = completed_rounds + step
            summary = dict(
                planned_runs=2, valid_runs=2, terminal_runs=2, budget_exhausted=0,
                capture_seconds=2.0, update_seconds=1.0, did_update=True,
                policy_decision_count=10 * step, policy_objective_decision_count=9 * step,
                device_batch_count=1, max_episode_batch_width=2, estimated_peak_active_bytes=100 * step,
                critic_explained_variance=0.2, policy_loss=-0.1, critic_value_loss=1.0,
                mean_return=0.1, actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
                critic_gradient_norm=1.0, critic_gradient_clip_scale=1.0,
                difference_loss=0.2, difference_grad_cos=0.0, difference_grad_conflict_fraction=0.5,
                difference_grad_raw_ratio=0.8, difference_grad_effective_ratio=0.2,
            )
            actor = {
                "batch_triggers": {"native": 10}, "requests": 10 * step, "batches": 10,
                "batch_widths": {str(step): 10},
                "sample_service_ms": 1, "host_prepare_service_ms": 1,
                "native_take_ms": None, "native_wait_ms": None, "native_submit_ms": None,
                "graph_buckets": {}, "resident_eager_batches": 0,
            }
            directory = root / "rollouts" / f"attempt-{rnd}"
            directory.mkdir(parents=True)
            slot = {"stop": "terminal", "failure_code": None, "steps": 6 * step, "policy_decisions": 5 * step}
            (directory / "groups.json").write_text(json.dumps({"groups": [{
                "model": {"policy_id": behavior},
                "lanes": [dict(
                    run_id=f"r{rnd}-{i}", seed=f"GRP-A-{rnd}-1", character="Ironclad", ascension=0,
                    stop="terminal", failure=None, counts={"trusted_successors": 6 * step, "substantive": 5 * step},
                ) for i in range(2)],
                "group": {
                    "slots": [dict(slot, group_slot=i, run_id=f"r{rnd}-{i}") for i in range(2)],
                    "retried_slots": 0, "failures": {}, "retry_reasons": {},
                },
            }]}))
            metrics = directory / "metrics.json"
            metrics.write_text(json.dumps({
                "round": rnd, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": behavior_updates,
                "learnerOptimizerUpdatesBefore": learner_before, "captureAndQualificationWallSeconds": 2.0,
                "updateWallSeconds": 1.0, "summary": summary, "onlineRecipeBatching": actor,
            }))
            interval = 3.0
            elapsed += interval
            events.extend([
                {"type": "rloo_round_started", "round": rnd},
                {"type": "rloo_update_started", "round": rnd},
                {
                    "type": "rloo_round_committed", "round": rnd, "summary": summary,
                    "behavior_policy_id": behavior, "behavior_optimizer_updates": behavior_updates,
                    "optimizer_updates": after_updates, "policy_id": f"policy:{after_updates}",
                    "metrics": str(metrics), "committed_policy_decisions": 9 * step,
                    "commit_interval_seconds": interval, "round_wall_seconds": 3.0,
                    "elapsed_seconds": elapsed, "committed_policy_decisions_per_second": (9 * step) / interval,
                    "checkpoint_wall_seconds": 0.1, "round_peak_device_active_bytes": 80 * step,
                },
            ])
        events.append({
            "type": "rloo_checkpoint_saved", "reason": "final",
            "round": target_rounds, "policy_id": f"policy:{target_rounds}",
        })
        _write(root, events)
        return summarize_online(root, warmup=1, drain=1)

    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    bench = _build_resumed(resumed_dir, completed_rounds=100, segment_rounds=4)
    assert bench["configuration"]["completed_rounds"] == 100
    assert bench["configuration"]["rounds"] == 104
    assert (bench["warmup_rounds"], bench["measured_rounds"], bench["drain_rounds"]) == (1, 2, 1)

    report = format_ab_summary("base", bench, "cand", bench)
    assert "A/B Comparison (base -> cand)" in report

    # Still rejects mismatched segment rounds, start rounds, window splits, group sizes, and openings.
    with pytest.raises(ValueError, match="configured rounds"):
        format_ab_summary("base", {**bench, "measured_rounds": 1}, "cand", {**bench, "measured_rounds": 1})
    diff_start = {**bench, "configuration": {**bench["configuration"], "completed_rounds": 50, "rounds": 54}}
    with pytest.raises(ValueError, match="start round"):
        format_ab_summary("base", bench, "cand", diff_start)
    with pytest.raises(ValueError, match="window"):
        format_ab_summary("base", bench, "cand", summarize_online(resumed_dir, warmup=2, drain=0))
    with pytest.raises(ValueError, match="group_size"):
        format_ab_summary("base", bench, "cand", {**bench, "configuration": {**bench["configuration"], "group_size": 4}})
    with pytest.raises(ValueError, match="opening"):
        format_ab_summary("base", bench, "cand", {**bench, "opening_sha256": "other"})


def test_summarize_online_supports_sync_lag_zero(tmp_path: Path) -> None:
    events: list[dict[str, object]] = [{
        "type": "rloo_started", "completed_rounds": 0, "rounds": 3, "groups_per_round": 1, "group_size": 2,
        "training_seed": "10", "policy_id": "policy:0", "optimizer_updates": 0,
        "async_pipeline_lag": 0, "ppo_epochs": 1, "update_minibatches": 2,
    }]
    elapsed = 0.0
    for n in (1, 2, 3):
        behavior_updates = 2 * (n - 1)
        behavior = f"policy:{behavior_updates}"
        after_updates = 2 * n
        summary = dict(
            planned_runs=2, valid_runs=2, terminal_runs=2, budget_exhausted=0,
            capture_seconds=2.0, update_seconds=1.5, did_update=True,
            policy_decision_count=10 * n, policy_objective_decision_count=9 * n,
            device_batch_count=1, max_episode_batch_width=2, estimated_peak_active_bytes=100 * n,
            critic_explained_variance=0.4, policy_loss=-0.1, critic_value_loss=1.0,
            mean_return=0.2, actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
            critic_gradient_norm=1.0, critic_gradient_clip_scale=1.0,
        )
        actor = {
            "batch_triggers": {"native": 10}, "requests": 10 * n, "batches": 10,
            "batch_widths": {str(n): 10},
            "sample_service_ms": 1, "host_prepare_service_ms": 1,
            "native_take_ms": None, "native_wait_ms": None, "native_submit_ms": None,
            "graph_buckets": {}, "resident_eager_batches": 0,
        }
        directory = tmp_path / "rollouts" / f"attempt-{n}"
        directory.mkdir(parents=True)
        slot = {"stop": "terminal", "failure_code": None, "steps": 6 * n, "policy_decisions": 5 * n}
        (directory / "groups.json").write_text(json.dumps({"groups": [{
            "model": {"policy_id": behavior},
            "lanes": [dict(run_id=f"r{n}-{i}", seed=f"GRP-A-{n}-1", character="Ironclad", ascension=0,
                           stop="terminal", failure=None, counts={"trusted_successors": 6 * n, "substantive": 5 * n})
                      for i in range(2)],
            "group": {"slots": [dict(slot, group_slot=i, run_id=f"r{n}-{i}") for i in range(2)],
                      "retried_slots": 0, "failures": {}, "retry_reasons": {}},
        }]}))
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps({
            "round": n, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": behavior_updates,
            "learnerOptimizerUpdatesBefore": behavior_updates, "captureAndQualificationWallSeconds": 2.0,
            "updateWallSeconds": 1.5, "summary": summary, "onlineRecipeBatching": actor,
        }))
        interval = 3.5
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n},
            {"type": "rloo_update_started", "round": n},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary,
                "behavior_policy_id": behavior, "behavior_optimizer_updates": behavior_updates,
                "optimizer_updates": after_updates, "policy_id": f"policy:{after_updates}",
                "metrics": str(metrics), "committed_policy_decisions": 9 * n,
                "commit_interval_seconds": interval, "round_wall_seconds": 3.5,
                "elapsed_seconds": elapsed, "committed_policy_decisions_per_second": (9 * n) / interval,
                "checkpoint_wall_seconds": 0.0, "round_peak_device_active_bytes": 80 * n,
            },
        ])
    events.append({"type": "rloo_checkpoint_saved", "reason": "final", "round": 3, "policy_id": "policy:6"})
    _write(tmp_path, events)
    result = summarize_online(tmp_path, warmup=1, drain=1)
    assert result["measured_rounds"] == 1
    assert result["committed_policy_decisions"] == 18
    assert result["commit_interval_seconds"] == 3.5


def test_summarize_online_and_ab_support_group_size_one(tmp_path: Path) -> None:
    events: list[dict[str, object]] = [{
        "type": "rloo_started", "completed_rounds": 0, "rounds": 2, "groups_per_round": 2, "group_size": 1,
        "training_seed": "10", "policy_id": "policy:0", "optimizer_updates": 0,
        "async_pipeline_lag": 1, "ppo_epochs": 1, "update_minibatches": 1,
    }]
    elapsed = 0.0
    for n in (1, 2):
        behavior = "policy:0"
        summary = dict(
            planned_runs=2, valid_runs=2, terminal_runs=2, budget_exhausted=0,
            capture_seconds=2.0, update_seconds=1.5, did_update=True,
            policy_decision_count=10, policy_objective_decision_count=10,
            device_batch_count=1, max_episode_batch_width=2, estimated_peak_active_bytes=100,
            critic_explained_variance=0.2, policy_loss=-0.1, critic_value_loss=1.0,
            mean_return=0.1, actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
            critic_gradient_norm=1.0, critic_gradient_clip_scale=1.0,
        )
        actor = {
            "batch_triggers": {"native": 5}, "requests": 10, "batches": 5,
            "batch_widths": {"2": 5},
            "sample_service_ms": 1, "host_prepare_service_ms": 1,
            "native_take_ms": None, "native_wait_ms": None, "native_submit_ms": None,
            "graph_buckets": {}, "resident_eager_batches": 0,
        }
        directory = tmp_path / "rollouts" / f"attempt-{n}"
        directory.mkdir(parents=True)
        groups = []
        for g in (1, 2):
            run_id = f"r{n}-g{g}-0"
            groups.append({
                "model": {"policy_id": behavior},
                "lanes": [{
                    "run_id": run_id, "seed": f"GRP-A-{n}-{g}", "character": "Ironclad", "ascension": 0,
                    "stop": "terminal", "failure": None, "counts": {"trusted_successors": 6, "substantive": 5},
                }],
                "group": {
                    "slots": [{"stop": "terminal", "failure_code": None, "steps": 6, "policy_decisions": 5, "group_slot": 0, "run_id": run_id}],
                    "retried_slots": 0, "failures": {}, "retry_reasons": {},
                },
            })
        (directory / "groups.json").write_text(json.dumps({"groups": groups}))
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps({
            "round": n, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": 0,
            "learnerOptimizerUpdatesBefore": n - 1, "captureAndQualificationWallSeconds": 2.0,
            "updateWallSeconds": 1.5, "summary": summary, "onlineRecipeBatching": actor,
        }))
        interval = 3.5
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n},
            {"type": "rloo_update_started", "round": n},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary,
                "behavior_policy_id": behavior, "behavior_optimizer_updates": 0,
                "optimizer_updates": n, "policy_id": f"policy:{n}",
                "metrics": str(metrics), "committed_policy_decisions": 10,
                "commit_interval_seconds": interval, "round_wall_seconds": 3.5,
                "elapsed_seconds": elapsed, "committed_policy_decisions_per_second": 10 / interval,
                "checkpoint_wall_seconds": 0.0, "round_peak_device_active_bytes": 80,
            },
        ])
    events.append({"type": "rloo_checkpoint_saved", "reason": "final", "round": 2, "policy_id": "policy:2"})
    _write(tmp_path, events)
    bench = summarize_online(tmp_path, warmup=1, drain=0)
    assert bench["configuration"]["group_size"] == 1
    assert bench["measured_rounds"] == 1
    report = format_ab_summary("base", bench, "cand", bench)
    assert "A/B Comparison (base -> cand)" in report
