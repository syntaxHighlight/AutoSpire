
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from autospire.bench_online import format_run_summary, summarize_online

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(("args", "groups"), [([], 16), (["--groups", "24"], 24)])
def test_streaming_benchmark_options_reach_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], groups: int,
) -> None:
    from autospire import benchmark
    from autospire.config import TrainingConfig

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit) -> None:
        assert config.rollout_schedule == "streaming" and config.max_policy_lag == 2
        assert config.fields["rolloutConcurrency"] == config.fields["onlineMaximumInFlight"] == groups * 4
        assert config.fields["groupsPerRound"] == groups and config.fields["rolloutBatchSize"] == 32
        assert config.curriculum is not None and config.curriculum.role_sampling is None
        assert len(config.rollout_characters) == 5
        assert config.evaluation is not None and config.evaluation["everyRounds"] == 51
        raise Configured

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setattr(sys, "argv", [
        "bench_gpu.py", "online", str(tmp_path / "run"), "--seed", "7", "--schedule", "streaming", "--lag", "2",
        "--rounds", "50", *args, "--concurrency", str(groups * 4), "--batch", "32", "--fixed-openings",
    ])
    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    with pytest.raises(Configured):
        benchmark.main()


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def _run(path: Path, lag: int) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [{
        "type": "rloo_started", "completed_rounds": 0, "rounds": 3, "optimizer_updates": 0,
        "max_policy_lag": lag, "groups_per_round": 1, "group_size": 2,
        "policy_id": "policy:0", "training_seed": "10", "rollout_schedule": "streaming" if lag else "round",
    }]
    elapsed = 1.0
    for n in (1, 2, 3):
        stale = lag if n > 1 else 0
        updates = n - 1 - stale
        behavior = f"policy:{updates}"
        overlap = stale * 0.5
        updated = n != 3
        summary = {"planned_runs": 2, "valid_runs": 2, "capture_seconds": 2, "update_seconds": 1, "did_update": updated}
        summary.update(critic_explained_variance=-0.1, policy_loss=0.3, critic_value_loss=1.0,
                       mean_progress=0.02, ppo_clip_fraction=0.01, approx_kl=0.005)
        actor = {
            "batch_triggers": {"full_width": n, "wait_timeout": 10 - n},
            "prefix_requests": 1, "forced_prefixes": 1, "requests": 10 * n, "batches": 10, "batch_widths": {str(n): 10}, "mean_queue_wait_ms": n,
            "root_prepare_service_ms": 2, "settled_prepare_service_ms": 1, "settled_prepare_await_ms": 3, "settled_prepare_overlap_ms": 1,
            "sample_service_ms": 5, "host_prepare_service_ms": 5, "device_service_ms": 6,
        }
        directory = path / "rollouts" / f"attempt-{n}"
        group = directory / "group-1"
        group.mkdir(parents=True)
        slot = {"stop": "terminal", "failure_code": None, "steps": 6 * n, "policy_decisions": 5 * n}
        (group / "summary.json").write_text(json.dumps({
            "model": {"policy_id": behavior},
            "lanes": [dict(run_id=f"r{n}-{i}", seed=f"GRP-A-{n}-1", character="Ironclad", ascension=0,
                           stop="terminal", failure=None) for i in range(2)],
            "grpo": {"slots": [dict(slot, group_slot=i, run_id=f"r{n}-{i}") for i in range(2)],
                     "retried_slots": 0, "failures": {}, "retry_reasons": {}},
        }))
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps({
            "round": n, "behaviorPolicyID": behavior, "behaviorOptimizerUpdates": updates,
            "groupBehaviorOptimizerUpdates": [updates],
            "learnerOptimizerUpdatesBefore": n - 1, "policyLag": stale, "captureAndQualificationWallSeconds": 2,
            "updateWallSeconds": 1, "captureUpdateOverlapSeconds": overlap, "summary": summary,
            "onlineRecipeBatching": actor, "metrics": [{
                "didUpdate": updated, "policyDecisionCount": 10 * n, "policyObjectiveDecisionCount": 9 * n,
                "deviceBatchCount": 1, "maxEpisodeBatchWidth": 2, "estimatedPeakActiveBytes": 100 * n,
            }],
        }))
        interval = 2 * n + 1 - overlap
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n}, {"type": "rloo_update_started", "round": n},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary, "policy_lag": stale,
                "behavior_policy_id": behavior, "behavior_optimizer_updates": updates, "optimizer_updates": min(n, 2),
                "policy_id": f"policy:{min(n, 2)}", "metrics": str(metrics), "committed_policy_decisions": 9 * n if updated else 0,
                "capture_update_overlap_seconds": overlap, "commit_interval_seconds": interval,
                "round_wall_seconds": 3, "elapsed_seconds": elapsed,
                "committed_policy_decisions_per_second": (9 * n if updated else 0) / interval,
                "checkpoint_wall_seconds": 0.2, "round_peak_device_active_bytes": 80 * n,
            },
        ])
    events.append({"type": "rloo_checkpoint_saved", "reason": "final", "round": 3, "policy_id": "policy:2"})
    _write(path, events)
    return events


@pytest.mark.parametrize("lag", [0, 1])
def test_commit_intervals_include_skips_and_exclude_warmup(tmp_path: Path, lag: int) -> None:
    _run(tmp_path, lag)
    result = summarize_online(tmp_path, 1)
    assert result["committed_policy_decisions"] == 18
    assert result["eligible_policy_decisions"] == result["substantive_decisions"] == 50
    assert result["trusted_successors"] == 60
    assert result["updates"] == result["no_update_rounds"] == 1
    assert result["commit_interval_seconds"] == 12 - lag
    assert result["committed_policy_decisions_per_second"] == 18 / (12 - lag)
    assert result["update_decisions_per_second"] == 9
    assert result["capture_update_overlap_seconds"] == lag
    assert result["memory"] == {"round_peak_active_bytes": 240, "estimated_peak_active_bytes": 300}
    assert result["actor"]["mean_queue_wait_ms"] == 2.6
    assert result["actor"]["batch_widths"] == {"2": 10, "3": 10}
    assert result["actor"]["batch_triggers"] == {"full_width": 5, "wait_timeout": 15}
    assert result["actor"]["device_service_ms"] == 12
    assert result["actor"]["settled_prepare_overlap_ms"] == 2
    assert summarize_online(tmp_path, 2)["committed_policy_decisions_per_second"] == 0


def test_summary_reports_device_and_only_shows_vram_for_cuda(tmp_path: Path) -> None:
    _run(tmp_path, 0)
    result = summarize_online(tmp_path, 1)
    cpu = format_run_summary("run", result, setup={"environment": {"device": "cpu", "accelerator": "arm"}})
    assert "cpu" in cpu and "peak_rss" in cpu and "vram" not in cpu
    gpu = format_run_summary("run", result, setup={"environment": {"device": "cuda:1", "accelerator": "L4"}})
    assert "cuda:1" in gpu and "L4" in gpu and "peak_vram_alloc" in gpu


def test_streaming_validates_published_versions_and_roots_across_windows(tmp_path: Path) -> None:
    events = _run(tmp_path, 1)
    baseline = summarize_online(tmp_path, 1)
    events[0].update(rollout_schedule="streaming", max_policy_lag=2)
    _write(tmp_path, events)
    for n, delta in enumerate((5, -5, 0), 1):
        path = tmp_path / f"rollouts/attempt-{n}/metrics.json"
        data = json.loads(path.read_text())
        data["groupBehaviorOptimizerUpdates"] = [data["behaviorOptimizerUpdates"]]
        actor = data["onlineRecipeBatching"]
        actor["requests"] += delta
        actor["batch_widths"] = {"1": 5, "2": 5} if delta else {"1": 5, "5": 5}
        path.write_text(json.dumps(data))
    result = summarize_online(tmp_path, 1)
    assert result["verification"] == {"terminal_runs": 6, "failures": 0, "retries": 0, "truncated": 0, "dropped": 0}
    assert result["opening_sha256"] == baseline["opening_sha256"]
    assert result["actor"]["width_le_4_fraction"] == 0.75
    assert result["rounds"][1]["critic_explained_variance"] == -0.1
    assert result["rounds"][1]["approx_kl"] == 0.005
    assert result["rounds"][1]["group_lags"] == [1]
    data["onlineRecipeBatching"]["requests"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unaccounted"):
        summarize_online(tmp_path, 1)
    data["groupBehaviorOptimizerUpdates"] = [3]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="group policy"):
        summarize_online(tmp_path, 1)


def test_streaming_reconciles_mixed_group_lag_against_each_manifest(tmp_path: Path) -> None:
    events = _run(tmp_path, 1)
    events[0].update(rollout_schedule="streaming", max_policy_lag=2, groups_per_round=2)
    for event in (e for e in events if e["type"] == "rloo_round_committed"):
        n = event["round"]
        event["summary"].update(planned_runs=4, valid_runs=4)
        event.update(behavior_policy_id="policy:0", behavior_optimizer_updates=0, policy_lag=n - 1)
        path = Path(event["metrics"])
        data = json.loads(path.read_text())
        data.update(summary=event["summary"], behaviorPolicyID="policy:0", behaviorOptimizerUpdates=0,
                    groupBehaviorOptimizerUpdates=[0, n - 1], policyLag=n - 1)
        path.write_text(json.dumps(data))
        template = json.loads((path.parent / "group-1/summary.json").read_text())
        for g, version in enumerate(data["groupBehaviorOptimizerUpdates"], 1):
            template["model"]["policy_id"] = f"policy:{version}"
            for i, slot in enumerate(template["grpo"]["slots"]):
                run = f"r{n}-{g}-{i}"
                slot.update(run_id=run, policy_decisions=(g + 1) * n)
                template["lanes"][i].update(run_id=run, seed=f"GRP-A-{n}-{g}")
            manifest = path.parent / f"group-{g}/summary.json"
            manifest.parent.mkdir(exist_ok=True)
            manifest.write_text(json.dumps(template))
    _write(tmp_path, events)
    result = summarize_online(tmp_path, 1)
    assert [row["group_lags"] for row in result["rounds"]] == [[0, 0], [1, 0], [2, 0]]
    manifest.write_text(manifest.read_text().replace("policy:2", "policy:0"))
    with pytest.raises(ValueError, match="group evidence"):
        summarize_online(tmp_path, 1)


@pytest.mark.parametrize("warmup", [-1, 3])
def test_empty_window(tmp_path: Path, warmup: int) -> None:
    _run(tmp_path, 0)
    with pytest.raises(ValueError, match="warmup"):
        summarize_online(tmp_path, warmup)


@pytest.mark.parametrize("failure", ["commit", "checkpoint", "count", "lag", "duration", "clock", "duplicate", "evaluation", "error", "budget"])
def test_inconsistent_or_incomplete_runs(tmp_path: Path, failure: str) -> None:
    events = _run(tmp_path, 1)
    match failure:
        case "commit":
            events.pop(-2)
        case "checkpoint":
            events.pop()
        case "count":
            events[-2]["committed_policy_decisions"] = 27
        case "lag":
            events[0]["max_policy_lag"] = 0
        case "duration":
            events[3]["commit_interval_seconds"] = 0
        case "clock":
            events[6]["commit_interval_seconds"] = 2
            events[6]["committed_policy_decisions_per_second"] = 9
        case "duplicate":
            path = tmp_path / "rollouts/attempt-1/group-1/summary.json"
            path.write_text(path.read_text().replace("r1-1", "r1-0"))
        case "evaluation":
            events.append({"type": "rloo_evaluation_started", "round": 3})
        case "error":
            events.append({"type": "rloo_failed"})
        case "budget":
            path = tmp_path / "rollouts/attempt-1/group-1/summary.json"
            path.write_text(path.read_text().replace("terminal", "budget"))
    _write(tmp_path, events)
    with pytest.raises(ValueError):
        summarize_online(tmp_path, 1)


def test_timeline_run_cannot_be_resummarized_as_throughput(tmp_path: Path) -> None:
    _run(tmp_path, 1)
    (tmp_path / "setup.json").write_text(json.dumps({"args": {"timeline": True}}))
    with pytest.raises(ValueError, match="timeline"):
        summarize_online(tmp_path, 1)


def test_concurrent_evaluation_panels_finish_out_of_order(tmp_path: Path) -> None:
    events = _run(tmp_path, 1)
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
    events = _run(tmp_path, 1)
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


def test_l4_preset_matches_measured_streaming_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire import benchmark
    from autospire.config import TrainingConfig, read_config

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    preset = TrainingConfig.from_json(read_config(Path("configs/training/rloo-l4-50.yaml")))
    # The benchmark records the resolved device budget in its training fields.
    preset.fields["trainingMemoryBudgetMiB"] = preset.training_memory_budget_mib

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit) -> None:
        assert config == preset
        raise Configured

    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    monkeypatch.setattr(sys, "argv", [
        "bench_gpu.py", "online", str(tmp_path / "l4"), "--training", "configs/training/rloo-l4-50.yaml",
        "--seed", "76314850", "--schedule", "streaming", "--lag", "4", "--groups", "16",
        "--concurrency", "96", "--batch", "32", "--rounds", "50", "--microbatch", "4", "--objective", "cispo",
        "--fixed-openings",
    ])
    with pytest.raises(Configured):
        benchmark.main()


def test_streaming_microbatch_within_round_overlap_and_visible_summary(tmp_path: Path) -> None:
    events = _run(tmp_path, 1)
    events[0].update(rollout_schedule="streaming", max_policy_lag=4, stream_microbatch_groups=1)
    elapsed = 1.0
    for event in (e for e in events if e["type"] == "rloo_round_committed"):
        n = event["round"]
        path = Path(event["metrics"])
        data = json.loads(path.read_text())
        if n == 1:
            capture, update, overlap, wall, mb = 2.0, 1.0, 0.0, 3.0, 1
        else:
            # Within-round overlap (1.8s) exceeds round 1's update (1.0s), and wall < capture + update.
            capture, update, overlap, wall, mb = 3.0, 2.5, 1.8, 3.7, 4
        interval = wall + 0.1
        elapsed += interval
        vis = {"stored_rows": 40 * n, "capacity": 100, "reused_rows": 30 * n, "compared_rows": 0}
        event["summary"].update(
            capture_seconds=capture, update_seconds=update, microbatch_count=mb,
            vtrace_episodes=2 if n > 1 else 0, mean_group_lag=float(n - 1), max_group_lag=n - 1,
            critic_visible=vis,
        )
        event.update(
            capture_update_overlap_seconds=overlap, round_wall_seconds=wall,
            commit_interval_seconds=interval, elapsed_seconds=elapsed,
            committed_policy_decisions_per_second=event["committed_policy_decisions"] / interval,
        )
        data.update(
            captureAndQualificationWallSeconds=capture, updateWallSeconds=update,
            captureUpdateOverlapSeconds=overlap, summary=event["summary"],
        )
        if mb > 1:
            data["metrics"][0]["microbatchCount"] = mb
        path.write_text(json.dumps(data))
    _write(tmp_path, events)

    result = summarize_online(tmp_path, 1)
    assert result["vtrace_episodes"] == 4
    assert result["capture_update_overlap_seconds"] == pytest.approx(3.6)
    assert result["critic_visible"] == {
        "reused_rows": 150, "compared_rows": 0, "max_stored_rows": 120, "max_capacity": 100, "rounds_with_reuse": 2,
    }
    assert result["rounds"][1]["microbatch_count"] == 4

    # Wall smaller than capture + update - overlap must still fail.
    bad_events = json.loads(json.dumps(events))
    for event in bad_events:
        if event.get("type") == "rloo_round_committed" and event["round"] == 2:
            event["round_wall_seconds"] = 3.5
    _write(tmp_path, bad_events)
    with pytest.raises(ValueError, match="commit clock"):
        summarize_online(tmp_path, 1)

    # Overlap exceeding current update in microbatch mode must fail.
    bad_overlap = json.loads(json.dumps(events))
    for event in bad_overlap:
        if event.get("type") == "rloo_round_committed" and event["round"] == 2:
            event["capture_update_overlap_seconds"] = 2.6
            path = Path(event["metrics"])
            data = json.loads(path.read_text())
            data["captureUpdateOverlapSeconds"] = 2.6
            path.write_text(json.dumps(data))
    _write(tmp_path, bad_overlap)
    with pytest.raises(ValueError, match="timing"):
        summarize_online(tmp_path, 1)


def test_actor_summary_handles_zero_batches_in_measured_window(tmp_path: Path) -> None:
    events = _run(tmp_path, 1)
    # Round 1 absorbs all actor dispatches; measured rounds 2..3 have zero new actor batches.
    total_roots = 0
    for event in (e for e in events if e["type"] == "rloo_round_committed"):
        path = Path(event["metrics"])
        data = json.loads(path.read_text())
        if event["round"] == 1:
            total_roots = sum(10 * n for n in (1, 2, 3))
            data["onlineRecipeBatching"].update(
                requests=total_roots, batches=10, batch_widths={str(total_roots // 10): 10},
                batch_triggers={"full_width": 10, "wait_timeout": 0},
            )
        else:
            data["onlineRecipeBatching"].update(
                requests=0, batches=0, batch_widths={}, batch_triggers={},
                prefix_requests=0, forced_prefixes=0, mean_queue_wait_ms=0.0,
            )
        path.write_text(json.dumps(data))
    _write(tmp_path, events)
    result = summarize_online(tmp_path, 1)
    assert result["actor"]["batches"] == 0
    assert result["actor"]["mean_batch_width"] == 0.0
    assert result["actor"]["mean_queue_wait_ms"] == 0.0
    assert result["actor"]["width_le_4_fraction"] == 0.0


def test_autospire_bench_inherits_training_yaml_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire import benchmark
    from autospire.config import TrainingConfig, read_config

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    preset = TrainingConfig.from_json(read_config(Path("configs/training/rloo-l4-50.yaml")))
    preset.fields["trainingMemoryBudgetMiB"] = preset.training_memory_budget_mib

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit) -> None:
        assert config == preset
        raise Configured

    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    # No repeated seed/schedule/lag/groups/concurrency/batch/rounds/microbatch/objective flags needed.
    with pytest.raises(Configured):
        benchmark.main([
            "online", str(tmp_path / "l4-defaults"),
            "--training", "configs/training/rloo-l4-50.yaml", "--fixed-openings",
        ])


def test_autospire_bench_summarize_ab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from autospire import benchmark

    base_dir, cand_dir = tmp_path / "base", tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    base = {
        "opening_sha256": "abcdef0123456789",
        "measured_rounds": 6, "warmup_rounds": 3, "drain_rounds": 1,
        "committed_policy_decisions_per_second": 1500.0,
        "update_decisions_per_second": 1600.0,
        "capture_decisions_per_second": 2100.0,
        "commit_interval_seconds": 15.0,
        "update_seconds": 14.0,
        "capture_seconds": 11.0,
        "capture_update_overlap_seconds": 10.0,
        "mean_group_lag": 1.5, "max_group_lag": 2, "vtrace_episodes": 180,
        "memory": {"round_peak_active_bytes": 7 * 1024**3},
        "process_peak_rss_bytes": 3 * 1024**3,
    }
    cand = {**base, "committed_policy_decisions_per_second": 1650.0}
    (base_dir / "benchmark.json").write_text(json.dumps(base))
    (cand_dir / "benchmark.json").write_text(json.dumps(cand))
    benchmark.main(["summarize-ab", str(base_dir), str(cand_dir), "--base-label", "old", "--cand-label", "new"])
    out = capsys.readouterr().out
    assert "A/B Comparison (old -> new)" in out and "+10.0%" in out
