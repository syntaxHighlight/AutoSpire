import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from autospire.bench_online import format_run_summary, summarize_online

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(("args", "groups"), [([], 16), (["--groups", "24"], 24)])
def test_hybrid_benchmark_options_reach_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], groups: int,
) -> None:
    from autospire import benchmark
    from autospire.config import TrainingConfig

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit) -> None:
        assert [config.credit_mode(i) for i in range(1, 5)] == ["rloo", "rloo", "gae", "rloo"]
        assert config.gae_horizon == 96
        assert config.fields["rolloutConcurrency"] == config.fields["onlineMaximumInFlight"] == groups * 4
        assert config.fields["groupsPerRound"] == groups and config.fields["rolloutBatchSize"] == 32
        assert config.curriculum is not None and config.curriculum.role_sampling is None
        assert len(config.rollout_characters) == 6 and "Fool" in config.rollout_characters
        assert model.character_experts is not None and model.character_experts.characters == config.rollout_characters
        assert config.evaluation is not None and config.evaluation["everyRounds"] == 51
        raise Configured

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setattr(sys, "argv", [
        "bench_gpu.py", "online", str(tmp_path / "run"), "--seed", "7", "--bootstrap-rounds", "2", "--rloo-every-rounds", "2", "--gae-horizon", "96",
        "--rounds", "50", *args, "--concurrency", str(groups * 4), "--batch", "32", "--fixed-openings",
    ])
    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    with pytest.raises(Configured):
        benchmark.main()


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


@pytest.mark.parametrize("mode", ["online", "frozen", "timeline"])
def test_benchmark_storage_keeps_results_across_fresh_workspaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from autospire import bench_frozen, bench_timeline, benchmark
    from autospire.cli import main

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    root, drive = tmp_path / "trial", tmp_path / "drive"

    async def collect(*args, **kwargs):
        _run(root)
        (root / "self_cpu_time_total.txt").write_text("profile")

    run = AsyncMock(side_effect=collect) if mode != "frozen" else AsyncMock(return_value={"games": 1})
    monkeypatch.setattr(benchmark.online, "train_configured_online", run)
    monkeypatch.setattr(bench_frozen, "measure_frozen", run)
    monkeypatch.setattr(bench_timeline, "timeline", lambda: nullcontext([{"name": "span"}]))
    args = ["--storage", str(drive), "bench", "frozen" if mode == "frozen" else "online"]
    options = ["--timeline"] if mode == "timeline" else []
    assert main([*args, str(root), "--rounds", "3", "--warmup", "1", *options]) == 0
    archived = drive / "bench/trial"
    result = "timeline.json" if mode == "timeline" else "benchmark.json"
    expected = {result, "setup.json"}
    if mode != "frozen":
        expected.update({"events.jsonl", "self_cpu_time_total.txt"})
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
        "bootstrap_rounds": 0, "rloo_every_rounds": 1, "gae_horizon": 15,
        "groups_per_round": 1, "group_size": 2, "rollout_concurrency": 2,
        "policy_id": "policy:0", "training_seed": "10",
    }]
    elapsed = 1.0
    for n in (1, 2, 3):
        updates = n - 1
        behavior = f"policy:{updates}"
        updated = n != 3
        summary = {"planned_runs": 2, "valid_runs": 2, "capture_seconds": 2, "update_seconds": 1, "did_update": updated}
        summary.update(critic_explained_variance=-0.1, policy_loss=0.3, critic_value_loss=1.0,
                       mean_progress=0.02, credit_mode="rloo", terminal_runs=2, truncated_segments=0, budget_exhausted=0)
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
            "credit_mode": "rloo", "segments": [],
            "learnerOptimizerUpdatesBefore": n - 1, "captureAndQualificationWallSeconds": 2,
            "updateWallSeconds": 1, "summary": summary,
            "onlineRecipeBatching": actor, "metrics": [{
                "mode": "rloo", "didUpdate": updated, "policyDecisionCount": 10 * n, "policyObjectiveDecisionCount": 9 * n,
                "deviceBatchCount": 1, "maxEpisodeBatchWidth": 2, "estimatedPeakActiveBytes": 100 * n,
            }],
        }))
        interval = 2 * n + 1
        elapsed += interval
        events.extend([
            {"type": "rloo_round_started", "round": n, "credit_mode": "rloo"},
            {"type": "rloo_update_started", "round": n, "credit_mode": "rloo"},
            {
                "type": "rloo_round_committed", "round": n, "summary": summary, "credit_mode": "rloo",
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
    assert result["actor"]["mean_queue_wait_ms"] == 2.6
    assert result["actor"]["batch_widths"] == {"2": 10, "3": 10}
    assert result["actor"]["batch_triggers"] == {"full_width": 5, "wait_timeout": 15}
    assert result["actor"]["device_service_ms"] == 12
    assert result["actor"]["settled_prepare_overlap_ms"] == 2
    assert summarize_online(tmp_path, 2)["committed_policy_decisions_per_second"] == 0


def test_summary_reports_device_and_only_shows_vram_for_cuda(tmp_path: Path) -> None:
    _run(tmp_path)
    result = summarize_online(tmp_path, 1)
    cpu = format_run_summary("run", result, setup={"environment": {"device": "cpu", "accelerator": "arm"}})
    assert "cpu" in cpu and "peak_rss" in cpu and "vram" not in cpu
    gpu = format_run_summary("run", result, setup={"environment": {"device": "cuda:1", "accelerator": "L4"}})
    assert "cuda:1" in gpu and "L4" in gpu and "peak_vram_alloc" in gpu


def _hybrid(path: Path) -> None:
    events = _run(path)
    events[0]["rloo_every_rounds"] = 2
    for event in events:
        if event.get("round") not in (1, 3) or "credit_mode" not in event:
            continue
        event["credit_mode"] = "gae"
        if event["type"] != "rloo_round_committed":
            continue
        n = event["round"]
        terminal = n == 3
        count = 2 if terminal else 0
        summary = event["summary"]
        summary.update(credit_mode="gae", segment_count=2, terminal_runs=count, valid_runs=count, truncated_segments=2-count)
        metrics = Path(event["metrics"])
        data = json.loads(metrics.read_text())
        data["metrics"][0]["mode"] = "gae"
        data.update(credit_mode="gae", summary=summary, segments=[
            {"run_id": f"lane{i}", "seed": f"GAE-A-1-{i}-1", "character": "Ironclad", "ascension": 0,
             "terminal": terminal, "budget_exhausted": False, "bootstrap_value": None if terminal else 0.1,
             "steps": 15, "policy_decisions": 5 * n} for i in range(2)
        ])
        metrics.write_text(json.dumps(data))
    _write(path, events)


def test_hybrid_distinguishes_segments_and_episodes_and_uses_weighted_rates(tmp_path: Path) -> None:
    _hybrid(tmp_path)
    bench = summarize_online(tmp_path, 0)
    assert bench["verification"] == {
        "terminal_runs": 4, "truncated_segments": 2, "budget_exhausted": 0, "paused_games": 0,
    }
    modes = bench["by_credit_mode"]
    assert modes["rloo"]["terminal_runs"] == 2
    assert modes["gae"]["rounds"] == 2
    assert modes["gae"]["committed_policy_decisions_per_second"] == 9 / (3 + 7)
    assert modes["rloo"]["committed_policy_decisions_per_second"] == 18 / 5
    assert "GAE rounds=2 decisions=9" in format_run_summary("hybrid", bench)


def test_budget_exhaustion_refills_the_slot_without_scoring_a_terminal(tmp_path: Path) -> None:
    _hybrid(tmp_path)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    event = next(e for e in events if e["type"] == "rloo_round_committed")
    summary = event["summary"]
    summary.update(planned_runs=3, segment_count=3, budget_exhausted=1, truncated_segments=3)
    metrics = Path(event["metrics"])
    data = json.loads(metrics.read_text())
    data["summary"] = summary
    first = data["segments"][0]
    first.update(steps=10, policy_decisions=4)
    data["segments"].insert(0, dict(
        first, steps=5, policy_decisions=1, run_id="spent", seed="GAE-A-1-0-0", budget_exhausted=True,
    ))
    metrics.write_text(json.dumps(data))
    _write(tmp_path, events)
    bench = summarize_online(tmp_path, 0)
    assert bench["verification"] == {
        "terminal_runs": 4, "truncated_segments": 3, "budget_exhausted": 1, "paused_games": 0,
    }
    assert bench["by_credit_mode"]["gae"]["terminal_runs"] == 2
    assert "budget_exhausted=1" in format_run_summary("budget", bench)


@pytest.mark.parametrize(("index", "bad"), [
    (1, {"steps": 14}), (1, {"bootstrap_value": None}), (1, {"bootstrap_value": 1.2}),
    (3, {"run_id": "other"}), (3, {"bootstrap_value": 0.4}),
])
def test_hybrid_validates_horizon_continuations_and_boundary_values(tmp_path: Path, index: int, bad: dict) -> None:
    _hybrid(tmp_path)
    metrics = tmp_path / f"rollouts/attempt-{index}/metrics.json"
    data = json.loads(metrics.read_text())
    data["segments"][0].update(bad)
    metrics.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        summarize_online(tmp_path, 0)


@pytest.mark.parametrize("failure", ["commit", "checkpoint", "count", "mode", "version", "roots", "duration", "clock", "duplicate", "evaluation", "error", "budget"])
def test_inconsistent_or_incomplete_runs(tmp_path: Path, failure: str) -> None:
    events = _run(tmp_path)
    match failure:
        case "commit":
            events.pop(-2)
        case "checkpoint":
            events.pop()
        case "count":
            events[-2]["committed_policy_decisions"] = 27
        case "mode":
            events[0]["rloo_every_rounds"] = 2
        case "version":
            events[6]["behavior_policy_id"] = "policy:0"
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


def test_visible_summary_and_nonoverlapping_update_clock(tmp_path: Path) -> None:
    events = _run(tmp_path)
    for event in (e for e in events if e["type"] == "rloo_round_committed"):
        n = event["round"]
        path = Path(event["metrics"])
        data = json.loads(path.read_text())
        event["summary"]["critic_visible"] = {
            "stored_rows": 40 * n, "capacity": 200, "reused_rows": 30 * n, "compared_rows": 0,
        }
        data["summary"] = event["summary"]
        path.write_text(json.dumps(data))
    _write(tmp_path, events)
    assert summarize_online(tmp_path, 1)["critic_visible"] == {
        "reused_rows": 150, "compared_rows": 0, "max_stored_rows": 120, "max_capacity": 200, "rounds_with_reuse": 2,
    }
    events[6]["round_wall_seconds"] = 2.9
    _write(tmp_path, events)
    with pytest.raises(ValueError, match="commit clock"):
        summarize_online(tmp_path, 1)


@pytest.mark.parametrize("custom_project", [False, True])
def test_autospire_bench_inherits_project_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_project: bool,
) -> None:
    from autospire import benchmark, cli
    from autospire.config import ModelConfig, TrainingConfig, read_config
    from autospire.json_types import json_object
    from autospire.presets import preset_paths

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
    preset = TrainingConfig.from_json(fields)
    preset.fields["trainingMemoryBudgetMiB"] = preset.training_memory_budget_mib

    class Configured(Exception):
        pass

    async def inspect(model, config: TrainingConfig, root, *, emit) -> None:
        assert model == ModelConfig.from_json(model_fields)
        assert config == preset
        raise Configured

    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    options = ["--config", str(configs / "autospire.yaml")] if custom_project else []
    with pytest.raises(Configured):
        cli.main([*options, "bench", "online", str(tmp_path / "project-defaults")])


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
        "by_credit_mode": {"gae": {"rounds": 6, "committed_policy_decisions": 22500,
                                   "committed_policy_decisions_per_second": 1500.0, "terminal_runs": 8,
                                   "truncated_segments": 14, "budget_exhausted": 0}},
        "memory": {"round_peak_active_bytes": 7 * 1024**3},
        "process_peak_rss_bytes": 3 * 1024**3,
    }
    cand = {**base, "committed_policy_decisions_per_second": 1650.0}
    (base_dir / "benchmark.json").write_text(json.dumps(base))
    (cand_dir / "benchmark.json").write_text(json.dumps(cand))
    benchmark.main(["summarize-ab", str(base_dir), str(cand_dir), "--base-label", "old", "--cand-label", "new"])
    out = capsys.readouterr().out
    assert "A/B Comparison (old -> new)" in out and "+10.0%" in out
