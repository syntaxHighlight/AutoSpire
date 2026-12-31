from __future__ import annotations

import json
from http import HTTPStatus
from pathlib import Path

import pytest

from autospire.training.dashboard import RunStore, dispatch_get


def _write_events(path: Path, events: list[dict[str, object]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for ev in events:
            stream.write(json.dumps(ev, ensure_ascii=False) + "\n")


def _sample_round(step: int, *, floors: float = 12.0, boss: int = 2, boss2: int = 1, wins: int = 0) -> dict[str, object]:
    return {
        "type": "rloo_round_committed",
        "round": step,
        "committed_policy_decisions": 3520,
        "committed_policy_decisions_per_second": 550.0,
        "commit_interval_seconds": 6.4,
        "round_peak_device_active_bytes": 4 * 1024**3,
        "device_active_bytes": 1 * 1024**3,
        "elapsed_seconds": step * 6.4,
        "summary": {
            "mean_floors_reached": floors,
            "max_floors_reached": int(floors) + 8,
            "valid_runs": 16,
            "wins": wins,
            "act1_boss_wins": boss,
            "act2_boss_wins": boss2,
            "mean_native_progress": 0.4,
            "policy_loss": -0.05,
            "actor_gradient_norm": 1.2,
            "actor_gradient_clip_scale": 1.0,
            "critic_gradient_norm": 2.0,
            "critic_gradient_clip_scale": 0.75,
            "critic_value_loss": 0.02,
            "critic_combat_value_loss": 0.018,
            "critic_between_combat_value_loss": 0.022,
            "critic_explained_variance": 0.35,
            "combat_entropy": 0.72,
            "between_combat_entropy": 0.58,
            "combat_mean_prob": 0.61,
            "between_combat_mean_prob": 0.68,
            "mean_within_group_score_sd": 0.01,
            "mean_abs_advantage": 0.015,
            "nonzero_advantage_fraction": 0.95,
            "eligible_groups": 16,
            "tied_groups": 1,
            "capture_seconds": 4.2,
            "update_seconds": 2.1,
            "by_opening": [
                {
                    "character": "CHARACTER.IRONCLAD", "ascension": 0,
                    "valid_runs": 8, "wins": wins, "act1_boss_wins": boss, "act2_boss_wins": boss2, "mean_floors_reached": floors + 2,
                },
                {
                    "character": "CHARACTER.IRONCLAD", "ascension": 1,
                    "valid_runs": 4, "wins": 0, "act1_boss_wins": 0, "act2_boss_wins": 0, "mean_floors_reached": floors - 4,
                },
                {
                    "character": "CHARACTER.DEFECT", "ascension": 0,
                    "valid_runs": 4, "wins": 0, "act1_boss_wins": 1, "act2_boss_wins": 1, "mean_floors_reached": floors + 4,
                },
            ],
        },
    }


def test_run_store_reads_incrementally_and_aggregates_per_character(tmp_path: Path) -> None:
    events_path = tmp_path / "exp-a" / "events.jsonl"
    _write_events(events_path, [
        {"type": "rloo_started", "rounds": 100, "optimizer": "muon", "learning_rate": 0.0003, "rollout_concurrency": 28,
         "max_grad_norm": 3.0, "critic_max_grad_norm": 1.5, "combat_lambda": 0.985,
         "combat_entropy_weight": 0.0025, "between_combat_entropy_weight": 0.006,
         "rollout_ascensions": {"Ironclad": 9, "Defect": 10}},
        {"type": "rloo_group", "round": 1, "ignored": True},
        _sample_round(1, floors=10.0, boss=4, boss2=2, wins=0),
        {
            "type": "rloo_evaluation", "round": 1, "character": "Ironclad", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 0, "act1_boss_wins": 8, "act2_boss_wins": 4,
            "mean_floors_reached": 16.0, "max_floors_reached": 30, "mean_remaining_progress": 0.5,
        },
        {
            "type": "rloo_evaluation", "round": 1, "character": "Defect", "ascension": 1,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 2, "act1_boss_wins": 16, "act2_boss_wins": 8,
            "mean_floors_reached": 24.0, "max_floors_reached": 50, "mean_remaining_progress": 0.3,
        },
    ])

    store = RunStore(tmp_path)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["id"] == "exp-a"
    assert runs[0]["latest_round"] == 1
    assert runs[0]["target_rounds"] == 100
    config = runs[0]["config"]
    assert config["max_grad_norm"] == 3.0
    assert config["critic_max_grad_norm"] == 1.5
    assert config["combat_lambda"] == 0.985
    assert config["combat_entropy_weight"] == 0.0025
    assert config["between_combat_entropy_weight"] == 0.006
    assert config["rollout_ascensions"] == {"Ironclad": 9, "Defect": 10}
    assert runs[0]["kpi"]["act2_boss_win_rate"] == pytest.approx(2 / 16)
    assert runs[0]["latest_eval_by_char"]["铁甲战士"]["mean_floors"] == pytest.approx(16.0)
    assert runs[0]["latest_eval_by_char"]["铁甲战士"]["boss2_rate"] == pytest.approx(4 / 32)
    assert runs[0]["latest_eval_by_char"]["故障机器人"]["ascension"] == 1
    assert runs[0]["latest_eval_by_char"]["故障机器人"]["boss2_rate"] == pytest.approx(8 / 32)

    # Append a partial half-written line — must be ignored until newline arrives.
    with events_path.open("a", encoding="utf-8") as stream:
        stream.write('{"type": "rloo_round_committed", "round": 2')
    assert store.list_runs()[0]["latest_round"] == 1

    # Complete the line and verify incremental pickup without re-reading round 1.
    tail = json.dumps(_sample_round(2, floors=18.0, boss=8, wins=1))
    with events_path.open("r+b") as stream:
        data = stream.read()
        cut = data.rfind(b"\n") + 1
        stream.seek(cut)
        stream.truncate()
        stream.write((tail + "\n").encode("utf-8"))

    series = store.get_series(["exp-a"])["exp-a"]
    assert series["round_steps"] == [1, 2]
    assert series["round_metrics"]["core/mean_floors"] == [10.0, 18.0]
    assert series["round_metrics"]["sys/gpu_peak_gib"] == [4.0, 4.0]
    assert series["round_metrics"]["signal/combat_entropy"] == [0.72, 0.72]
    assert series["round_metrics"]["signal/between_combat_entropy"] == [0.58, 0.58]
    metrics = series["round_metrics"]
    assert metrics["opt/actor_gradient_norm"] == [1.2, 1.2]
    assert metrics["opt/actor_gradient_clip_scale"] == [1.0, 1.0]
    assert metrics["opt/critic_gradient_norm"] == [2.0, 2.0]
    assert metrics["opt/critic_gradient_clip_scale"] == [0.75, 0.75]
    assert metrics["sys/decisions"] == [3520, 3520]
    assert metrics["sys/throughput_dec_s"] == [550.0, 550.0]
    # Weighted Ironclad rollout across A0 (8 runs @ 12.0) and A1 (4 runs @ 6.0) -> 10.0
    assert series["train_chars"]["floors"]["铁甲战士"][0] == pytest.approx(10.0)
    assert series["train_chars"]["boss2_rate"]["铁甲战士"][0] == pytest.approx(2 / 12)
    assert series["train_chars"]["floors"]["故障机器人"][0] == pytest.approx(14.0)
    assert series["train_chars"]["boss2_rate"]["故障机器人"][0] == pytest.approx(1 / 4)
    # Weighted eval aggregate across Ironclad (16.0) and Defect (24.0) -> 20.0
    assert series["eval_steps"] == [1]
    assert series["eval_metrics"]["eval/mean_floors"] == [pytest.approx(20.0)]
    assert series["eval_metrics"]["eval/outcome_win_rate"] == [pytest.approx(2 / 64)]
    assert series["eval_metrics"]["eval/act1_boss_win_rate"] == [pytest.approx(24 / 64)]
    assert series["eval_metrics"]["eval/act2_boss_win_rate"] == [pytest.approx(12 / 64)]
    assert series["eval_chars"]["铁甲战士"]["boss2_rate"] == [pytest.approx(4 / 32)]
    assert series["eval_chars"]["故障机器人"]["boss2_rate"] == [pytest.approx(8 / 32)]


def test_run_store_resets_when_file_truncated_and_supports_single_experiment_dir(tmp_path: Path) -> None:
    exp_dir = tmp_path / "solo"
    events_path = exp_dir / "events.jsonl"
    _write_events(events_path, [_sample_round(1), _sample_round(2), _sample_round(3)])

    store = RunStore(exp_dir)
    assert store.list_runs()[0]["latest_round"] == 3

    _write_events(events_path, [_sample_round(1, floors=5.0)])
    assert store.list_runs()[0]["latest_round"] == 1
    assert store.get_series(["solo"])["solo"]["round_steps"] == [1]


def test_dashboard_http_routes_serve_ui_and_json_api(tmp_path: Path) -> None:
    _write_events(tmp_path / "run-1" / "events.jsonl", [_sample_round(i, floors=float(i)) for i in range(1, 251)])
    store = RunStore(tmp_path)

    status, ctype, body = dispatch_get(store, "/")
    assert status is HTTPStatus.OK and "text/html" in ctype
    html = body.decode("utf-8")
    assert "AutoSpire 面板" in html
    assert "/assets/dashboard.css" in html
    assert "/assets/app.js" in html

    status, ctype, body = dispatch_get(store, "/assets/dashboard.css")
    assert status is HTTPStatus.OK and "text/css" in ctype and len(body) > 0

    status, ctype, body = dispatch_get(store, "/assets/core.js")
    assert status is HTTPStatus.OK and "javascript" in ctype and b"loadDashboardConfig" in body

    for bad_asset in ("/assets/../dashboard.py", "/assets/missing.js", "/assets/nested/file.js"):
        status, _, _ = dispatch_get(store, bad_asset)
        assert status is HTTPStatus.NOT_FOUND

    status, ctype, body = dispatch_get(store, "/api/runs")
    assert status is HTTPStatus.OK and "application/json" in ctype
    payload = json.loads(body)
    assert [r["id"] for r in payload["runs"]] == ["run-1"]
    assert payload["runs"][0]["latest_round"] == 250

    status, _, body = dispatch_get(store, "/api/series?runs=run-1&max_points=100")
    assert status is HTTPStatus.OK
    steps = json.loads(body)["series"]["run-1"]["round_steps"]
    assert len(steps) == 100
    assert steps[0] == 1 and steps[-1] == 250

    status, _, _ = dispatch_get(store, "/api/unknown")
    assert status is HTTPStatus.NOT_FOUND


def test_lttb_downsampling_preserves_endpoints_and_spike(tmp_path: Path) -> None:
    events = [_sample_round(i, floors=(50.0 if i == 120 else 10.0)) for i in range(1, 301)]
    _write_events(tmp_path / "spike" / "events.jsonl", events)
    store = RunStore(tmp_path)
    series = store.get_series(["spike"], max_points=60)["spike"]
    assert series["round_steps"][0] == 1
    assert series["round_steps"][-1] == 300
    assert len(series["round_steps"]) <= 60
    assert 50.0 in series["round_metrics"]["core/mean_floors"]


def test_phase_credit_diagnostics_and_sparse_metrics_follow_checkpoint_sync(tmp_path: Path) -> None:
    events = tmp_path / "train" / "events.jsonl"
    _write_events(events, [
        {"type": "rloo_checkpoint_synced", "round": 0},
        {"type": "rloo_round_committed", "round": 1, "committed_policy_decisions": 768, "summary": {
            "terminal_runs": 3, "valid_runs": 3, "budget_exhausted": 1, "wins": 0,
            "mean_abs_advantage": 0.09, "nonzero_advantage_fraction": 0.875,
            "gpu": {"utilization.gpu": 63.2, "memory.used": 13780, "power.draw": 62.5},
            "cpu_utilization": 74.5,
            "credit_diagnostics": {
                "combat": {"advantage_rms": 0.12, "decision_count": 683},
                "between_combat": {"advantage_rms": 0.0, "decision_count": 85, "critic_bias": -0.4},
            },
        }},
    ])
    store = RunStore(tmp_path)
    assert store.list_runs()[0]["synced_round"] == 0
    _write_events(events, [
        {"type": "rloo_round_committed", "round": 2, "committed_policy_decisions": 1024, "summary": {
            "terminal_runs": 4, "valid_runs": 4, "budget_exhausted": 0, "wins": 1, "mean_abs_advantage": 0.15,
            "credit_diagnostics": {"combat": {"advantage_rms": 0.08}, "between_combat": {"advantage_rms": 0.21}},
        }},
        {"type": "rloo_checkpoint_synced", "round": 2},
    ], append=True)
    assert store.list_runs()[0]["synced_round"] == 2
    metrics = store.get_series(["train"])["train"]["round_metrics"]
    assert metrics["sys/utilization.gpu"] == [63.2, None]
    assert metrics["sys/utilization.cpu"] == [74.5, None]
    assert metrics["sys/memory.used"] == [13780, None]
    assert metrics["sys/power.draw"] == [62.5, None]
    assert metrics["credit/combat/advantage_rms"] == [0.12, 0.08]
    assert metrics["credit/between_combat/advantage_rms"] == [0, 0.21]
    assert metrics["credit/combat/decision_count"] == [683, None]
    assert metrics["credit/between_combat/decision_count"] == [85, None]
    assert metrics["credit/between_combat/critic_bias"] == [-0.4, None]
    assert metrics["sys/decisions"] == [768, 1024]
    assert metrics["signal/mean_abs_advantage"] == [0.09, 0.15]
    assert metrics["signal/nonzero_advantage_fraction"] == [0.875, None]
    assert metrics["core/win_rate"] == [0, 0.25]
    assert metrics["sys/terminal_runs"] == [3, 4]
    assert metrics["core/outcome_budget_rate"] == [pytest.approx(0.25), 0.0]
    assert "sys/budget_exhausted" not in metrics
    assert store.list_runs()[0]["kpi"]["terminal_runs"] == 4


def test_round_without_valid_games_preserves_missing_rates_and_gradients(tmp_path: Path) -> None:
    _write_events(tmp_path / "train" / "events.jsonl", [
        {"type": "rloo_round_committed", "round": 1, "committed_policy_decisions": 0, "summary": {
            "valid_runs": 0, "wins": 0, "terminal_runs": 0, "budget_exhausted": 4, "credit_diagnostics": {},
            "actor_gradient_norm": None,
        }},
        _sample_round(2, wins=4),
    ])
    metrics = RunStore(tmp_path).get_series(["train"])["train"]["round_metrics"]
    assert metrics["core/win_rate"] == [None, 0.25]
    assert metrics["sys/decisions"] == [0, 3520]
    assert metrics["opt/actor_gradient_norm"] == [None, 1.2]


def test_archived_ab_comparison_with_and_without_events(tmp_path: Path) -> None:
    for side in ("base", "cand"):
        root = tmp_path / "ab" / side
        root.mkdir(parents=True)
        (root / "benchmark.json").write_text(json.dumps({
            "configuration": {"rounds": 1, "group_size": 4, "groups_per_round": 2},
            "rounds": [{"round": 1, "round_peak_active_bytes": 3 * 1024**3, "mean_native_progress": 0.3}],
            "warmup_rounds": 0, "drain_rounds": 0, "measured_rounds": 1, "capture_decisions_per_second": 1200,
        }))
    _write_events(tmp_path / "ab/cand/events.jsonl", [_sample_round(1)])
    store = RunStore(tmp_path)
    runs = {r["id"]: r for r in store.list_runs()}
    assert set(runs) == {"ab/base", "ab/cand"}
    assert not runs["ab/base"]["active"]
    assert runs["ab/cand"]["benchmark"]["capture_decisions_per_second"] == 1200
    for row in runs.values():
        bench = row["benchmark"]
        assert (bench["warmup_rounds"], bench["measured_rounds"], bench["drain_rounds"]) == (0, 1, 0)
        assert (bench["groups_per_round"], bench["group_size"]) == (2, 4)
    (tmp_path / "ab/base/gpu-summary.json").write_text('{"window":{"utilization.gpu":84.2}}')
    assert next(r for r in store.list_runs() if r["id"] == "ab/base")["gpu"]["utilization.gpu"] == 84.2
    series = store.get_series(list(runs))
    assert series["ab/base"]["round_metrics"]["sys/gpu_peak_gib"] == [3.0]
    assert series["ab/cand"]["round_metrics"]["sys/gpu_peak_gib"] == [4.0]
    assert series["ab/cand"]["round_steps"] == [1]


def test_standalone_eval_uses_checkpoint_round(tmp_path: Path) -> None:
    _write_events(tmp_path / "events.jsonl", [{
        "type": "rloo_evaluation", "round": 32, "character": "Ironclad",
        "verified_terminal_runs": 4, "wins": 1,
    }])
    row = RunStore(tmp_path).list_runs()[0]
    assert row["latest_round"] == 32
    assert row["round_count"] == 0
    assert row["latest_eval_by_char"]["铁甲战士"]["win_rate"] == 0.25


def test_partial_evaluation_survives_restore_replay_and_restart(tmp_path: Path) -> None:
    from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES

    path = tmp_path / "resume/events.jsonl"
    start = {"type": "rloo_started", "completed_rounds": 32, "rounds": 128}
    restored = {
        "type": "rloo_evaluation_restored", "round": 32, "character": "Ironclad", "target_ascension": 2,
        "verified_terminal_runs": 4, "known_scores": 2, "wins": 1, "act1_boss_wins": 1,
        "mean_floors_reached": 10, "mean_remaining_progress": 0.2,
    }
    completed = {
        "type": "rloo_evaluation", "round": 32, "character": "Silent", "ascension": 1,
        "verified_terminal_runs": 2, "known_scores": 1, "wins": 2, "act1_boss_wins": 1,
        "mean_floors_reached": 40, "mean_remaining_progress": 0.8,
    }
    # A new workspace has the checkpoint receipt, but none of the original session's events.
    _write_events(path, [ev for ev in (start, restored) if ev["type"] not in TRANSIENT_TRAINING_EVENT_TYPES])
    store = RunStore(tmp_path)
    assert store.list_runs()[0]["latest_eval_by_char"]["铁甲战士"]["ascension"] == 2
    _write_events(path, [start, restored, completed, restored, completed], append=True)
    result = store.get_series(["resume"])["resume"]
    assert result["eval_steps"] == [32]
    assert result["eval_metrics"] == {
        "eval/mean_win_rate": [None], "eval/act1_boss_win_rate": [pytest.approx(2 / 3)],
        "eval/act2_boss_win_rate": [None],
        "eval/mean_floors": [20], "eval/mean_progress": [pytest.approx(0.4)],
        "eval/outcome_win_rate": [0.5],
        "eval/outcome_defeat_rate": [0.5],
        "eval/outcome_budget_rate": [0.0],
        "eval/outcome_error_rate": [0.0],
    }
    assert all(char["steps"] == [32] for char in result["eval_chars"].values())
    # Replaying a receipt from the previous panel must not erase the current one.
    next_panel = {**restored, "round": 64, "mean_floors_reached": 25}
    _write_events(path, [_sample_round(64), next_panel, restored], append=True)
    result = store.get_series(["resume"])["resume"]
    assert result["eval_steps"] == [32, 64]
    assert result["eval_chars"]["铁甲战士"]["steps"] == [32, 64]
    assert result["latest_eval_by_char"]["铁甲战士"]["round"] == 64
    assert store.list_runs()[0]["latest_eval"] == {"mean_win_rate": None, "round": 64, "mean_floors": 25}
    assert RunStore(tmp_path).get_series(["resume"])["resume"] == result
    _write_events(path, [start, restored], append=True)
    assert store.get_series(["resume"])["resume"]["eval_steps"] == [32]
    assert store.list_runs()[0]["latest_eval"] == {"mean_win_rate": None, "round": 32, "mean_floors": 20}


def test_single_target_restored_evaluation_replaces_the_whole_result(tmp_path: Path) -> None:
    path = tmp_path / "solo/events.jsonl"
    restored = {"type": "rloo_evaluation_restored", "round": 5, "verified_terminal_runs": 3, "wins": 2}
    _write_events(path, [restored, restored])
    store = RunStore(tmp_path)
    assert store.get_series(["solo"])["solo"]["eval_metrics"]["eval/outcome_win_rate"] == [pytest.approx(2 / 3)]
    _write_events(path, [{**restored, "type": "rloo_evaluation", "verified_terminal_runs": 0, "wins": 0}], append=True)
    assert store.get_series(["solo"])["solo"]["eval_metrics"]["eval/outcome_win_rate"] == [None]


def test_rollback_rounds_truncate_abandoned_branch(tmp_path: Path) -> None:
    events_path = tmp_path / "rollback" / "events.jsonl"
    _write_events(events_path, [
        _sample_round(1, floors=5.0),
        _sample_round(2, floors=10.0),
        _sample_round(3, floors=15.0),
        _sample_round(4, floors=20.0),
        _sample_round(5, floors=25.0),
        # Restart from round 0 -> round 1..3
        _sample_round(1, floors=6.0),
        _sample_round(2, floors=7.0),
        _sample_round(3, floors=8.0),
        # Continue to 5, then roll back to 3..4
        _sample_round(4, floors=9.0),
        _sample_round(5, floors=11.0),
        _sample_round(3, floors=13.0),
        _sample_round(4, floors=14.0),
    ])
    store = RunStore(tmp_path)
    series = store.get_series(["rollback"])["rollback"]
    assert series["round_steps"] == [1, 2, 3, 4]
    assert series["round_metrics"]["core/mean_floors"] == [6.0, 7.0, 13.0, 14.0]
    assert series["train_chars"]["floors"]["故障机器人"] == [10.0, 11.0, 17.0, 18.0]
    assert series["kpi"]["round"] == 4
    assert series["kpi"]["mean_floors"] == 14.0


def test_rollback_started_and_repeated_eval_deduplicate_without_double_counting(tmp_path: Path) -> None:
    events_path = tmp_path / "resume" / "events.jsonl"
    _write_events(events_path, [
        {"type": "rloo_started", "completed_rounds": 0, "rounds": 1000},
        _sample_round(879, floors=20.0),
        _sample_round(880, floors=21.0),
        {
            "type": "rloo_evaluation", "round": 896, "character": "Ironclad", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 0, "act1_boss_wins": 4,
            "mean_floors_reached": 12.0, "max_floors_reached": 20, "mean_remaining_progress": 0.6,
        },
        {
            "type": "rloo_evaluation", "round": 896, "character": "Defect", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 0, "act1_boss_wins": 4,
            "mean_floors_reached": 16.0, "max_floors_reached": 24, "mean_remaining_progress": 0.5,
        },
        _sample_round(920, floors=23.0),
        # Crash & resume from checkpoint 879
        {"type": "rloo_started", "completed_rounds": 879, "rounds": 1000},
        _sample_round(880, floors=27.0),
        {
            "type": "rloo_evaluation", "round": 896, "character": "Ironclad", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 8, "act1_boss_wins": 16,
            "mean_floors_reached": 30.0, "max_floors_reached": 50, "mean_remaining_progress": 0.2,
        },
        {
            "type": "rloo_evaluation", "round": 896, "character": "Defect", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 16, "act1_boss_wins": 24,
            "mean_floors_reached": 40.0, "max_floors_reached": 50, "mean_remaining_progress": 0.1,
        },
    ])
    store = RunStore(tmp_path)
    series = store.get_series(["resume"])["resume"]
    assert series["round_steps"] == [879, 880]
    assert series["round_metrics"]["core/mean_floors"] == [20.0, 27.0]
    assert series["eval_steps"] == [896]
    assert series["eval_chars"]["铁甲战士"]["steps"] == [896]
    assert series["eval_chars"]["故障机器人"]["steps"] == [896]
    # Must NOT double-count aborted R896 eval (64 runs total, not 128)
    assert series["eval_metrics"]["eval/outcome_win_rate"] == [pytest.approx(24 / 64)]
    assert series["eval_metrics"]["eval/act1_boss_win_rate"] == [pytest.approx(40 / 64)]
    assert series["eval_metrics"]["eval/mean_floors"] == [pytest.approx(35.0)]
    assert series["latest_eval_by_char"]["铁甲战士"]["mean_floors"] == pytest.approx(30.0)
    assert series["latest_eval_by_char"]["铁甲战士"]["wins"] == 8


def test_adaptive_dashboard_ingests_ppo_and_unknown_metrics_and_config(tmp_path: Path) -> None:
    events_path = tmp_path / "adaptive" / "events.jsonl"
    _write_events(events_path, [
        {
            "type": "rloo_started",
            "rounds": 128,
            "async_pipeline_lag": 1,
            "ppo_clip_eps": 0.2,
            "custom_tag": "diag-v10",
            "learner_session": "ignored-internal-id",
        },
        {
            "type": "rloo_round_committed",
            "round": 1,
            "committed_policy_decisions": 1000,
            "summary": {
                "valid_runs": 4,
                "wins": 0,
                "act1_boss_wins": 1,
                "mean_floors_reached": 12.0,
                "approx_kl": 0.0042,
                "clip_fraction": 0.035,
                "custom_critic_aux_loss": 0.123,
                "custom_reward_bonus": 0.05,
                "custom_pack_ms": 14.2,
                "unclassified_scalar": 7.5,
                "gpu": {"utilization.gpu": 88.0, "clocks.sm": 1950.0, "samples": 12},
            },
        },
    ])
    store = RunStore(tmp_path)
    run_info = store.list_runs()[0]
    assert run_info["config"]["async_pipeline_lag"] == 1
    assert run_info["config"]["ppo_clip_eps"] == pytest.approx(0.2)
    assert run_info["config"]["custom_tag"] == "diag-v10"
    assert "learner_session" not in run_info["config"]

    metrics = store.get_series(["adaptive"])["adaptive"]["round_metrics"]
    assert metrics["opt/approx_kl"] == [pytest.approx(0.0042)]
    assert metrics["opt/clip_fraction"] == [pytest.approx(0.035)]
    assert metrics["critic/custom_critic_aux_loss"] == [pytest.approx(0.123)]
    assert metrics["signal/custom_reward_bonus"] == [pytest.approx(0.05)]
    assert metrics["sys/custom_pack_ms"] == [pytest.approx(14.2)]
    assert metrics["extra/unclassified_scalar"] == [pytest.approx(7.5)]
    assert metrics["sys/gpu.clocks.sm"] == [pytest.approx(1950.0)]
    assert "sys/gpu.samples" not in metrics

    status, content_type, body = dispatch_get(store, "/dashboard-config.json")
    assert status == HTTPStatus.OK
    assert "application/json" in content_type
    cfg = json.loads(body)
    chart_keys = {c.get("key") for c in cfg["charts"]}
    assert "opt/approx_kl" in chart_keys
    assert "opt/clip_fraction" in chart_keys
    assert "sys/utilization.cpu" in chart_keys

    ui_assets = Path(__file__).resolve().parents[2] / "src/autospire/training/dashboard_ui/assets"
    assert "function getEffectiveCharts()" in (ui_assets / "charts.js").read_text(encoding="utf-8")
    assert "loadDashboardConfig()" in (ui_assets / "app.js").read_text(encoding="utf-8")



def test_dashboard_extracts_model_scale_from_started_event(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({
            "type": "rloo_started",
            "rounds": 4096,
            "groups_per_round": 48,
            "group_size": 4,
            "parameter_count": 59_225_961,
            "active_parameter_count": 37_057_641,
            "model_configuration": {
                "width": 384,
                "heads": 6,
                "sceneLayers": "[A-L]",
                "characterExperts": {"layers": "[G-L]", "sharedWidth": 320, "expertWidth": 640},
                "critic": {"layers": 4},
            },
        }) + "\n",
        encoding="utf-8",
    )
    from autospire.training.run_metrics import RunCache

    cache = RunCache(run_id="scale-test", path=events)
    assert cache.refresh()
    cfg = cache.summary_payload(now=0.0)["config"]
    assert cfg["model_spec"] == "L12·D384·H6"
    assert cfg["model_layers"] == 12
    assert cfg["model_width"] == 384
    assert cfg["model_heads"] == 6
    assert cfg["model_moe_layers"] == 6
    assert cfg["model_critic_layers"] == 4
    assert cfg["parameter_count"] == 59_225_961
    assert cfg["active_parameter_count"] == 37_057_641

    ui_assets = Path(__file__).resolve().parents[2] / "src/autospire/training/dashboard_ui/assets"
    assert "function formatModelScale(" in (ui_assets / "core.js").read_text(encoding="utf-8")
    assert "模型规模" in (ui_assets / "panels.js").read_text(encoding="utf-8")



def test_dashboard_config_format_rules_i18n_y_bounds_and_ui_hover_fix() -> None:
    cfg = json.loads((Path(__file__).resolve().parents[2] / "configs/dashboard.json").read_text(encoding="utf-8"))
    rules = cfg["format_rules"]
    lr_idx = next(i for i, r in enumerate(rules) if r.get("match_contains") == "learning_rate")
    rate_idx = next(i for i, r in enumerate(rules) if r.get("match_suffix") == "_rate")
    assert lr_idx < rate_idx
    assert rules[lr_idx]["fmt"] == "sci"

    charts_by_key = {c["key"]: c for c in cfg["charts"] if "key" in c}
    assert charts_by_key["opt/adamw_learning_rate"]["fmt"] == "sci"
    assert charts_by_key["critic/critic_learning_rate"]["fmt"] == "sci"
    assert charts_by_key["sys/utilization.gpu"]["y_bounds"] == [0, 100]
    assert "opt/difference_grad_cos" not in charts_by_key
    assert "opt/effective_difference_grad_cap" not in charts_by_key
    assert "opt/effective_difference_weight" not in charts_by_key
    assert "critic/critic_rel_loss" not in charts_by_key
    assert "sys/history_adjoint_cohort_count" not in cfg["metric_labels"]

    assert charts_by_key["signal/effective_gae_lambda"]["tab"] == "signal"

    for key in ("learning_rate_schedule", "warmup_updates", "gae_lambda", "ema_decay", "rewards"):
        assert key in cfg["config_labels"]
    for removed in (
        "critic_relative_loss_weight", "efficiency_penalty", "difference_weight", "difference_grad_cap",
        "beta_target_ev", "between_causal_beta", "combat_lambda", "minCriticEv",
    ):
        assert removed not in cfg["config_labels"]
    assert cfg["config_labels"]["combat_entropy_weight"] == "战斗熵系数"
    assert cfg["config_labels"]["between_combat_entropy_weight"] == "局外熵系数"
    assert "experiment_dir" in cfg["config_hidden"]
    assert "opt/critic_trunk_grad_cos" not in cfg["metric_labels"]
    assert "opt/critic_trunk_grad_ratio" not in cfg["metric_labels"]


def test_seed_from_snapshot_preserves_elapsed_and_eval_char_entries(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache, _downsample_indices

    # Leading-None LTTB preserves first finite point
    vals: list[float | None] = [None, None, 10.0, 12.0, 20.0, 11.0, 15.0]
    idx = _downsample_indices(len(vals), 4, vals)
    assert idx[0] == 2
    assert idx[-1] == 6

    # Build initial run with rounds and partial-round eval
    events_path = tmp_path / "run_a" / "events.jsonl"
    _write_events(events_path, [
        {"type": "rloo_started", "completed_rounds": 0, "rounds": 200},
        {**_sample_round(1, floors=10.0), "elapsed_seconds": 120.5},
        {**_sample_round(2, floors=14.0), "elapsed_seconds": 245.0},
        {
            "type": "rloo_evaluation", "round": 2, "character": "Ironclad", "ascension": 0,
            "verified_terminal_runs": 10, "known_scores": 10, "wins": 2, "act1_boss_wins": 5,
            "mean_floors_reached": 18.0, "max_floors_reached": 30, "mean_remaining_progress": 0.4,
        },
    ])
    orig = RunCache(run_id="run_a", path=events_path)
    assert orig.refresh()
    snap = orig.series_payload(max_points=None)
    meta = orig.summary_payload(now=0.0)

    # Restore into a fresh cache on a resumed events file with a second character at same round 2
    resumed_path = tmp_path / "run_a_resumed" / "events.jsonl"
    _write_events(resumed_path, [
        {
            "type": "rloo_evaluation", "round": 2, "character": "Defect", "ascension": 0,
            "verified_terminal_runs": 10, "known_scores": 10, "wins": 6, "act1_boss_wins": 9,
            "mean_floors_reached": 26.0, "max_floors_reached": 40, "mean_remaining_progress": 0.2,
        },
    ])
    restored = RunCache(run_id="run_a", path=resumed_path)
    restored.seed_from_snapshot(snap, meta)
    assert restored.latest_kpi["elapsed_seconds"] == pytest.approx(245.0)
    assert restored.refresh()

    # Aggregate at round 2 must combine both Ironclad (restored) and Defect (new): (18+26)/2 = 22.0
    assert restored.eval_metrics["eval/mean_floors"] == [pytest.approx(22.0)]
    assert restored.eval_metrics["eval/outcome_win_rate"] == [pytest.approx(8 / 20)]

    # Truncating from round 2 must cleanly drop round 2 without KeyError/IndexError
    restored._truncate_from_step(2)
    assert restored.round_steps == [1]
    assert restored.latest_kpi["elapsed_seconds"] == pytest.approx(120.5)
    assert restored.eval_steps == []
    assert restored.summary_payload(now=0.0)["latest_eval"] is None

    # Guard against sparse/missing eval_metrics or short round_metrics
    sparse = RunCache(run_id="sparse", path=resumed_path)
    sparse.seed_from_snapshot({"round_steps": [1, 2], "round_metrics": {"core/mean_floors": [5.0]}, "eval_steps": [2], "eval_metrics": {}})
    assert sparse.latest_kpi["mean_floors"] is None
    assert sparse.summary_payload(now=0.0)["latest_eval"] == {"mean_win_rate": None, "round": 2, "mean_floors": None}


def test_dashboard_imports_without_ruamel() -> None:
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['ruamel'] = None; sys.modules['ruamel.yaml'] = None; "
        "import autospire.training.dashboard as d; import autospire.training.run_metrics as m; "
        "assert hasattr(d, 'RunStore'); "
        "scale = m._extract_model_scale({'width': 256, 'sceneLayers': 'AB'}); "
        "assert scale['model_width'] == 256 and scale['model_layers'] == 2"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_task005_run_metrics_and_dashboard_edge_cases(tmp_path: Path) -> None:
    from autospire.storage import StorageError
    from autospire.training.dashboard import RunStore, dispatch_get
    from autospire.training.dashboard_publish import DashboardPublisher
    from autospire.training.run_metrics import RunCache, _downsample_indices

    # 1. _downsample_indices with max_points == 2 must not ZeroDivisionError
    assert _downsample_indices(5, 2, [1.0, 2.0, 3.0, 4.0, 5.0]) == [0, 4]

    # 2. _ingest_started sanitizes NaN/Inf and series_payload guards sparse round_metrics
    events = tmp_path / "run with space" / "events.jsonl"
    _write_events(events, [
        {"type": "rloo_started", "rounds": 10, "bad_nan": float("nan"), "bad_inf": float("inf"), "ok_lr": 1e-4},
    ])
    cache = RunCache(run_id="run with space", path=events)
    assert cache.refresh()
    assert "bad_nan" not in cache.config
    assert "bad_inf" not in cache.config
    assert cache.config["ok_lr"] == pytest.approx(1e-4)
    cache.seed_from_snapshot({"round_steps": [1, 2, 3], "round_metrics": {"core/mean_floors": [5.0]}})
    series = cache.series_payload(max_points=None)
    assert series["round_metrics"]["core/mean_floors"] == [5.0, None, None]

    # 3. URL-decoded run_id on /api/model-preview/<run>.json
    (events.parent / "model-graph.json").write_text('{"modules":[]}', encoding="utf-8")
    store = RunStore(tmp_path)
    status, _, body = dispatch_get(store, "/api/model-preview/run%20with%20space.json")
    assert status == HTTPStatus.OK
    assert body == b'{"modules":[]}'

    # 4. DashboardPublisher.close() fallback catches StorageError when thread was never started
    class _FailingBackend:
        def target(self, rel: str) -> str:
            return f"s3://bucket/{rel}"

        def read_bytes_optional(self, _key: str) -> bytes | None:
            return None

        def upload_json(self, _data: object, _key: str, *, gzip_compress: bool = False) -> None:
            raise StorageError("transient upload failure")

    pub = DashboardPublisher(_FailingBackend(), "E1", "r1", events.parent, seed_existing=False)  # ty: ignore[invalid-argument-type]
    pub.close()  # must not raise


def test_run_cache_tracks_training_adjustments_diffs_and_snapshot_seed(tmp_path: Path) -> None:
    from autospire.training.run_metrics import DASHBOARD_CONFIG_PATH, RunCache

    cfg = json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
    assert any(t["id"] == "changelog" for t in cfg["tabs"])

    events = tmp_path / "exp-adj" / "events.jsonl"
    _write_events(events, [
        {
            "type": "rloo_started",
            "mode": "train",
            "run_id": "train-001",
            "commit": "aaa11111",
            "completed_rounds": 0,
            "optimizer_updates": 0,
            "rounds": 4096,
            "combat_policy_share": 0.92,
            "combat_lambda": 0.95,
            "learning_rate": 0.00045,
            "timestamp": "2026-12-24T20:00:00+00:00",
        },
        _sample_round(1, floors=10.0),
        _sample_round(2, floors=12.0),
    ])
    first = RunCache(run_id="exp-adj", path=events)
    assert first.refresh()
    snap = first.series_payload(max_points=None)
    assert len(snap["adjustments"]) == 1
    assert snap["adjustments"][0]["round"] == 0
    assert snap["adjustments"][0]["changes"] == []

    # Simulate a resumed run seeding from the prior snapshot and overriding combat_policy_share & combat_lambda.
    resumed_events = tmp_path / "exp-adj-resumed" / "events.jsonl"
    _write_events(resumed_events, [
        {
            "type": "rloo_started",
            "mode": "resume",
            "run_id": "resume-002",
            "commit": "bbb22222",
            "adjustment_note": "提高 combatPolicyShare 与 combatLambda",
            "completed_rounds": 2,
            "optimizer_updates": 4,
            "rounds": 4096,
            "combat_policy_share": 0.985,
            "combat_lambda": 0.985,
            "learning_rate": 0.00045,
            "timestamp": "2026-12-25T06:00:00+00:00",
        },
        _sample_round(3, floors=15.0),
    ])
    resumed = RunCache(run_id="exp-adj", path=resumed_events)
    resumed.seed_from_snapshot(snap)
    assert resumed.refresh()
    out = resumed.series_payload(max_points=None)
    assert len(out["adjustments"]) == 2
    adj = out["adjustments"][1]
    assert adj["round"] == 2
    assert adj["mode"] == "resume"
    assert adj["commit"] == "bbb22222"
    assert adj["note"] == "提高 combatPolicyShare 与 combatLambda"
    assert adj["changes"] == [
        {"key": "combat_lambda", "before": 0.95, "after": 0.985},
        {"key": "combat_policy_share", "before": 0.92, "after": 0.985},
    ]
    assert adj["config"]["combat_policy_share"] == 0.985
    assert resumed.summary_payload(0.0)["adjustment_count"] == 2

    # Rolling back to round 2 again replaces the prior round-2 entry instead of duplicating it.
    _write_events(resumed_events, [
        {
            "type": "rloo_started",
            "mode": "resume",
            "run_id": "resume-003",
            "completed_rounds": 2,
            "rounds": 4096,
            "combat_policy_share": 0.99,
            "combat_lambda": 0.985,
            "learning_rate": 0.00045,
        },
    ], append=True)
    assert resumed.refresh()
    assert len(resumed.adjustments) == 2
    assert resumed.adjustments[1]["run_id"] == "resume-003"
    assert resumed.adjustments[1]["config"]["combat_policy_share"] == 0.99


def test_run_cache_replaces_config_per_segment_when_optional_fields_disabled(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache

    # 1. Consecutive rloo_started segments in the same events.jsonl.
    events = tmp_path / "seg-replace" / "events.jsonl"
    _write_events(events, [
        {
            "type": "rloo_started",
            "mode": "train",
            "run_id": "train-001",
            "completed_rounds": 0,
            "rounds": 4096,
            "ppo_epochs": 2,
            "target_kl": 0.01,
            "init_from": "s3://example/seed",
            "learning_rate": 0.0004,
            "model_configuration": {"width": 256, "heads": 4, "sceneLayers": "[A-D]"},
        },
        _sample_round(1, floors=10.0),
        {
            "type": "rloo_started",
            "mode": "resume",
            "run_id": "resume-002",
            "completed_rounds": 1,
            "rounds": 4096,
            "ppo_epochs": 1,
            "learning_rate": 0.0004,
            "model_configuration": {"width": 256, "heads": 4, "sceneLayers": "[A-D]"},
        },
        _sample_round(2, floors=12.0),
    ])
    cache = RunCache(run_id="seg-replace", path=events)
    assert cache.refresh()

    # Current config reflects ONLY the latest segment; turned-off optional fields must not linger.
    assert cache.config["ppo_epochs"] == 1
    assert "target_kl" not in cache.config
    assert "init_from" not in cache.config
    summary_cfg = cache.summary_payload(0.0)["config"]
    assert "target_kl" not in summary_cfg
    assert "init_from" not in summary_cfg

    # Historical segment snapshots remain intact and changes record exact removals.
    assert len(cache.adjustments) == 2
    assert cache.adjustments[0]["config"]["ppo_epochs"] == 2
    assert cache.adjustments[0]["config"]["target_kl"] == pytest.approx(0.01)
    assert cache.adjustments[0]["config"]["init_from"] == "s3://example/seed"
    assert cache.adjustments[1]["config"]["ppo_epochs"] == 1
    assert "target_kl" not in cache.adjustments[1]["config"]
    assert "init_from" not in cache.adjustments[1]["config"]
    assert cache.adjustments[1]["changes"] == [
        {"key": "init_from", "before": "s3://example/seed", "after": None},
        {"key": "ppo_epochs", "before": 2, "after": 1},
        {"key": "target_kl", "before": 0.01, "after": None},
    ]

    # 2. Same replacement behavior across snapshot seed -> resumed events.jsonl.
    first_events = tmp_path / "seed-seg1" / "events.jsonl"
    _write_events(first_events, [
        {
            "type": "rloo_started",
            "mode": "train",
            "run_id": "train-001",
            "completed_rounds": 0,
            "rounds": 4096,
            "ppo_epochs": 2,
            "target_kl": 0.01,
            "init_from": "s3://example/seed",
        },
        _sample_round(1, floors=10.0),
    ])
    first_cache = RunCache(run_id="seed-seg", path=first_events)
    assert first_cache.refresh()
    snap = first_cache.series_payload(max_points=None)

    resumed_events = tmp_path / "seed-seg2" / "events.jsonl"
    _write_events(resumed_events, [
        {
            "type": "rloo_started",
            "mode": "resume",
            "run_id": "resume-002",
            "completed_rounds": 1,
            "rounds": 4096,
            "ppo_epochs": 1,
        },
        _sample_round(2, floors=14.0),
    ])
    resumed_cache = RunCache(run_id="seed-seg", path=resumed_events)
    resumed_cache.seed_from_snapshot(snap)
    assert resumed_cache.refresh()
    assert resumed_cache.config["ppo_epochs"] == 1
    assert "target_kl" not in resumed_cache.config
    assert "init_from" not in resumed_cache.config
    assert resumed_cache.adjustments[0]["config"]["target_kl"] == pytest.approx(0.01)
    assert "target_kl" not in resumed_cache.adjustments[1]["config"]


def test_training_separates_native_progress_from_victory_return(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from autospire.engine import EffectiveStart
    from autospire.rollouts.qualification import GroupPlan, SlotReport
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.rollouts.trajectory import ArchiveOutcome, NativeMilestones
    from autospire.training.online_outcomes import _round_objectives
    from autospire.training.run_metrics import DASHBOARD_CONFIG_PATH, RunCache

    # Identical A0 trajectory reaching floor 8 in Act 1 with 150 steps and defeat.
    start = EffectiveStart(seed="SEED-1", character="Ironclad", ascension=0)
    plan = GroupPlan.create(start, policy_id="sess:1", group_size=2, policy_seed=1)
    progress = NativeMilestones(floors_by_act=(8, 0, 0), bosses_by_act=(0, 0, 0))
    outcome = ArchiveOutcome(result="defeat", source="native")
    dummy_steps = [SimpleNamespace()] * 150
    ep = SimpleNamespace(
        run_id="run-0",
        steps=dummy_steps,
        behavior_logps=None,
        critic_inputs=None,
        critic_credit=None,
        progress=progress,
        outcome=outcome,
    )
    reports = tuple(
        SlotReport(slot=slot, stop="terminal", steps=150, policy_decisions=150, outcome=outcome, score=8.0 / 115.0)
        for slot in plan.slots
    )
    collection = RecipeGroupResult(
        manifest={},
        reports=reports,
        episodes=(ep, ep),  # type: ignore[arg-type]
        scores=(8.0 / 115.0, 8.0 / 115.0),
    )

    emitted: list[dict[str, object]] = []
    _, _, summary = _round_objectives(
        [collection], [plan], evidence=tmp_path / "g0.json", round_index=1,
        emit=emitted.append,  # type: ignore[arg-type]
    )
    expected_native = 8.0 / 115.0
    assert summary["mean_native_progress"] == pytest.approx(expected_native)
    assert emitted[0]["mean_native_progress"] == pytest.approx(expected_native)
    assert summary["mean_return"] == 0.0

    events_path = tmp_path / "progress-split" / "events.jsonl"
    _write_events(events_path, [{"type": "rloo_round_committed", "round": 1, "summary": summary}])
    cache = RunCache(run_id="progress-split", path=events_path)
    assert cache.refresh()
    metrics = cache.series_payload(max_points=None)["round_metrics"]
    assert metrics["core/mean_native_progress"] == [pytest.approx(expected_native)]
    assert metrics["core/win_rate"] == [0.0]

    cfg = json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
    charts_by_key = {c["key"]: c for c in cfg["charts"] if "key" in c}
    assert charts_by_key["core/mean_native_progress"]["title"] == "训练原生进度"
    assert charts_by_key["core/win_rate"]["title"] == "训练通关率"
    assert charts_by_key["eval/mean_progress"]["title"] == "评估原生进度"


def test_metrics_extraction_and_config_diffs(tmp_path: Path) -> None:
    from autospire.training.run_metrics import DASHBOARD_CONFIG_PATH, RunCache

    rl_events = tmp_path / "rl-run" / "events.jsonl"
    scene_experts = {
        "layers": "IJKL", "sharedWidth": 896, "expertWidth": 256, "scenes": ["combat", "card_select", "map", "meta"],
    }
    start = {
        "type": "rloo_started", "rounds": 4096, "scene_experts": scene_experts,
        "target_kl": 0.02, "rollout_ascensions": {"Ironclad": 9, "Regent": 10},
    }
    _write_events(rl_events, [
        {
            **start, "mode": "train", "completed_rounds": 0,
            "init_from": "s3://autospire/experiments/bootstrap-seed/checkpoints/round-192",
            "model_configuration": {
                "width": 384, "heads": 6, "sceneLayers": "[A-L]",
                "characterExperts": {"layers": "[A-D]", "sharedWidth": 640, "expertWidth": 512},
                "sceneExperts": scene_experts, "critic": {"layers": 4},
            },
        },
        {"type": "rloo_round_committed", "round": 1, "summary": {
            "actor_steps_performed": 0, "optimizer_steps_performed": 4, "kl_early_stop": False,
            "critic_brier_score": 0.25, "critic_combat_brier_score": 0.24, "critic_between_combat_brier_score": 0.26,
            "critic_value_loss": 0.70, "critic_win_loss": 0.45, "critic_floors_loss": 0.12, "critic_hp_loss": 0.08,
            "effective_gamma": 1.0, "effective_gae_lambda": 0.99,
        }},
        {**start, "mode": "resume", "completed_rounds": 1, "target_kl": 0.015,
         "rollout_ascensions": {"Ironclad": 10, "Regent": 10}},
        {"type": "rloo_round_committed", "round": 2, "summary": {
            "actor_steps_performed": 2, "optimizer_steps_performed": 2, "kl_early_stop": True,
            "critic_brier_score": 0.22, "critic_combat_brier_score": 0.21, "critic_between_combat_brier_score": 0.23,
            "critic_value_loss": 0.62, "critic_win_loss": 0.38, "critic_floors_loss": 0.10, "critic_hp_loss": 0.06,
            "effective_gamma": 1.0, "effective_gae_lambda": 0.99,
        }},
    ])
    cache = RunCache(run_id="rl-run", path=rl_events)
    assert cache.refresh()
    config = cache.summary_payload(now=0.0)["config"]
    assert config["model_spec"] == "L12·D384·H6"
    assert config["model_moe_layers"] == config["model_scene_moe_layers"] == config["model_critic_layers"] == 4
    assert config["scene_experts"] == scene_experts
    assert config["target_kl"] == 0.015
    assert config["rollout_ascensions"] == {"Ironclad": 10, "Regent": 10}
    metrics = cache.series_payload(max_points=None)["round_metrics"]
    assert metrics["opt/actor_steps_performed"] == [0, 2]
    assert metrics["opt/optimizer_steps_performed"] == [4, 2]
    assert metrics["opt/kl_early_stop"] == [0, 1]
    assert metrics["critic/brier_score"] == [0.25, 0.22]
    assert metrics["critic/combat_brier_score"] == [0.24, 0.21]
    assert metrics["critic/between_combat_brier_score"] == [0.26, 0.23]
    assert metrics["critic/value_loss"] == [0.70, 0.62]
    assert metrics["critic/win_loss"] == [0.45, 0.38]
    assert metrics["critic/floors_loss"] == [0.12, 0.10]
    assert metrics["critic/hp_loss"] == [0.08, 0.06]
    assert metrics["signal/effective_gamma"] == [1.0, 1.0]
    assert metrics["signal/effective_gae_lambda"] == [0.99, 0.99]
    assert not any(k.startswith("bootstrap/") for k in metrics)
    assert len(cache.adjustments) == 2
    changes = {c["key"]: c for c in cache.adjustments[1]["changes"]}
    assert changes["target_kl"] == {"key": "target_kl", "before": 0.02, "after": 0.015}
    assert changes["init_from"] == {
        "key": "init_from", "before": "s3://autospire/experiments/bootstrap-seed/checkpoints/round-192", "after": None,
    }
    assert changes["rollout_ascensions"]["before"] == start["rollout_ascensions"]
    assert changes["rollout_ascensions"]["after"] == config["rollout_ascensions"]

    cfg = json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
    charts = {c["key"]: c for c in cfg["charts"] if "key" in c}
    charts_by_id = {c["id"]: c for c in cfg["charts"]}
    for key in (
        "opt/actor_steps_performed", "opt/optimizer_steps_performed", "opt/kl_early_stop",
        "critic/brier_score", "critic/combat_brier_score", "critic/between_combat_brier_score",
        "critic/win_loss", "critic/floors_loss", "critic/hp_loss",
        "critic/combat_exit_value_jump", "signal/effective_gamma", "signal/effective_gae_lambda",
        "bootstrap/policy_kl", "bootstrap/combat_policy_kl",
        "bootstrap/between_combat_policy_kl", "bootstrap/critic_bce", "bootstrap/critic_brier",
        "bootstrap/critic_ev",
    ):
        assert key in charts
    for cid in ("cr_act_ev", "cr_act_bias", "cr_act_brier", "cr_act_count"):
        assert charts_by_id[cid]["buckets"] == ["act1", "act2", "act3"]
    assert charts["eval/mean_win_rate"]["overview"] is True
    assert not any("critic_q" in key for key in charts)
    for key in (
        "gamma", "gae_lambda", "ema_decay", "rewards", "rollout_ascensions", "scene_experts", "init_from",
        "ppo_clip_eps", "forcePromotionWinRate", "cooldownRounds", "train_critic",
    ):
        assert key in cfg["config_labels"]


def test_sparse_critic_metrics_keep_first_and_last_valid_points_within_budget(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache, _downsample_round_indices

    # Shared 4,096-round sparse fixture: flat mean floors (22.0), single late Brier score at R4095,
    # and two-point sparse ev at R3500 & R4095.
    total_rounds = 4096
    round_steps = list(range(1, total_rounds + 1))
    mean_floors: list[float | None] = [22.0] * total_rounds
    brier: list[float | None] = [None] * total_rounds
    brier[4094] = 0.25  # R4095
    ev: list[float | None] = [None] * total_rounds
    ev[3499] = 0.15  # R3500
    ev[4094] = 0.35  # R4095

    events_path = tmp_path / "sparse-critic" / "events.jsonl"
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.write_text("", encoding="utf-8")
    cache = RunCache(run_id="sparse-critic", path=events_path)
    cache.seed_from_snapshot({
        "round_steps": round_steps,
        "round_metrics": {
            "core/mean_floors": mean_floors,
            "critic/brier_score": brier,
            "critic/explained_variance": ev,
        },
    })

    for budget in (1200, 480):
        series = cache.series_payload(max_points=budget)
        steps = series["round_steps"]
        assert len(steps) <= budget
        assert steps == sorted(steps)
        assert len(set(steps)) == len(steps)
        assert steps[0] == 1
        assert steps[-1] == total_rounds

        assert 4095 in steps
        r4095_pos = steps.index(4095)
        mc_vals = series["round_metrics"]["critic/brier_score"]
        assert len(mc_vals) == len(steps)
        assert mc_vals[r4095_pos] == pytest.approx(0.25)
        assert all(v is None for i, v in enumerate(mc_vals) if i != r4095_pos)

        assert 3500 in steps
        r3500_pos = steps.index(3500)
        ev_vals = series["round_metrics"]["critic/explained_variance"]
        assert len(ev_vals) == len(steps)
        assert ev_vals[r3500_pos] == pytest.approx(0.15)
        assert ev_vals[r4095_pos] == pytest.approx(0.35)
        assert all(v is None for i, v in enumerate(ev_vals) if i not in (r3500_pos, r4095_pos))

    # Over-budget deterministic priority: budget=6 reserves endpoints (0, 99) + 4 rarest metrics first.
    metrics: dict[str, list[float | None]] = {
        "core/mean_floors": [10.0] * 100,
    }
    for k in range(8):
        col: list[float | None] = [None] * 100
        col[10 + k * 5] = float(k + 1)
        if k >= 4:
            # Make metrics 4..7 denser (2 points) than metrics 0..3 (1 point).
            col[11 + k * 5] = float(k + 10)
        metrics[f"sparse/m{k}"] = col
    idx = _downsample_round_indices(100, 6, metrics)
    assert len(idx) == 6
    assert idx == sorted(idx)
    assert idx[0] == 0 and idx[-1] == 99
    # Single-point metrics m0..m3 must win the 4 interior slots over 2-point metrics m4..m7.
    assert set(idx[1:-1]) == {10, 15, 20, 25}


def test_equal_weight_greedy_win_rate_survives_snapshot_and_rollback(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache

    events = tmp_path / "eval" / "events.jsonl"
    summary = {"type": "rloo_evaluation_summary", "round": 1, "greedy": True, "mean_win_rate": 0.625}
    _write_events(events, [
        {"type": "rloo_evaluation", "round": 1, "character": "Ironclad", "wins": 1, "verified_terminal_runs": 4},
        {"type": "rloo_evaluation", "round": 1, "character": "Silent", "wins": 4, "verified_terminal_runs": 4},
        summary,
        {"type": "rloo_evaluation", "round": 2, "character": "Ironclad", "wins": 1, "verified_terminal_runs": 4},
        {"type": "rloo_evaluation", "round": 2, "character": "Silent", "wins": 2, "verified_terminal_runs": 2},
        {**summary, "round": 2, "mean_win_rate": None},
        {**summary, "round": 3, "greedy": False},
    ])
    cache = RunCache(run_id="eval", path=events)
    assert cache.refresh()
    snapshot = cache.series_payload(max_points=None)
    assert snapshot["eval_metrics"]["eval/mean_win_rate"] == [0.625, None, None]
    assert snapshot["eval_metrics"]["eval/outcome_win_rate"] == [0.625, 0.5, None]
    assert cache.summary_payload(0)["latest_eval"]["mean_win_rate"] is None

    resumed = RunCache(run_id="eval", path=tmp_path / "resume" / "events.jsonl")
    _write_events(resumed.path, [{"type": "rloo_started", "completed_rounds": 1}])
    resumed.seed_from_snapshot(snapshot)
    assert resumed.refresh()
    assert resumed.summary_payload(0)["latest_eval"]["mean_win_rate"] == 0.625
    _write_events(resumed.path, [{**summary, "round": 2, "mean_win_rate": 0}], append=True)
    assert resumed.refresh()
    assert resumed.series_payload()["eval_metrics"]["eval/mean_win_rate"] == [0.625, 0]


def test_curriculum_keeps_frontier_win_rates_separate_and_retains_promotion_evidence(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache

    events = tmp_path / "course" / "events.jsonl"
    summary = {"type": "rloo_evaluation_summary", "round": 1, "greedy": True, "mean_win_rate": 0.25}
    result = {"type": "rloo_evaluation", "character": "Ironclad", "ascension": 1, "wins": 1, "verified_terminal_runs": 4}
    gate = {
        "character": "Ironclad", "ascension": 2, "next_ascension": 3, "attempts": 4, "wins": 3,
        "verified_terminal_runs": 4, "win_rate": 0.75, "promoted": True, "passed": True, "consecutive_passes": 2,
        "peak_eval_win_rate": 0.75, "in_backoff": False, "reasons": [],
    }
    _write_events(events, [
        {"type": "rloo_started", "curriculum": {"promotionWinRate": 0.55, "cooldownRounds": 32}},
        {**result, "round": 1}, summary,
        {**result, "type": "rloo_evaluation_restored", "round": 2, "panel": "curriculum", "ascension": 2, "wins": 3},
    ])
    cache = RunCache(run_id="course", path=events)
    assert cache.refresh()
    assert cache.summary_payload(0)["latest_eval"]["panel"] == "curriculum"
    _write_events(events, [
        {**summary, "panel": "curriculum", "round": 2, "mean_win_rate": 0.75},
        {"type": "rloo_curriculum", "round": 2, "characters": [gate]},
    ], append=True)
    assert cache.refresh()
    payload = cache.summary_payload(0)
    assert payload["latest_eval"]["mean_win_rate"] is None
    assert payload["latest_eval"]["curriculum_mean_win_rate"] == 0.75
    assert payload["latest_eval_by_char"]["铁甲战士"]["ascension"] == 2
    diag = payload["latest_eval_by_char"]["铁甲战士"]["curriculum"]
    assert diag["next_ascension"] == 3 and diag["promoted"]
    assert diag["peak_eval_win_rate"] == 0.75 and diag["in_backoff"] is False
    series = cache.series_payload()
    assert series["eval_metrics"]["eval/mean_win_rate"] == [0.25, None]
    assert series["eval_metrics"]["eval/curriculum_mean_win_rate"] == [None, 0.75]

    restored = RunCache(run_id="course", path=tmp_path / "resume" / "events.jsonl")
    _write_events(restored.path, [{"type": "rloo_started", "completed_rounds": 2}])
    restored.seed_from_snapshot(series)
    assert restored.refresh()
    assert restored.summary_payload(0)["latest_eval_by_char"] == payload["latest_eval_by_char"]
    assert restored.eval_metrics == series["eval_metrics"]
    _write_events(restored.path, [
        {**result, "round": 3, "panel": "curriculum", "ascension": 3, "verified_terminal_runs": 2},
        {**summary, "panel": "curriculum", "round": 3, "mean_win_rate": None},
        {"type": "rloo_curriculum", "round": 3, "characters": [{
            **gate, "ascension": 3, "next_ascension": 3, "wins": 1, "verified_terminal_runs": 2,
            "win_rate": None, "passed": False, "promoted": False, "reasons": ["incomplete_evaluation"],
        }]},
    ], append=True)
    assert restored.refresh()
    assert restored.summary_payload(0)["latest_eval_by_char"]["铁甲战士"]["curriculum"]["win_rate"] is None
    assert restored.eval_metrics["eval/curriculum_mean_win_rate"] == [None, 0.75, None]
    _write_events(restored.path, [{"type": "rloo_started", "completed_rounds": 1}], append=True)
    assert restored.refresh()
    assert restored.summary_payload(0)["latest_eval"]["mean_win_rate"] == 0.25
    assert "curriculum" not in restored.summary_payload(0)["latest_eval_by_char"]["铁甲战士"]


def test_run_cache_requires_explicit_rloo_completed_event_for_completion(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache

    events_path = tmp_path / "explicit-done" / "events.jsonl"
    # Reaching target round without rloo_completed (e.g. evaluation_error or interrupt) must NOT mark completed.
    _write_events(events_path, [
        {"type": "rloo_started", "completed_rounds": 0, "rounds": 128},
        _sample_round(128, floors=25.0),
        {"type": "rloo_checkpoint_saved", "round": 128, "reason": "evaluation_error"},
    ])
    cache = RunCache(run_id="explicit-done", path=events_path)
    assert cache.refresh()
    summary_after_error = cache.summary_payload(now=cache.mtime + 1000.0)
    assert summary_after_error["latest_round"] == 128
    assert summary_after_error["target_rounds"] == 128
    assert summary_after_error["completed"] is False
    assert summary_after_error["active"] is False

    # Explicit rloo_completed marks the run completed and inactive even within the active window.
    _write_events(events_path, [
        {"type": "rloo_completed", "round": 128, "target_rounds": 128, "policy_id": "sess:128"},
        {"type": "rloo_checkpoint_synced", "round": 128},
    ], append=True)
    assert cache.refresh()
    summary_done = cache.summary_payload(now=cache.mtime)
    assert summary_done["completed"] is True
    assert summary_done["completed_round"] == 128
    assert summary_done["active"] is False

    # Snapshot restore preserves completion until a resumed rloo_started clears it.
    snap = cache.series_payload(max_points=None)
    resumed_path = tmp_path / "explicit-done-resumed" / "events.jsonl"
    resumed_path.parent.mkdir(parents=True, exist_ok=True)
    resumed_path.write_text("", encoding="utf-8")
    restored = RunCache(run_id="explicit-done", path=resumed_path)
    restored.seed_from_snapshot(snap, summary_done)
    assert restored.summary_payload(now=0.0)["completed"] is True

    _write_events(resumed_path, [
        {"type": "rloo_started", "completed_rounds": 128, "rounds": 256},
        _sample_round(129, floors=26.0),
    ])
    assert restored.refresh()
    summary_resumed = restored.summary_payload(now=restored.mtime)
    assert summary_resumed["completed"] is False
    assert summary_resumed["completed_round"] is None
    assert summary_resumed["active"] is True


def test_run_cache_ingests_bootstrap_events_and_kpis(tmp_path: Path) -> None:
    from autospire.training.run_metrics import RunCache

    events_path = tmp_path / "bs-pretrain" / "events.jsonl"
    _write_events(events_path, [
        {
            "type": "bootstrap_started",
            "mode": "bootstrap",
            "epochs": 2,
            "shards": 4,
            "episodes": 64,
            "decisions": 8192,
            "datasets": ["v2-r8192-a0a9-2400", "v2-r8192-a0a9-9600"],
            "learning_rate": 0.0003,
            "combat_policy_share": 0.65,
            "model_configuration": {"width": 256, "heads": 4, "sceneLayers": "[A-H]", "critic": {"layers": 3}},
        },
        {
            "type": "bootstrap_epoch_committed",
            "epoch": 1,
            "round": 1,
            "optimizer_updates": 4,
            "committed_policy_decisions": 8192,
            "committed_policy_decisions_per_second": 4096.0,
            "commit_interval_seconds": 2.0,
            "elapsed_seconds": 2.5,
            "bootstrap_policy_kl": 0.42,
            "bootstrap_combat_policy_kl": 0.45,
            "bootstrap_between_combat_policy_kl": 0.36,
            "learning_rate": 0.0003,
            "summary": {
                "bootstrap_policy_kl": 0.42,
                "bootstrap_combat_policy_kl": 0.45,
                "bootstrap_between_combat_policy_kl": 0.36,
                "learning_rate": 0.0003,
                "actor_gradient_norm": 1.1,
                "replay_seconds": 0.8,
                "update_seconds": 1.2,
            },
        },
        {
            "type": "bootstrap_epoch_committed",
            "epoch": 2,
            "round": 2,
            "optimizer_updates": 8,
            "committed_policy_decisions": 8192,
            "committed_policy_decisions_per_second": 4500.0,
            "commit_interval_seconds": 1.8,
            "elapsed_seconds": 4.3,
            "bootstrap_policy_kl": 0.18,
            "bootstrap_combat_policy_kl": 0.20,
            "bootstrap_between_combat_policy_kl": 0.14,
            "learning_rate": 0.00015,
            "summary": {
                "bootstrap_policy_kl": 0.18,
                "bootstrap_combat_policy_kl": 0.20,
                "bootstrap_between_combat_policy_kl": 0.14,
                "learning_rate": 0.00015,
                "actor_gradient_norm": 0.8,
                "replay_seconds": 0.7,
                "update_seconds": 1.1,
            },
        },
        {
            "type": "bootstrap_completed",
            "epoch": 2,
            "round": 2,
            "bootstrap_policy_kl": 0.18,
            "learning_rate": 0.00015,
        },
    ])

    cache = RunCache(run_id="bs-pretrain", path=events_path)
    assert cache.refresh()
    summary = cache.summary_payload(now=cache.mtime)
    assert summary["target_rounds"] == 2
    assert summary["latest_round"] == 2
    assert summary["completed"] is True
    assert summary["completed_round"] == 2
    assert summary["kpi"]["bootstrap_policy_kl"] == pytest.approx(0.18)
    assert summary["config"]["model_spec"] == "L8·D256·H4"
    assert summary["config"]["datasets"] == ["v2-r8192-a0a9-2400", "v2-r8192-a0a9-9600"]

    series = cache.series_payload(max_points=None)
    assert series["round_steps"] == [1, 2]
    rm = series["round_metrics"]
    assert not any("critic" in key for key in rm)
    assert rm["bootstrap/policy_kl"] == [pytest.approx(0.42), pytest.approx(0.18)]
    assert rm["bootstrap/combat_policy_kl"] == [pytest.approx(0.45), pytest.approx(0.20)]
    assert rm["bootstrap/between_combat_policy_kl"] == [pytest.approx(0.36), pytest.approx(0.14)]
    assert rm["opt/learning_rate"] == [pytest.approx(0.0003), pytest.approx(0.00015)]
    assert rm["sys/replay_seconds"] == [pytest.approx(0.8), pytest.approx(0.7)]


def test_interesting_event_markers_deduped_and_model_preview_round_selection(tmp_path: Path) -> None:
    from autospire.training import DASHBOARD_EVENT_TYPES
    from autospire.training.dashboard_publish import load_or_render_model_graph_bytes, resolve_model_preview_inputs
    from autospire.training.run_metrics import _INTERESTING_EVENT_MARKERS

    assert len(_INTERESTING_EVENT_MARKERS) == len(set(_INTERESTING_EVENT_MARKERS))
    assert set(_INTERESTING_EVENT_MARKERS) == {f'"{kind}"'.encode() for kind in DASHBOARD_EVENT_TYPES}

    run_dir = tmp_path / "run-preview"
    model_cfg = {"width": 16, "heads": 2, "sceneLayers": "A", "precision": "float32", "critic": {"layers": 1}}

    # Falls back to config vocabulary dimensions when checkpoints dir does not exist.
    resolved = resolve_model_preview_inputs(run_dir, model_cfg, {"vocabulary_size": 32, "critic_move_count": 7})
    assert resolved == (model_cfg, (32, 7))

    # Uses highest valid round-N checkpoint manifest and skips corrupt newer round-N manifest.
    ckpt_dir = run_dir / "checkpoints"
    (ckpt_dir / "round-2").mkdir(parents=True)
    (ckpt_dir / "round-2" / "checkpoint.json").write_text(
        json.dumps({"vocabulary": {"tableSize": 100, "criticMoveCount": 12}}), encoding="utf-8",
    )
    (ckpt_dir / "round-10").mkdir(parents=True)
    (ckpt_dir / "round-10" / "checkpoint.json").write_text("{corrupt", encoding="utf-8")
    assert resolve_model_preview_inputs(run_dir, model_cfg, {}) == (model_cfg, (100, 12))

    # Renders model graph when model-graph.json is absent, and prefers model-graph.json when present.
    rendered = load_or_render_model_graph_bytes(run_dir, "run-preview", model_cfg, {})
    assert rendered is not None
    doc = json.loads(rendered)
    assert doc["format"] == "autospire-architecture-v1"
    assert doc["description"] == "run-preview (training)"
    assert {"name": "Entity vocabulary rows", "value": "100"} in doc["metadata"]

    (run_dir / "model-graph.json").write_bytes(b'{"precomputed":true}')
    assert load_or_render_model_graph_bytes(run_dir, "run-preview", model_cfg, {}) == b'{"precomputed":true}'

