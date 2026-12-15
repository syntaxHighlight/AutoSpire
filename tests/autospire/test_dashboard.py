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


def _sample_round(step: int, *, floors: float = 12.0, boss: int = 2, wins: int = 0) -> dict[str, object]:
    return {
        "type": "rloo_round_committed",
        "round": step,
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
            "mean_progress": 0.4,
            "policy_loss": -0.05,
            "difference_loss": 0.03,
            "gradient_norm": 1.2,
            "critic_value_loss": 0.02,
            "critic_combat_value_loss": 0.018,
            "critic_between_combat_value_loss": 0.022,
            "critic_explained_variance": 0.35,
            "combat_entropy": 0.72,
            "between_combat_entropy": 0.58,
            "combat_mean_prob": 0.61,
            "between_combat_mean_prob": 0.68,
            "ppo_clip_fraction": 0.04,
            "approx_kl": 0.003,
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
                    "valid_runs": 8, "wins": wins, "act1_boss_wins": boss, "mean_floors_reached": floors + 2,
                },
                {
                    "character": "CHARACTER.IRONCLAD", "ascension": 1,
                    "valid_runs": 4, "wins": 0, "act1_boss_wins": 0, "mean_floors_reached": floors - 4,
                },
                {
                    "character": "CHARACTER.DEFECT", "ascension": 0,
                    "valid_runs": 4, "wins": 0, "act1_boss_wins": 1, "mean_floors_reached": floors + 4,
                },
            ],
        },
    }


def test_run_store_reads_incrementally_and_aggregates_per_character(tmp_path: Path) -> None:
    events_path = tmp_path / "exp-a" / "events.jsonl"
    _write_events(events_path, [
        {"type": "rloo_started", "rounds": 100, "optimizer": "muon", "learning_rate": 0.0003, "rollout_concurrency": 28},
        {"type": "rloo_group", "round": 1, "ignored": True},
        _sample_round(1, floors=10.0, boss=4, wins=0),
        {
            "type": "rloo_evaluation", "round": 1, "character": "Ironclad", "ascension": 0,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 0, "act1_boss_wins": 8,
            "mean_floors_reached": 16.0, "max_floors_reached": 30, "mean_remaining_progress": 0.5,
        },
        {
            "type": "rloo_evaluation", "round": 1, "character": "Defect", "ascension": 1,
            "verified_terminal_runs": 32, "known_scores": 32, "wins": 2, "act1_boss_wins": 16,
            "mean_floors_reached": 24.0, "max_floors_reached": 50, "mean_remaining_progress": 0.3,
        },
    ])

    store = RunStore(tmp_path)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["id"] == "exp-a"
    assert runs[0]["latest_round"] == 1
    assert runs[0]["target_rounds"] == 100
    assert runs[0]["latest_eval_by_char"]["铁甲战士"]["mean_floors"] == pytest.approx(16.0)
    assert runs[0]["latest_eval_by_char"]["故障机器人"]["ascension"] == 1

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
    assert series["round_metrics"]["opt/ppo_clip_fraction"] == [0.04, 0.04]
    assert series["round_metrics"]["opt/approx_kl"] == [0.003, 0.003]
    # Weighted Ironclad rollout across A0 (8 runs @ 12.0) and A1 (4 runs @ 6.0) -> 10.0
    assert series["train_chars"]["floors"]["铁甲战士"][0] == pytest.approx(10.0)
    assert series["train_chars"]["floors"]["故障机器人"][0] == pytest.approx(14.0)
    # Weighted eval aggregate across Ironclad (16.0) and Defect (24.0) -> 20.0
    assert series["eval_steps"] == [1]
    assert series["eval_metrics"]["eval/mean_floors"] == [pytest.approx(20.0)]
    assert series["eval_metrics"]["eval/win_rate"] == [pytest.approx(2 / 64)]
    assert series["eval_metrics"]["eval/act1_boss_win_rate"] == [pytest.approx(24 / 64)]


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
    assert "AutoSpire 面板" in body.decode("utf-8")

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
