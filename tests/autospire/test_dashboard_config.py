"""Unit tests for `configs/dashboard.json` rules, metric schema contracts, and preview helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.training.run_metrics import DASHBOARD_CONFIG_PATH, RunCache, RunStore


def _write_events(path: Path, events: list[dict[str, object]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for ev in events:
            stream.write(json.dumps(ev, ensure_ascii=False) + "\n")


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

    cfg = json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
    chart_keys = {c.get("key") for c in cfg["charts"]}
    assert "opt/approx_kl" in chart_keys
    assert "opt/clip_fraction" in chart_keys
    assert "sys/utilization.cpu" in chart_keys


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


def test_dashboard_imports_without_ruamel() -> None:
    code = (
        "import sys; sys.modules['ruamel'] = None; sys.modules['ruamel.yaml'] = None; "
        "import autospire.training.run_metrics as m; "
        "assert hasattr(m, 'RunStore'); "
        "scale = m._extract_model_scale({'width': 256, 'sceneLayers': 'AB'}); "
        "assert scale['model_width'] == 256 and scale['model_layers'] == 2"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_task005_run_metrics_and_dashboard_edge_cases(tmp_path: Path) -> None:
    from autospire.storage import StorageError
    from autospire.training.dashboard_publish import DashboardPublisher

    # 1. _ingest_started sanitizes NaN/Inf and series_payload guards sparse round_metrics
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

    # 3. DashboardPublisher.close() fallback catches StorageError when thread was never started
    class _FailingBackend:
        def target(self, rel: str) -> str:
            return f"s3://bucket/{rel}"

        def read_bytes_optional(self, _key: str) -> bytes | None:
            return None

        def upload_json(self, _data: object, _key: str, *, gzip_compress: bool = False) -> None:
            raise StorageError("transient upload failure")

    pub = DashboardPublisher(_FailingBackend(), "E1", "r1", events.parent, seed_existing=False)  # ty: ignore[invalid-argument-type]
    pub.close()  # must not raise


def test_training_separates_native_progress_from_victory_return(tmp_path: Path) -> None:
    from autospire.engine import EffectiveStart
    from autospire.rollouts.qualification import GroupPlan, SlotReport
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.rollouts.trajectory import ArchiveOutcome, NativeMilestones
    from autospire.training.online_outcomes import _round_objectives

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
        emit=emitted.append, emit_groups=True,  # type: ignore[arg-type]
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
    rl_events = tmp_path / "rl-run" / "events.jsonl"
    start = {
        "type": "rloo_started", "rounds": 4096,
        "target_kl": 0.02, "rollout_ascensions": {"Ironclad": 9, "Regent": 10},
    }
    _write_events(rl_events, [
        {
            **start, "mode": "train", "completed_rounds": 0,
            "init_from": "s3://autospire/experiments/bootstrap-seed/checkpoints/round-192",
            "model_configuration": {
                "width": 384, "heads": 6, "sceneLayers": "[A-L]",
                "characterExperts": {"layers": "[A-D]", "sharedWidth": 640, "expertWidth": 512},
                "critic": {"layers": 4},
            },
        },
        {"type": "rloo_round_committed", "round": 1, "summary": {
            "actor_steps_performed": 0, "optimizer_steps_performed": 4, "kl_early_stop": False,
            "critic_brier_score": 0.25, "critic_combat_brier_score": 0.24, "critic_between_combat_brier_score": 0.26,
            "critic_value_loss": 0.70, "critic_win_loss": 0.45, "critic_hp_loss": 0.08,
            "effective_gamma": 1.0, "effective_gae_lambda": 0.99,
        }},
        {**start, "mode": "resume", "completed_rounds": 1, "target_kl": 0.015,
         "rollout_ascensions": {"Ironclad": 10, "Regent": 10}},
        {"type": "rloo_round_committed", "round": 2, "summary": {
            "actor_steps_performed": 2, "optimizer_steps_performed": 2, "kl_early_stop": True,
            "critic_brier_score": 0.22, "critic_combat_brier_score": 0.21, "critic_between_combat_brier_score": 0.23,
            "critic_value_loss": 0.62, "critic_win_loss": 0.38, "critic_hp_loss": 0.06,
            "effective_gamma": 1.0, "effective_gae_lambda": 0.99,
        }},
    ])
    cache = RunCache(run_id="rl-run", path=rl_events)
    assert cache.refresh()
    config = cache.summary_payload(now=0.0)["config"]
    assert config["model_spec"] == "L12·D384·H6"
    assert config["model_moe_layers"] == config["model_critic_layers"] == 4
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
        "critic/win_loss", "critic/hp_loss",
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
        "gamma", "gae_lambda", "ema_decay", "rewards", "rollout_ascensions", "init_from",
        "ppo_clip_eps", "forcePromotionWinRate", "cooldownRounds", "train_critic",
    ):
        assert key in cfg["config_labels"]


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


def test_dashboard_registers_and_ingests_ytree_fork_diagnostics(tmp_path: Path) -> None:
    events_path = tmp_path / "ytree-run" / "events.jsonl"
    _write_events(events_path, [
        {
            "type": "rloo_started",
            "rounds": 16,
            "async_pipeline_lag": 3,
            "forking": {
                "enabled": True,
                "maxBranches": 3,
                "maxForkBudgetFraction": 0.25,
                "maxFamilyLagRounds": 4,
            },
        },
        {
            "type": "rloo_round_committed",
            "round": 1,
            "committed_policy_decisions": 512,
            "summary": {
                "valid_runs": 8,
                "wins": 2,
                "fork_steps": 6,
                "fork_trigger_rate": 0.15,
                "fork_mean_k": 2.5,
                "fork_family_fallback_rate": 0.125,
                "fork_intra_family_epoch_span": 0.5,
                "fork_prefix_replay_cpu_ms": 3.2,
                "fork_macro_critic_pair_accuracy": 0.75,
                "fork_macro_critic_mae": 0.42,
                "fork_fallback_breakdown": {"paired": 7, "fallback": 1, "by_reason": {"timeout": 1}},
            },
        },
    ])
    cache = RunCache(run_id="ytree-run", path=events_path)
    assert cache.refresh()
    metrics = cache.series_payload(max_points=None)["round_metrics"]
    assert metrics["signal/fork_steps"] == [pytest.approx(6.0)]
    assert metrics["signal/fork_trigger_rate"] == [pytest.approx(0.15)]
    assert metrics["signal/fork_mean_k"] == [pytest.approx(2.5)]
    assert metrics["signal/fork_family_fallback_rate"] == [pytest.approx(0.125)]
    assert metrics["signal/fork_intra_family_epoch_span"] == [pytest.approx(0.5)]
    assert metrics["sys/fork_prefix_replay_cpu_ms"] == [pytest.approx(3.2)]
    assert metrics["critic/fork_macro_critic_pair_accuracy"] == [pytest.approx(0.75)]
    assert metrics["critic/fork_macro_critic_mae"] == [pytest.approx(0.42)]
    assert "extra/fork_fallback_breakdown" not in metrics

    cfg = json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))
    charts_by_key = {c["key"]: c for c in cfg["charts"] if "key" in c}
    for key in (
        "signal/fork_steps",
        "signal/fork_trigger_rate",
        "signal/fork_mean_k",
        "signal/fork_family_fallback_rate",
        "signal/fork_intra_family_epoch_span",
        "sys/fork_prefix_replay_cpu_ms",
        "critic/fork_macro_critic_pair_accuracy",
        "critic/fork_macro_critic_mae",
    ):
        assert key in charts_by_key
    for label_key in (
        "forking",
        "maxBranches",
        "minActionProb",
        "maxTop1Prob",
        "minEntropy",
        "maxForkBudgetFraction",
        "maxFamilyLagRounds",
    ):
        assert label_key in cfg["config_labels"]
