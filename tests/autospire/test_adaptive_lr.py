"""Tests for dual-loop adaptive learning rate controller and entropy floor coupling."""

from __future__ import annotations

from math import isclose

import pytest

from autospire.config import AdaptiveEntropyConfig, AdaptiveLrConfig
from autospire.json_types import JSONObject
from autospire.training.adaptive_entropy import AdaptiveEntropyState
from autospire.training.adaptive_lr import AdaptiveLrState


def test_adaptive_lr_config_defaults_and_json_round_trip() -> None:
    cfg = AdaptiveLrConfig()
    assert cfg.enabled is True
    assert cfg.desired_kl == 0.004
    assert cfg.kl_low_ratio == 0.5
    assert cfg.kl_high_ratio == 2.0
    assert cfg.scale_up == 1.05
    assert cfg.scale_down == 0.90
    assert cfg.min_lr_ratio == 0.15
    assert cfg.max_lr_ratio == 2.0
    assert cfg.plateau_patience == 3
    assert cfg.plateau_min_delta == 0.005
    assert cfg.plateau_lr_decay == 0.70
    assert cfg.plateau_kl_decay == 0.75
    assert cfg.kl_ema_decay == 0.80

    assert AdaptiveLrConfig.from_json({}) == cfg
    assert AdaptiveLrConfig.from_json(cfg.to_json()) == cfg

    custom = AdaptiveLrConfig(
        enabled=False,
        desired_kl=0.006,
        kl_low_ratio=0.4,
        kl_high_ratio=2.5,
        scale_up=1.1,
        scale_down=0.85,
        min_lr_ratio=0.1,
        max_lr_ratio=1.5,
        plateau_patience=3,
        plateau_min_delta=0.01,
        plateau_lr_decay=0.6,
        plateau_kl_decay=0.8,
        kl_ema_decay=0.75,
    )
    assert AdaptiveLrConfig.from_json(custom.to_json()) == custom


@pytest.mark.parametrize("payload", [
    {"desiredKl": 0.0},
    {"klLowRatio": 0.0},
    {"klLowRatio": 2.0, "klHighRatio": 2.0},
    {"scaleUp": 1.0},
    {"scaleDown": 1.0},
    {"scaleDown": 0.0},
    {"minLrRatio": 0.0},
    {"minLrRatio": 1.1},
    {"maxLrRatio": 0.9},
    {"plateauPatience": 0},
    {"plateauMinDelta": -0.001},
    {"plateauLrDecay": 1.0},
    {"plateauKlDecay": 0.0},
    {"klEmaDecay": 1.0},
    {"klEmaDecay": -0.1},
    {"enabled": "yes"},
])
def test_adaptive_lr_config_rejects_invalid_values(payload: JSONObject) -> None:
    with pytest.raises(ValueError):
        AdaptiveLrConfig.from_json(payload)


def test_adaptive_lr_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="Unknown adaptiveLr"):
        AdaptiveLrConfig.from_json({"unknownKnob": 1.0})


def test_inner_loop_tracks_kl_ema_and_adjusts_lr_scale() -> None:
    cfg = AdaptiveLrConfig()
    state = AdaptiveLrState.initial(cfg)
    assert state.lr_scale == 1.0
    assert state.lr_cap == 1.0
    assert state.desired_kl == 0.004
    assert state.kl_ema is None
    assert state.cooldown_progress == 0.0

    # None observation is a no-op.
    assert state.observe_round(None) == state

    # First observation inside tolerance band [0.002, 0.008] initializes EMA and keeps lr_scale=1.0.
    s1 = state.observe_round(0.004)
    assert s1.kl_ema == pytest.approx(0.004)
    assert s1.lr_scale == 1.0

    # High KL spikes EMA above 2.0 * desired_kl (0.008) -> scales down by 0.90.
    s2 = s1.observe_round(0.05)
    expected_ema = 0.80 * 0.004 + 0.20 * 0.05
    assert s2.kl_ema == pytest.approx(expected_ema)
    assert expected_ema > 0.008
    assert s2.lr_scale == pytest.approx(0.90)

    # Sustained high KL floors at min_lr_ratio (0.15).
    s = s2
    for _ in range(50):
        s = s.observe_round(0.05)
    assert s.lr_scale == pytest.approx(cfg.min_lr_ratio)

    # Low KL recovers lr_scale by *1.05 up to lr_cap (never exceeding lr_cap).
    low_start = AdaptiveLrState(config=cfg, lr_scale=0.5, lr_cap=0.7, desired_kl=0.004, kl_ema=0.0005)
    s_up = low_start.observe_round(0.0005)
    assert s_up.lr_scale == pytest.approx(0.5 * 1.05)
    for _ in range(50):
        s_up = s_up.observe_round(0.0001)
    assert s_up.lr_scale == pytest.approx(0.7)

    with pytest.raises(ValueError, match="approx_kl"):
        state.observe_round(float("nan"))


def test_outer_loop_plateau_cooldown_and_promotion_reset() -> None:
    cfg = AdaptiveLrConfig(plateau_patience=3, plateau_min_delta=0.01)
    state = AdaptiveLrState.initial(cfg)

    # None eval score without promotion is a no-op.
    assert state.observe_evaluation(None) == state

    # Initial score sets baseline.
    s = state.observe_evaluation(0.30)
    assert s.best_eval_score == pytest.approx(0.30)
    assert s.plateau_evals == 0
    assert s.cooldown_count == 0

    # Improvement >= plateau_min_delta updates best and resets plateau counter.
    s = s.observe_evaluation(0.305)  # +0.005 < 0.01 -> plateau_evals = 1
    assert s.plateau_evals == 1
    s = s.observe_evaluation(0.315)  # +0.015 >= 0.01 -> new best, plateau_evals = 0
    assert s.best_eval_score == pytest.approx(0.315)
    assert s.plateau_evals == 0

    # Three consecutive stalled evals trigger cooldown.
    s = s.observe_evaluation(0.316)
    assert s.plateau_evals == 1 and s.cooldown_count == 0
    s = s.observe_evaluation(0.310)
    assert s.plateau_evals == 2 and s.cooldown_count == 0
    s = s.observe_evaluation(0.320)  # +0.005 < 0.01 -> hits patience=3 -> cooldown!
    assert s.cooldown_count == 1
    assert s.plateau_evals == 0
    assert s.lr_cap == pytest.approx(0.70)
    assert s.lr_scale == pytest.approx(0.70)
    assert s.desired_kl == pytest.approx(0.004 * 0.75)
    assert s.cooldown_progress == pytest.approx((1.0 - 0.70) / (1.0 - 0.15))

    # Curriculum promotion resets best_eval_score and plateau_evals without resetting lr_cap or triggering cooldown.
    s_mid = s.observe_evaluation(0.310)
    assert s_mid.plateau_evals == 1
    s_prom = s_mid.observe_evaluation(0.50, promoted=True)
    assert s_prom.best_eval_score is None
    assert s_prom.plateau_evals == 0
    assert s_prom.lr_cap == pytest.approx(0.70)
    assert s_prom.desired_kl == pytest.approx(0.004 * 0.75)
    assert s_prom.cooldown_count == 1

    # Repeated cooldowns floor lr_cap at min_lr_ratio and cooldown_progress reaches 1.0.
    s = s_prom.observe_evaluation(0.10)
    for _ in range(30):
        s = s.observe_evaluation(0.10)
    assert s.lr_cap == pytest.approx(cfg.min_lr_ratio)
    assert s.lr_scale == pytest.approx(cfg.min_lr_ratio)
    assert s.desired_kl == pytest.approx(cfg.desired_kl * cfg.min_lr_ratio)
    assert s.cooldown_progress == pytest.approx(1.0)


def test_disabled_adaptive_lr_is_noop() -> None:
    cfg = AdaptiveLrConfig(enabled=False)
    state = AdaptiveLrState.initial(cfg)
    assert state.observe_round(0.1) == state
    assert state.observe_evaluation(0.2) == state
    assert state.observe_evaluation(0.5, promoted=True) == state


def test_adaptive_lr_couples_with_adaptive_entropy_targets() -> None:
    lr_cfg = AdaptiveLrConfig(plateau_patience=1)
    lr_state = AdaptiveLrState.initial(lr_cfg)
    ent_cfg = AdaptiveEntropyConfig(
        combat_target=0.40,
        between_combat_target=0.35,
        combat_target_min=0.22,
        between_combat_target_min=0.20,
    )
    assert ent_cfg.effective_targets(lr_state.cooldown_progress) == pytest.approx((0.40, 0.35))

    # Trigger one cooldown: lr_cap = 0.70.
    lr_state = lr_state.observe_evaluation(0.40).observe_evaluation(0.40)
    progress = lr_state.cooldown_progress
    assert isclose(progress, 0.30 / 0.85, rel_tol=1e-12)
    combat_t, between_t = ent_cfg.effective_targets(progress)
    assert 0.22 < combat_t < 0.40
    assert 0.20 < between_t < 0.35

    # At an entropy right between 0.22 and 0.40 (e.g., 0.31), full exploration pushes alpha UP,
    # whereas fully cooled-down state pushes alpha DOWN.
    ent_state = AdaptiveEntropyState.initial(ent_cfg, combat_alpha=0.005, between_combat_alpha=0.01)
    early_updated = ent_state.update(0.31, 0.27, cooldown_progress=0.0)
    assert early_updated.combat_alpha > ent_state.combat_alpha
    assert early_updated.between_combat_alpha > ent_state.between_combat_alpha

    # Cool all the way down to min_lr_ratio.
    for _ in range(10):
        lr_state = lr_state.observe_evaluation(0.40)
    assert lr_state.cooldown_progress == pytest.approx(1.0)
    late_updated = ent_state.update(0.31, 0.27, cooldown_progress=lr_state.cooldown_progress)
    assert late_updated.combat_alpha < ent_state.combat_alpha
    assert late_updated.between_combat_alpha < ent_state.between_combat_alpha


def test_adaptive_lr_state_json_round_trip_and_validation() -> None:
    cfg = AdaptiveLrConfig(plateau_patience=2)
    state = (
        AdaptiveLrState.initial(cfg)
        .observe_round(0.01)
        .observe_evaluation(0.40)
        .observe_evaluation(0.40)
        .observe_evaluation(0.40)
    )
    payload = state.to_json()
    assert AdaptiveLrState.from_json(cfg, payload) == state

    # Clamps cleanly if config bounds tighten on resume.
    tight_cfg = AdaptiveLrConfig(min_lr_ratio=0.5, desired_kl=0.008)
    clamped = AdaptiveLrState.from_json(tight_cfg, {**payload, "lrScale": 0.1, "lrCap": 0.2, "desiredKl": 0.001})
    assert clamped.lr_cap == pytest.approx(0.5)
    assert clamped.lr_scale == pytest.approx(0.5)
    assert clamped.desired_kl == pytest.approx(0.008 * 0.5)

    with pytest.raises(ValueError, match="Unknown"):
        AdaptiveLrState.from_json(cfg, {**payload, "extra": 1})
    with pytest.raises(ValueError, match="Missing"):
        AdaptiveLrState.from_json(cfg, {k: v for k, v in payload.items() if k != "lrCap"})
    with pytest.raises(ValueError, match="lrScale"):
        AdaptiveLrState.from_json(cfg, {**payload, "lrScale": 0.0})
    with pytest.raises(ValueError, match="plateauEvals"):
        AdaptiveLrState.from_json(cfg, {**payload, "plateauEvals": -1})


def test_plateau_tie_does_not_reset_patience_even_when_min_delta_is_zero() -> None:
    cfg = AdaptiveLrConfig(plateau_patience=1, plateau_min_delta=0.0, plateau_lr_decay=0.5)
    s0 = AdaptiveLrState.initial(cfg)
    s1 = s0.observe_evaluation(0.50)
    assert s1.best_eval_score == pytest.approx(0.50)
    assert s1.plateau_evals == 0
    assert s1.cooldown_count == 0

    # Equal score (delta == 0 <= min_delta == 0) is a plateau, NOT an improvement, so patience=1 cools down.
    s2 = s1.observe_evaluation(0.50)
    assert s2.cooldown_count == 1
    assert s2.lr_cap == pytest.approx(0.5)

    # Exact delta == plateau_min_delta (> 0) also does not count as strict improvement.
    cfg_pos = AdaptiveLrConfig(plateau_patience=2, plateau_min_delta=0.01)
    p1 = AdaptiveLrState.initial(cfg_pos).observe_evaluation(0.40)
    p2 = p1.observe_evaluation(0.41)  # delta == 0.01 <= 0.01 -> plateau
    assert p2.plateau_evals == 1
    assert p2.best_eval_score == pytest.approx(0.40)
    p3 = p2.observe_evaluation(0.4101)  # delta > 0.01 -> improvement resets patience
    assert p3.plateau_evals == 0
    assert p3.best_eval_score == pytest.approx(0.4101)


def test_resume_desired_kl_override_applies_when_uncooled_and_clamps_when_cooled() -> None:
    base_cfg = AdaptiveLrConfig(desired_kl=0.004, plateau_patience=1, plateau_kl_decay=0.75, min_lr_ratio=0.15)
    uncooled = AdaptiveLrState.initial(base_cfg).observe_round(0.004)
    assert uncooled.cooldown_count == 0
    uncooled_payload = uncooled.to_json()

    # Uncooled resume with user-edited desiredKl (0.004 -> 0.008 or 0.002) adopts the configured desiredKl.
    raised_cfg = AdaptiveLrConfig(desired_kl=0.008, plateau_patience=1, plateau_kl_decay=0.75, min_lr_ratio=0.15)
    restored_raised = AdaptiveLrState.from_json(raised_cfg, uncooled_payload)
    assert restored_raised.desired_kl == pytest.approx(0.008)
    lowered_cfg = AdaptiveLrConfig(desired_kl=0.002, plateau_patience=1, plateau_kl_decay=0.75, min_lr_ratio=0.15)
    restored_lowered = AdaptiveLrState.from_json(lowered_cfg, uncooled_payload)
    assert restored_lowered.desired_kl == pytest.approx(0.002)

    # Cooled state retains its decayed desiredKl within [config.desired_kl * min_lr_ratio, config.desired_kl].
    cooled = uncooled.observe_evaluation(0.50).observe_evaluation(0.50)
    assert cooled.cooldown_count == 1
    assert cooled.desired_kl == pytest.approx(0.003)
    restored_cooled = AdaptiveLrState.from_json(base_cfg, cooled.to_json())
    assert restored_cooled.desired_kl == pytest.approx(0.003)
    # If config lowers desiredKl below the saved cooled value, cap at the new config desiredKl.
    restored_capped = AdaptiveLrState.from_json(lowered_cfg, cooled.to_json())
    assert restored_capped.desired_kl == pytest.approx(0.002)


def test_cooldown_resets_best_eval_score_so_recovery_is_not_penalized_by_old_peak() -> None:
    cfg = AdaptiveLrConfig(plateau_patience=2, plateau_min_delta=0.005, plateau_lr_decay=0.70)
    s = AdaptiveLrState.initial(cfg)
    # Reach peak 0.43, then dip to 0.34 -> cooldown #1 triggers and resets baseline to 0.34.
    s = s.observe_evaluation(0.43)
    s = s.observe_evaluation(0.36)
    s = s.observe_evaluation(0.34)
    assert s.cooldown_count == 1
    assert s.lr_cap == pytest.approx(0.70)
    assert s.best_eval_score == pytest.approx(0.34)
    assert s.plateau_evals == 0

    # Sustained recovery (0.38 -> 0.40 -> 0.42) stays below old 0.43 peak yet must NOT trigger cooldown #2.
    for score in (0.38, 0.40, 0.42):
        s = s.observe_evaluation(score)
        assert s.cooldown_count == 1
        assert s.plateau_evals == 0
        assert s.best_eval_score == pytest.approx(score)

    # Genuine plateau at the new regime still triggers cooldown #2.
    s = s.observe_evaluation(0.421)
    s = s.observe_evaluation(0.419)
    assert s.cooldown_count == 2
    assert s.lr_cap == pytest.approx(0.49)
    assert s.best_eval_score == pytest.approx(0.419)
