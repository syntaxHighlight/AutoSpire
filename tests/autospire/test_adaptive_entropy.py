"""Tests for per-phase SAC-style adaptive target-entropy dual controller."""

from __future__ import annotations

from math import exp, isclose, log

import pytest

from autospire.training.adaptive_entropy import (
    BETWEEN_COMBAT_ALPHA_MAX,
    BETWEEN_COMBAT_ALPHA_MIN,
    COMBAT_ALPHA_MAX,
    COMBAT_ALPHA_MIN,
    DEFAULT_BETWEEN_COMBAT_ALPHA_INIT,
    DEFAULT_COMBAT_ALPHA_INIT,
    DEFAULT_DUAL_LR,
    AdaptiveEntropyConfig,
    AdaptiveEntropyState,
)


def test_config_defaults_and_json_round_trip() -> None:
    default = AdaptiveEntropyConfig()
    assert default.combat_target == 0.40
    assert default.combat_target_min == 0.22
    assert default.between_combat_target == 0.35
    assert default.between_combat_target_min == 0.20

    assert AdaptiveEntropyConfig.from_json({}) == default
    assert AdaptiveEntropyConfig.from_json(default.to_json()) == default
    assert default.to_json() == {
        "combatTarget": [0.40, 0.22],
        "betweenCombatTarget": [0.35, 0.20],
    }

    # Single-float YAML format remains supported as a fixed target floor.
    fixed = AdaptiveEntropyConfig.from_json({"combatTarget": 0.42, "betweenCombatTarget": 0.35})
    assert fixed == AdaptiveEntropyConfig(
        combat_target=0.42,
        between_combat_target=0.35,
        combat_target_min=None,
        between_combat_target_min=None,
    )
    assert fixed.to_json() == {"combatTarget": 0.42, "betweenCombatTarget": 0.35}
    assert AdaptiveEntropyConfig.from_json(fixed.to_json()) == fixed

    custom = AdaptiveEntropyConfig(
        combat_target=0.5,
        between_combat_target=0.4,
        combat_target_min=0.25,
        between_combat_target_min=0.18,
    )
    payload = custom.to_json()
    assert payload == {
        "combatTarget": [0.5, 0.25],
        "betweenCombatTarget": [0.4, 0.18],
    }
    assert AdaptiveEntropyConfig.from_json(payload) == custom


def test_effective_targets_linearly_interpolates_with_cooldown_progress() -> None:
    cfg = AdaptiveEntropyConfig()
    assert cfg.effective_targets(0.0) == pytest.approx((0.40, 0.35))
    assert cfg.effective_targets(0.5) == pytest.approx((0.31, 0.275))
    assert cfg.effective_targets(1.0) == pytest.approx((0.22, 0.20))
    # Clamps progress outside [0, 1].
    assert cfg.effective_targets(-0.5) == pytest.approx((0.40, 0.35))
    assert cfg.effective_targets(1.5) == pytest.approx((0.22, 0.20))

    fixed = AdaptiveEntropyConfig.from_json({"combatTarget": 0.42, "betweenCombatTarget": 0.35})
    assert fixed.effective_targets(0.0) == pytest.approx((0.42, 0.35))
    assert fixed.effective_targets(1.0) == pytest.approx((0.42, 0.35))

    with pytest.raises(ValueError, match="cooldown_progress"):
        cfg.effective_targets(float("nan"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"combat_target": 0.0},
        {"combat_target": 1.0},
        {"between_combat_target": -0.1},
        {"between_combat_target": float("nan")},
        {"combat_target": 0.40, "combat_target_min": 0.0},
        {"combat_target": 0.40, "combat_target_min": 0.45},
        {"between_combat_target": 0.35, "between_combat_target_min": 0.40},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        AdaptiveEntropyConfig(**kwargs)


def test_config_from_json_rejects_malformed_ranges() -> None:
    with pytest.raises(ValueError, match="combatTarget"):
        AdaptiveEntropyConfig.from_json({"combatTarget": [0.40]})
    with pytest.raises(ValueError, match="combat_target_min"):
        AdaptiveEntropyConfig.from_json({"combatTarget": [0.20, 0.40]})
    with pytest.raises(ValueError, match="betweenCombatTarget"):
        AdaptiveEntropyConfig.from_json({"betweenCombatTarget": [0.35, True]})


@pytest.mark.parametrize(
    "old_key",
    ["unknownKey", "dualLr", "combatMin", "combatMax", "betweenCombatMin", "betweenCombatMax"],
)
def test_config_from_json_rejects_unknown_and_removed_keys(old_key: str) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        AdaptiveEntropyConfig.from_json({old_key: 0.5})


def test_config_from_json_rejects_booleans() -> None:
    with pytest.raises(ValueError, match="combatTarget"):
        AdaptiveEntropyConfig.from_json({"combatTarget": True})
    with pytest.raises(ValueError, match="betweenCombatTarget"):
        AdaptiveEntropyConfig.from_json({"betweenCombatTarget": False})


def test_initial_clamps_into_bounds_and_rejects_non_positive() -> None:
    assert isclose(COMBAT_ALPHA_MIN, 0.0001)
    assert isclose(BETWEEN_COMBAT_ALPHA_MIN, 0.0002)

    config = AdaptiveEntropyConfig()
    default_state = AdaptiveEntropyState.initial(config)
    assert default_state.combat_alpha == DEFAULT_COMBAT_ALPHA_INIT
    assert default_state.between_combat_alpha == DEFAULT_BETWEEN_COMBAT_ALPHA_INIT

    state = AdaptiveEntropyState.initial(config, combat_alpha=0.00001, between_combat_alpha=0.2)
    assert state.combat_alpha == COMBAT_ALPHA_MIN
    assert state.between_combat_alpha == BETWEEN_COMBAT_ALPHA_MAX

    with pytest.raises(ValueError):
        AdaptiveEntropyState.initial(config, combat_alpha=0.0, between_combat_alpha=0.01)
    with pytest.raises(ValueError):
        AdaptiveEntropyState.initial(config, combat_alpha=0.01, between_combat_alpha=float("inf"))


def test_update_direction_and_formula() -> None:
    config = AdaptiveEntropyConfig(combat_target=0.42, between_combat_target=0.35)
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.005, between_combat_alpha=0.01)

    # Below target increases alpha; above target decreases alpha.
    updated = state.update(combat_normalized_entropy=0.20, between_combat_normalized_entropy=0.60)
    assert updated.combat_alpha > state.combat_alpha
    assert updated.between_combat_alpha < state.between_combat_alpha
    assert isclose(updated.combat_alpha, exp(log(0.005) + DEFAULT_DUAL_LR * (0.42 - 0.20)), rel_tol=1e-12)
    assert isclose(updated.between_combat_alpha, exp(log(0.01) + DEFAULT_DUAL_LR * (0.35 - 0.60)), rel_tol=1e-12)

    # With cooldown_progress=1.0, uses the lower target floor (0.22, 0.20).
    cooled = state.update(0.30, 0.28, cooldown_progress=1.0)
    assert isclose(cooled.combat_alpha, exp(log(0.005) + DEFAULT_DUAL_LR * (0.22 - 0.30)), rel_tol=1e-12)
    assert isclose(cooled.between_combat_alpha, exp(log(0.01) + DEFAULT_DUAL_LR * (0.20 - 0.28)), rel_tol=1e-12)


def test_update_strict_clamping_at_min_and_max() -> None:
    config = AdaptiveEntropyConfig(combat_target=0.5, between_combat_target=0.5)

    near_max = AdaptiveEntropyState.initial(
        config, combat_alpha=COMBAT_ALPHA_MAX * 0.99, between_combat_alpha=BETWEEN_COMBAT_ALPHA_MAX * 0.99,
    )
    high = near_max.update(combat_normalized_entropy=0.0, between_combat_normalized_entropy=0.0)
    assert high.combat_alpha == COMBAT_ALPHA_MAX
    assert high.between_combat_alpha == BETWEEN_COMBAT_ALPHA_MAX

    near_min = AdaptiveEntropyState.initial(
        config, combat_alpha=COMBAT_ALPHA_MIN * 1.01, between_combat_alpha=BETWEEN_COMBAT_ALPHA_MIN * 1.01,
    )
    low = near_min.update(combat_normalized_entropy=1.0, between_combat_normalized_entropy=1.0)
    assert low.combat_alpha == COMBAT_ALPHA_MIN
    assert low.between_combat_alpha == BETWEEN_COMBAT_ALPHA_MIN


def test_update_none_observation_keeps_alpha_unchanged() -> None:
    config = AdaptiveEntropyConfig()
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.005, between_combat_alpha=0.01)

    same = state.update(None, None)
    assert same == state

    combat_only = state.update(0.10, None)
    assert combat_only.combat_alpha > state.combat_alpha
    assert combat_only.between_combat_alpha == state.between_combat_alpha

    between_only = state.update(None, 0.80)
    assert between_only.combat_alpha == state.combat_alpha
    assert between_only.between_combat_alpha < state.between_combat_alpha


def test_state_json_round_trip_and_validation() -> None:
    config = AdaptiveEntropyConfig()
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.004, between_combat_alpha=0.012)
    payload = state.to_json()
    assert payload == {"combatAlpha": 0.004, "betweenCombatAlpha": 0.012}
    assert AdaptiveEntropyState.from_json(config, payload) == state

    # Clamps on load when persisted alphas fall outside module bounds.
    clamped = AdaptiveEntropyState.from_json(config, {"combatAlpha": 0.00001, "betweenCombatAlpha": 0.2})
    assert clamped.combat_alpha == COMBAT_ALPHA_MIN
    assert clamped.between_combat_alpha == BETWEEN_COMBAT_ALPHA_MAX

    with pytest.raises(ValueError, match="Unknown"):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": 0.004, "betweenCombatAlpha": 0.012, "extra": 1})
    with pytest.raises(ValueError, match="Missing"):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": 0.004})
    with pytest.raises(ValueError):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": -0.001, "betweenCombatAlpha": 0.01})
