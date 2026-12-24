"""Tests for per-phase SAC-style adaptive target-entropy dual controller."""

from __future__ import annotations

from math import exp, isclose, log

import pytest

from autospire.training.adaptive_entropy import AdaptiveEntropyConfig, AdaptiveEntropyState


def test_config_defaults_and_json_round_trip() -> None:
    default = AdaptiveEntropyConfig()
    assert default.combat_target == 0.42
    assert default.between_combat_target == 0.35
    assert default.dual_lr == 0.05
    assert default.combat_min == 0.0005
    assert default.combat_max == 0.02
    assert default.between_combat_min == 0.001
    assert default.between_combat_max == 0.05

    assert AdaptiveEntropyConfig.from_json({}) == default
    assert AdaptiveEntropyConfig.from_json(default.to_json()) == default

    custom = AdaptiveEntropyConfig(
        combat_target=0.5,
        between_combat_target=0.4,
        dual_lr=0.1,
        combat_min=0.001,
        combat_max=0.03,
        between_combat_min=0.002,
        between_combat_max=0.08,
    )
    payload = custom.to_json()
    assert payload == {
        "combatTarget": 0.5,
        "betweenCombatTarget": 0.4,
        "dualLr": 0.1,
        "combatMin": 0.001,
        "combatMax": 0.03,
        "betweenCombatMin": 0.002,
        "betweenCombatMax": 0.08,
    }
    assert AdaptiveEntropyConfig.from_json(payload) == custom


@pytest.mark.parametrize(
    "kwargs",
    [
        {"combat_target": 0.0},
        {"combat_target": 1.0},
        {"between_combat_target": -0.1},
        {"between_combat_target": float("nan")},
        {"dual_lr": 0.0},
        {"dual_lr": -0.05},
        {"combat_min": 0.0},
        {"combat_min": 0.03, "combat_max": 0.02},
        {"between_combat_min": -0.001},
        {"between_combat_min": 0.06, "between_combat_max": 0.05},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        AdaptiveEntropyConfig(**kwargs)


def test_config_from_json_rejects_unknown_keys_and_booleans() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        AdaptiveEntropyConfig.from_json({"unknownKey": 0.5})
    with pytest.raises(ValueError, match="dualLr"):
        AdaptiveEntropyConfig.from_json({"dualLr": True})


def test_initial_clamps_into_bounds_and_rejects_non_positive() -> None:
    config = AdaptiveEntropyConfig()
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.0001, between_combat_alpha=0.2)
    assert state.combat_alpha == config.combat_min
    assert state.between_combat_alpha == config.between_combat_max

    with pytest.raises(ValueError):
        AdaptiveEntropyState.initial(config, combat_alpha=0.0, between_combat_alpha=0.01)
    with pytest.raises(ValueError):
        AdaptiveEntropyState.initial(config, combat_alpha=0.01, between_combat_alpha=float("inf"))


def test_update_direction_and_formula() -> None:
    config = AdaptiveEntropyConfig(
        combat_target=0.42,
        between_combat_target=0.35,
        dual_lr=0.05,
        combat_min=0.0005,
        combat_max=0.02,
        between_combat_min=0.001,
        between_combat_max=0.05,
    )
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.005, between_combat_alpha=0.01)

    # Below target increases alpha; above target decreases alpha.
    updated = state.update(combat_normalized_entropy=0.20, between_combat_normalized_entropy=0.60)
    assert updated.combat_alpha > state.combat_alpha
    assert updated.between_combat_alpha < state.between_combat_alpha
    assert isclose(updated.combat_alpha, exp(log(0.005) + 0.05 * (0.42 - 0.20)), rel_tol=1e-12)
    assert isclose(updated.between_combat_alpha, exp(log(0.01) + 0.05 * (0.35 - 0.60)), rel_tol=1e-12)


def test_update_strict_clamping_at_min_and_max() -> None:
    config = AdaptiveEntropyConfig(
        combat_target=0.5,
        between_combat_target=0.5,
        dual_lr=5.0,
        combat_min=0.001,
        combat_max=0.01,
        between_combat_min=0.002,
        between_combat_max=0.02,
    )
    state = AdaptiveEntropyState.initial(config, combat_alpha=0.005, between_combat_alpha=0.01)

    high = state.update(combat_normalized_entropy=0.0, between_combat_normalized_entropy=0.0)
    assert high.combat_alpha == config.combat_max
    assert high.between_combat_alpha == config.between_combat_max

    low = state.update(combat_normalized_entropy=1.0, between_combat_normalized_entropy=1.0)
    assert low.combat_alpha == config.combat_min
    assert low.between_combat_alpha == config.between_combat_min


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

    # Clamps on load when bounds tighten.
    tighter = AdaptiveEntropyConfig(combat_min=0.005, combat_max=0.01, between_combat_min=0.001, between_combat_max=0.01)
    clamped = AdaptiveEntropyState.from_json(tighter, payload)
    assert clamped.combat_alpha == 0.005
    assert clamped.between_combat_alpha == 0.01

    with pytest.raises(ValueError, match="Unknown"):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": 0.004, "betweenCombatAlpha": 0.012, "extra": 1})
    with pytest.raises(ValueError, match="Missing"):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": 0.004})
    with pytest.raises(ValueError):
        AdaptiveEntropyState.from_json(config, {"combatAlpha": -0.001, "betweenCombatAlpha": 0.01})
