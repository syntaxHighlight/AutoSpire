"""Unit tests for metric-driven adaptive training schedules."""

from __future__ import annotations

import math

import pytest

from autospire.training.adaptive_schedules import (
    LAMBDA_MAX,
    LAMBDA_MIN,
    AdaptiveScheduleState,
    EpisodeStepScaleObservation,
    observe_episode_step_scales,
)
from autospire.training.critic_credit import CriticCreditStep, extract_credit_step_arrays


def test_initial_state() -> None:
    state = AdaptiveScheduleState.initial()
    assert state.progress_beta_ema == (1.0, 1.0, 1.0, 1.0)
    assert state.progress_betas() == (1.0, 1.0, 1.0, 1.0)
    assert state.critic_ev_ema == 0.0
    assert state.critic_ev_peak == 0.0


def test_progress_betas() -> None:
    state = AdaptiveScheduleState(progress_beta_ema=(0.95, 0.80, 0.45, 0.10))
    assert state.progress_betas() == pytest.approx((0.95, 0.80, 0.45, 0.10))
    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState(progress_beta_ema=(-0.1, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState(progress_beta_ema=(1.1, 0.5, 0.5, 0.5))


def test_update_ema_and_non_finite_handling() -> None:
    s0 = AdaptiveScheduleState.initial()
    # Non-finite samples are ignored
    s_nan = s0.update(
        0,
        critic_ev=-math.inf,
        progress_betas=[math.nan, None, math.inf, -math.inf],
    )
    assert s_nan == s0

    # First finite sample updates critic_ev and progress_betas
    s1 = s0.update(
        1,
        critic_ev=0.50,
        progress_betas=[0.40, None, -0.20, 1.5],
        ema_decay=0.90,
    )
    assert s1.critic_ev_ema == pytest.approx(0.05)
    assert s1.critic_ev_peak == pytest.approx(0.05)
    assert s1.progress_beta_ema == pytest.approx((0.94, 1.0, 0.90, 1.0))

    # Subsequent finite sample uses EMA; critic_ev_peak is monotonic
    s2 = s1.update(
        2,
        critic_ev=-0.50,
        progress_betas=[None, 0.50, None, 0.0],
        ema_decay=0.90,
    )
    assert s2.critic_ev_ema == pytest.approx(0.90 * 0.05 + 0.10 * (-0.50))
    assert s2.critic_ev_peak == pytest.approx(0.05)
    assert s2.progress_beta_ema == pytest.approx((0.94, 0.95, 0.90, 0.90))

    with pytest.raises(ValueError, match="progress_betas must have length 4"):
        s2.update(3, progress_betas=[0.1, 0.2])


def test_json_roundtrip_and_validation() -> None:
    initial = AdaptiveScheduleState.initial()
    assert AdaptiveScheduleState.from_json(initial.to_json()) == initial

    populated = AdaptiveScheduleState(
        progress_beta_ema=(0.9, 0.7, 0.4, 0.2),
        critic_ev_ema=0.42,
        critic_ev_peak=0.55,
    )
    encoded = populated.to_json()
    assert AdaptiveScheduleState.from_json(encoded) == populated

    with pytest.raises(ValueError, match="Unknown adaptive schedule state keys"):
        AdaptiveScheduleState.from_json({**encoded, "extraKey": 1})

    missing = dict(encoded)
    missing.pop("criticEvPeak")
    with pytest.raises(ValueError, match="Missing adaptive schedule state keys"):
        AdaptiveScheduleState.from_json(missing)

    with pytest.raises(ValueError, match="progressBetaEma"):
        AdaptiveScheduleState.from_json({**encoded, "progressBetaEma": [0.1, 0.2, 0.3]})

    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState.from_json({**encoded, "progressBetaEma": [0.1, 0.2, 0.3, 1.5]})

    with pytest.raises(ValueError, match="critic_ev_peak"):
        AdaptiveScheduleState.from_json({**encoded, "criticEvPeak": -0.1})


def test_causal_step_scale_observation_and_per_opening_adaptive_lambdas() -> None:
    s0 = AdaptiveScheduleState.initial()
    assert s0.act_macro_steps_ema == ()
    assert s0.battle_steps_ema == ()

    # Default horizons when unobserved: critic H=45.0, combat H=2*30.0=60.0.
    assert s0.effective_critic_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / 45.0))
    assert s0.effective_combat_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / 60.0))
    # Explicit override always takes precedence.
    assert s0.effective_critic_lambda_for("Ironclad", 10, explicit=0.97) == pytest.approx(0.97)
    assert s0.effective_combat_lambda_for("Ironclad", 10, explicit=0.94) == pytest.approx(0.94)

    # Extract observations from a finished episode:
    # Act 0 has 30 non-combat steps (completed), Act 1 has 5 non-combat steps (died before boss2 -> excluded).
    # Battles 1 and 2 have 20 and 40 combat steps -> mean 30.0.
    steps_ironclad = (
        *(CriticCreditStep(0.0, False, battle=0, act=0) for _ in range(30)),
        *(CriticCreditStep(0.1, True, battle=1, act=0) for _ in range(20)),
        *(CriticCreditStep(0.3, False, battle=1, act=1) for _ in range(5)),
        *(CriticCreditStep(0.4, True, battle=2, act=1) for _ in range(40)),
    )
    obs_ironclad = observe_episode_step_scales(
        "Ironclad", 10, steps_ironclad, boss_cleared=(True, False, False, False),
    )
    assert obs_ironclad.act_macro_steps == pytest.approx(30.0)
    assert obs_ironclad.battle_steps == pytest.approx(30.0)

    # Early death with no cleared act yields None for act_macro_steps (does not bias EMA downward).
    obs_early_death = observe_episode_step_scales(
        "Ironclad", 10,
        (CriticCreditStep(0.0, False, battle=0, act=0), CriticCreditStep(0.05, True, battle=1, act=0)),
        boss_cleared=(False, False, False, False),
    )
    assert obs_early_death.act_macro_steps is None
    assert obs_early_death.battle_steps == pytest.approx(1.0)

    # Strict causality: committing round 1 produces a new state for round 2 without mutating round 1.
    obs_silent = EpisodeStepScaleObservation("Silent", 10, act_macro_steps=80.0, battle_steps=60.0)
    obs_a5 = EpisodeStepScaleObservation("Ironclad", 5, act_macro_steps=20.0, battle_steps=10.0)
    s1 = s0.update(1, step_scale_observations=[obs_ironclad, obs_silent, obs_a5], ema_decay=0.9)
    assert s0.act_macro_steps_ema == ()  # s0 untouched
    assert s1.effective_critic_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / 30.0))
    assert s1.effective_combat_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / 60.0))
    assert s1.effective_critic_lambda_for("Silent", 10) == pytest.approx(0.5 ** (1.0 / 80.0))
    assert s1.effective_combat_lambda_for("Silent", 10) == pytest.approx(0.5 ** (1.0 / 120.0))
    assert s1.effective_critic_lambda_for("Ironclad", 5) == pytest.approx(0.5 ** (1.0 / 20.0))
    assert s1.effective_combat_lambda_for("Ironclad", 5) == pytest.approx(0.5 ** (1.0 / 20.0))
    # Unseen (character, ascension) still falls back to default horizons.
    assert s1.effective_critic_lambda_for("Defect", 10) == pytest.approx(0.5 ** (1.0 / 45.0))

    # Subsequent round applies EMA decay to the round mean.
    s2 = s1.update(
        2,
        step_scale_observations=[
            EpisodeStepScaleObservation("Ironclad", 10, act_macro_steps=50.0, battle_steps=10.0),
            EpisodeStepScaleObservation("Ironclad", 10, act_macro_steps=70.0, battle_steps=30.0),
        ],
        ema_decay=0.8,
    )
    expected_macro = 0.8 * 30.0 + 0.2 * 60.0  # 36.0
    expected_battle = 0.8 * 30.0 + 0.2 * 20.0  # 28.0
    assert s2.effective_critic_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / expected_macro))
    assert s2.effective_combat_lambda_for("Ironclad", 10) == pytest.approx(0.5 ** (1.0 / (2.0 * expected_battle)))

    # Extreme short / long horizons clamp strictly to [LAMBDA_MIN, LAMBDA_MAX] = [0.92, 0.995].
    clamped = AdaptiveScheduleState(
        act_macro_steps_ema=((("Short", 0), 2.0), (("Long", 10), 500.0)),
        battle_steps_ema=((("Short", 0), 1.0), (("Long", 10), 500.0)),
    )
    assert clamped.effective_critic_lambda_for("Short", 0) == pytest.approx(LAMBDA_MIN)
    assert clamped.effective_critic_lambda_for("Long", 10) == pytest.approx(LAMBDA_MAX)
    assert clamped.effective_combat_lambda_for("Short", 0) == pytest.approx(LAMBDA_MIN)
    assert clamped.effective_combat_lambda_for("Long", 10) == pytest.approx(LAMBDA_MAX)


def test_step_scale_ema_json_roundtrip_and_strict_schema() -> None:
    cold = AdaptiveScheduleState.initial()
    cold_encoded = cold.to_json()
    assert cold_encoded["actMacroStepsEma"] == {}
    assert cold_encoded["battleStepsEma"] == {}
    assert AdaptiveScheduleState.from_json(cold_encoded) == cold

    state = AdaptiveScheduleState(
        progress_beta_ema=(0.8, 0.6, 0.4, 0.2),
        critic_ev_ema=0.35,
        critic_ev_peak=0.45,
        act_macro_steps_ema=((("Ironclad", 10), 42.5), (("Silent", 9), 51.0)),
        battle_steps_ema=((("Ironclad", 10), 24.0), (("Silent", 9), 38.5)),
    )
    encoded = state.to_json()
    assert encoded["actMacroStepsEma"] == {"Ironclad:10": 42.5, "Silent:9": 51.0}
    assert encoded["battleStepsEma"] == {"Ironclad:10": 24.0, "Silent:9": 38.5}
    assert AdaptiveScheduleState.from_json(encoded) == state

    # Missing actMacroStepsEma or battleStepsEma is rejected (no legacy JSON fallback).
    for missing_key in ("actMacroStepsEma", "battleStepsEma"):
        incomplete = {k: v for k, v in encoded.items() if k != missing_key}
        with pytest.raises(ValueError, match="Missing adaptive schedule state keys"):
            AdaptiveScheduleState.from_json(incomplete)
        with pytest.raises(ValueError, match=missing_key):
            AdaptiveScheduleState.from_json({**encoded, missing_key: None})

    with pytest.raises(ValueError, match="<character>:<ascension>"):
        AdaptiveScheduleState.from_json({**encoded, "actMacroStepsEma": {"Ironclad": 40.0}})
    with pytest.raises(ValueError, match="must be positive"):
        AdaptiveScheduleState.from_json({**encoded, "battleStepsEma": {"Ironclad:10": 0.0}})


def test_a10_dual_boss_credit_step_advances_act_to_3_and_excludes_act3_from_macro_scale() -> None:
    from autospire.rollouts.native_steps import _decode_critic_credit_step

    # At A10 before first Act-3 boss: act == 2.
    before_boss1 = _decode_critic_credit_step(
        (False, 20, 2, (16, 16, 15), (1, 1, 0), 0.7),
        ascension=10,
        decisions_so_far=400,
    )
    assert before_boss1.act == 2

    # At A10 after beating first Act-3 boss (bosses_before[2] >= 1): act advances to 3 so q3 is masked & p3=1.
    after_boss1 = _decode_critic_credit_step(
        (True, 21, 2, (16, 16, 16), (1, 1, 1), 0.6),
        ascension=10,
        decisions_so_far=440,
    )
    assert after_boss1.act == 3
    assert after_boss1.act_floor_fraction == pytest.approx(before_boss1.act_floor_fraction, abs=0.2)

    # At A9, act stays capped at 2 even if bosses_before[2] >= 1.
    a9_step = _decode_critic_credit_step(
        (False, 20, 2, (16, 16, 16), (1, 1, 1), 0.7),
        ascension=9,
        decisions_so_far=400,
    )
    assert a9_step.act == 2

    # Non-combat reward screen between A10 double bosses (act == 3) must not drag down act_macro_steps_ema.
    steps = [
        *(CriticCreditStep(0.1, False, 0, act=0) for _ in range(40)),
        *(CriticCreditStep(0.4, False, 10, act=1) for _ in range(44)),
        *(CriticCreditStep(0.7, False, 20, act=2) for _ in range(42)),
        CriticCreditStep(0.85, False, 25, act=3),  # inter-boss screen
        *(CriticCreditStep(0.9, True, 26, act=3) for _ in range(20)),
    ]
    obs = observe_episode_step_scales("Ironclad", 10, steps, boss_cleared=(True, True, True, True))
    assert obs.act_macro_steps == pytest.approx((40 + 44 + 42) / 3)
    assert obs.battle_steps == pytest.approx(20.0)


def test_vectorized_observe_episode_step_scales_parity_and_credit_arrays_passthrough() -> None:
    from collections import Counter

    def _ref_observe(
        character: str,
        ascension: int,
        credit_steps: tuple[CriticCreditStep, ...],
        boss_cleared: tuple[bool, ...] | None,
    ) -> EpisodeStepScaleObservation:
        act_counts: Counter[int] = Counter()
        battle_counts: Counter[int] = Counter()
        for step in credit_steps:
            if step.in_combat:
                battle_counts[step.battle] += 1
            elif 0 <= step.act <= 2:
                act_counts[step.act] += 1
        act_macro: float | None = None
        if act_counts:
            if boss_cleared is not None:
                completed = [c for a, c in act_counts.items() if 0 <= a < len(boss_cleared) and boss_cleared[a]]
                if completed:
                    act_macro = sum(completed) / len(completed)
            else:
                act_macro = sum(act_counts.values()) / len(act_counts)
        battle_avg = sum(battle_counts.values()) / len(battle_counts) if battle_counts else None
        return EpisodeStepScaleObservation(character, ascension, act_macro, battle_avg)

    cases: list[tuple[tuple[CriticCreditStep, ...], tuple[bool, ...] | None]] = [
        # Empty episode
        ((), None),
        ((), (True, True, True, True)),
        # Single combat step only
        ((CriticCreditStep(0.1, True, battle=1, act=0),), None),
        # Single non-combat step only
        ((CriticCreditStep(0.1, False, battle=0, act=1),), None),
        ((CriticCreditStep(0.1, False, battle=0, act=1),), (True, False, False, False)),
        # Non-monotonic small battle IDs + boss_cleared=None
        (
            (
                CriticCreditStep(0.0, False, battle=0, act=0),
                CriticCreditStep(0.1, True, battle=2, act=0),
                CriticCreditStep(0.2, True, battle=1, act=0),
                CriticCreditStep(0.3, True, battle=2, act=0),
                CriticCreditStep(0.4, False, battle=2, act=1),
                CriticCreditStep(0.5, True, battle=5, act=1),
                CriticCreditStep(0.6, True, battle=1, act=1),
                CriticCreditStep(0.9, False, battle=5, act=3),
            ),
            None,
        ),
        # Non-monotonic large/negative battle IDs hitting np.unique fallback
        (
            (
                CriticCreditStep(0.0, True, battle=10000, act=0),
                CriticCreditStep(0.2, True, battle=-3, act=0),
                CriticCreditStep(0.4, True, battle=10000, act=1),
                CriticCreditStep(0.6, False, battle=0, act=2),
            ),
            (True, True, True, False),
        ),
    ]

    for steps, cleared in cases:
        expected = _ref_observe("Defect", 10, steps, cleared)
        from_seq = observe_episode_step_scales("Defect", 10, steps, boss_cleared=cleared)
        from_arr = observe_episode_step_scales(
            "Defect", 10, extract_credit_step_arrays(steps), boss_cleared=cleared,
        )
        assert from_seq == expected
        assert from_arr == expected


def test_between_critic_ev_ema_drives_adaptive_between_critic_mix_and_json_roundtrip() -> None:
    s0 = AdaptiveScheduleState.initial()
    assert s0.between_critic_ev_ema == 0.0
    assert s0.effective_between_critic_mix() == 0.0

    # Below ev_low (0.25) keeps mix strictly at 0.0 (pure unbiased MC).
    s1 = AdaptiveScheduleState(between_critic_ev_ema=0.25)
    assert s1.effective_between_critic_mix() == 0.0

    # Midpoint (0.40) ramps halfway to max_mix (0.35 -> 0.175); above ev_high (0.55) caps at max_mix.
    s_mid = AdaptiveScheduleState(between_critic_ev_ema=0.40)
    assert s_mid.effective_between_critic_mix(max_mix=0.35) == pytest.approx(0.175)
    s_hi = AdaptiveScheduleState(between_critic_ev_ema=0.70)
    assert s_hi.effective_between_critic_mix(max_mix=0.35) == pytest.approx(0.35)

    # EMA updates smoothly from between_critic_ev and round-trips through JSON (including optional omission).
    s_upd = s0.update(1, between_critic_ev=0.50, ema_decay=0.80)
    assert s_upd.between_critic_ev_ema == pytest.approx(0.10)
    payload = s_upd.to_json()
    assert payload["betweenCriticEvEma"] == pytest.approx(0.10)
    assert AdaptiveScheduleState.from_json(payload) == s_upd
    legacy_payload = {k: v for k, v in payload.items() if k != "betweenCriticEvEma"}
    assert AdaptiveScheduleState.from_json(legacy_payload).between_critic_ev_ema == 0.0
