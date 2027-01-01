"""V6 unified global advantage standardization, uniform policy scales, and episode preparation."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from autospire.representation.critic_inputs import CriticInputs
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo_math import (
    RLOOError,
    RLOOOptions,
    Rollout,
    build_policy_advantage_arrays,
    compute_policy_scales,
    prepare_episodes,
)


@dataclass(frozen=True)
class _Step:
    has_choice: bool


def _run(score: float) -> Rollout[_Step]:
    return Rollout(
        (_Step(True), _Step(False), _Step(True)),
        score, (),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=(CriticCreditStep(False), CriticCreditStep(True, 1), CriticCreditStep(True, 1)),
    )


def test_training_defaults_use_v7_dual_timescale_and_entropy() -> None:
    options = RLOOOptions.from_config({})
    assert (options.max_grad_norm, options.critic_max_grad_norm) == (1.2, 1.5)
    assert options.gamma == 1.0
    assert options.gae_lambda == 0.99
    assert options.macro_gae_lambda == 0.97
    assert options.monte_carlo_mix == 0.0
    assert options.strategic_monte_carlo_mix == 0.15
    assert options.advantage_std_floor == 0.1
    assert options.combat_entropy_weight == 0.005
    assert options.between_combat_entropy_weight == 0.003
    assert options.tail_barrier_weight == 0.005
    assert options.tail_uniform_mass == 0.02
    assert options.proximal_weight_clip == 2.0
    assert options.ema_decay == 0.999


def test_prepare_episodes_accepts_singleton_and_multi_run_groups() -> None:
    options = RLOOOptions()
    singleton = (_run(1.0),)
    pair = (_run(0.0), _run(1.0))
    tie = (_run(0.0), _run(0.0))
    episodes, ties, decisions = prepare_episodes((singleton, pair, tie), options, debug_validation=False)
    assert len(episodes) == 5
    assert ties == 1 and decisions == 10
    assert all(e.policy_signal and e.choices == (True, False, True) for e in episodes)
    assert episodes[0].critic is not None and episodes[0].critic.terminal_y == 1.0
    assert episodes[-1].critic is not None and episodes[-1].critic.terminal_y == 0.0


def test_domain_separated_advantage_standardization_uses_std_floor_and_uniform_policy_scales() -> None:
    options = RLOOOptions()
    group = (_run(0.0), _run(1.0))
    episodes, _, _ = prepare_episodes((group,), options, debug_validation=False)

    # Step 0 is strategic (in_combat=False), step 2 is combat (in_combat=True).
    # Domain-separated standardization normalizes strategic [0.01, 0.0] (mean=0.005) and
    # combat [-0.01, 0.0] (mean=-0.005) independently with std_floor=0.1; forced step 1 is excluded.
    tiny = {0: (0.01, 99.0, -0.01), 1: (0.0, -99.0, 0.0)}
    scaled_tiny = build_policy_advantage_arrays(episodes, tiny, std_floor=0.1)
    assert float(scaled_tiny[0][0]) == pytest.approx((0.01 - 0.005) / 0.1, abs=1e-6)
    assert float(scaled_tiny[0][2]) == pytest.approx((-0.01 - (-0.005)) / 0.1, abs=1e-6)

    # Uniform policy & entropy scales: all 4 choice steps share equal 1/4 denominator.
    scales = compute_policy_scales(episodes, options)
    assert scales.policy_scale == pytest.approx(1.0 / 4.0)
    assert scales.combat_entropy == pytest.approx(0.005 / 4.0)
    assert scales.between_entropy == pytest.approx(0.003 / 4.0)
    assert scales.tail_barrier == pytest.approx(0.005 / 4.0)

    with pytest.raises(RLOOError, match="advantage per settled step"):
        build_policy_advantage_arrays(episodes, {0: tiny[0]})


def test_per_character_domain_standardization_and_zero_win_actor_gate() -> None:
    options = RLOOOptions()
    groups = tuple(
        tuple(replace(_run(y), character=character) for y in (1.0, 0.0))
        for character in ("Defect", "Ironclad")
    )
    episodes, _, _ = prepare_episodes(groups, options, debug_validation=False)
    raw = {
        0: (0.0, 10.0, -0.1), 1: (0.2, -10.0, 0.3),
        2: (0.4, 20.0, 0.5), 3: (0.6, -20.0, -0.7),
    }
    scaled = build_policy_advantage_arrays(episodes, raw, std_floor=0.1)
    # Defect combat: [-0.1, 0.3] -> mean=0.1, std=0.2; Ironclad strategic: [0.4, 0.6] -> mean=0.5, std=0.1
    d_combat = np.array([-0.1, 0.3], dtype=np.float64)
    i_strat = np.array([0.4, 0.6], dtype=np.float64)
    assert scaled[0][2] == pytest.approx((-0.1 - float(d_combat.mean())) / max(float(d_combat.std()), 0.1), abs=1e-6)
    assert scaled[3][0] == pytest.approx((0.6 - float(i_strat.mean())) / max(float(i_strat.std()), 0.1), abs=1e-6)

    # Pure-terminal zero-win character (all rewards strictly 0.0) has its Actor advantages zeroed out,
    # while a winning character in the same round updates normally.
    mixed = (
        (replace(_run(1.0), character="Defect"), replace(_run(0.0), character="Defect")),
        (replace(_run(0.0), character="Fool"), replace(_run(0.0), character="Fool")),
    )
    mixed_eps, _, _ = prepare_episodes(mixed, options, debug_validation=False)
    mixed_raw = {
        0: (1.0, 0.0, 1.0), 1: (-0.5, 0.0, -0.5),
        2: (-0.8, 0.0, -0.8), 3: (-0.1, 0.0, -0.1),
    }
    gated = build_policy_advantage_arrays(mixed_eps, mixed_raw, std_floor=0.1)
    assert abs(float(gated[0][0])) > 0.5 and abs(float(gated[0][2])) > 0.5
    np.testing.assert_array_equal(gated[2], np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(gated[3], np.zeros(3, dtype=np.float32))


def test_group_rejects_empty_and_non_binary_terminal_labels() -> None:
    with pytest.raises(RLOOError, match="at least one"):
        prepare_episodes(((),), RLOOOptions(), debug_validation=False)
    with pytest.raises(RLOOError, match="binary"):
        prepare_episodes(((_run(1.0), _run(0.31)),), RLOOOptions(), debug_validation=False)
