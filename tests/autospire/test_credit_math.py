"""Route B credit and phase weighting across full same-seed groups."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pytest

from autospire.critic_inputs import CriticInputs
from autospire.training.critic_credit import (
    CriticCreditStep,
    extract_credit_step_arrays,
    milestone_value_weights,
    policy_advantages_v2_numpy,
)
from autospire.training.rloo_math import (
    AuxiliaryEpisode,
    PreparedEpisode,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    build_policy_advantages,
    compute_policy_scales,
    prepare_episodes,
)


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    targets: tuple[float, ...] = ()


def _run(score: float) -> Rollout[_Step]:
    return Rollout(
        (_Step(True), _Step(False), _Step(True)),
        score, (),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=(CriticCreditStep(0.0, False), CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1)),
    )


def test_training_defaults_keep_critic_active_with_independent_clipping() -> None:
    options = RLOOOptions.from_config({})
    assert options.critic_lambda == 0.985
    assert options.combat_lambda == 0.985
    assert options.combat_policy_share == 0.65
    assert (options.max_grad_norm, options.critic_max_grad_norm, options.critic_trunk_grad_scale) == (1.2, 1.5, 0.5)
    assert options.difference_grad_cap == 0.2
    assert options.difference_enabled
    assert not RLOOOptions.from_config({"differenceGradCap": 0.0}).difference_enabled


def test_config_can_isolate_critic_trunk_gradient_without_disabling_head_updates() -> None:
    options = RLOOOptions.from_config({
        "maxGradNorm": 2.0, "criticMaxGradNorm": 0.75, "criticTrunkGradScale": 0.0,
    })
    assert (options.max_grad_norm, options.critic_max_grad_norm, options.critic_trunk_grad_scale) == (2.0, 0.75, 0.0)


def test_rloo_uses_peer_returns_and_terminal_y_for_the_critic() -> None:
    options = RLOOOptions()
    group = (_run(0.2), _run(0.5), _run(0.9))
    tie = (_run(0.4), _run(0.4))
    episodes, ties, decisions = prepare_episodes((group, tie), (), options, debug_validation=False)
    assert (ties, decisions) == (1, 10)
    qualified = [e for e in episodes if isinstance(e, PreparedEpisode)]
    assert len(qualified) == 5
    assert [e.advantage for e in qualified] == pytest.approx([-0.5, -0.05, 0.55, 0, 0])
    assert qualified[1].critic is not None
    assert qualified[1].critic.terminal_y == pytest.approx(0.5)
    assert qualified[1].critic.mean_other_y == pytest.approx(0.55)
    assert all(e.policy_signal and e.choices == (True, False, True) for e in qualified)
    assert qualified[-1].critic is not None
    assert qualified[-1].critic.terminal_y == pytest.approx(0.4)


def test_tied_group_preserves_opposite_combat_signals_and_zero_noncombat_advantages() -> None:
    options = RLOOOptions(advantage_norm_floor=0.01)
    episodes, ties, _ = prepare_episodes(((_run(0.4), _run(0.4)),), (), options, debug_validation=False)
    assert ties == 1
    raw = {}
    for episode, last_value in zip(episodes, (0.3, 0.5), strict=True):
        assert isinstance(episode, PreparedEpisode)
        data = episode.critic
        assert data is not None
        arr = extract_credit_step_arrays(data.credit)
        adv = policy_advantages_v2_numpy(
            arr.score_before, arr.in_combat, arr.battle,
            np.array([0.4, 0.4, last_value], dtype=np.float64),
            terminal_y=data.terminal_y,
            rloo_advantage=episode.advantage,
            combat_lambda=options.combat_lambda,
        )
        raw[episode.index] = tuple(adv.tolist())
    scaled = build_policy_advantages(episodes, raw, options)
    assert scaled[0][0] == scaled[1][0] == 0.0
    assert (scaled[0][2], scaled[1][2]) == pytest.approx((1.0, -1.0))


def test_phase_normalization_excludes_forced_steps_and_applies_floor_independently() -> None:
    options = RLOOOptions(advantage_norm_floor=0.1)
    episodes, ties, decisions = prepare_episodes(((_run(0.52), _run(0.5)),), (), options, debug_validation=False)
    assert (ties, decisions) == (0, 4)
    # The forced decisions have large magnitude but contribute to neither policy denominator.
    raw = {0: (0.02, 10.0, 0.2), 1: (-0.02, 5.0, -0.4)}
    scaled = build_policy_advantages(episodes, raw, options)
    rms = sqrt((0.2 ** 2 + 0.4 ** 2) / 2)
    assert scaled[0][0] == pytest.approx(0.2)
    assert scaled[1][0] == pytest.approx(-0.2)
    assert scaled[0][2] == pytest.approx(0.2 / rms)
    assert scaled[1][2] == pytest.approx(-0.4 / rms)
    scales = compute_policy_scales(episodes, options)
    assert scales.combat_policy == pytest.approx(0.65 / 2)
    assert scales.between_policy == pytest.approx(0.35 / 2)
    with pytest.raises(RLOOError, match="advantage per settled step"):
        build_policy_advantages(episodes, {0: raw[0]}, options)


def test_group_requires_a_finite_peer_for_leave_one_out_credit() -> None:
    options = RLOOOptions()
    for group in ((_run(0.5),), (_run(0.5), _run(float("nan")))):
        with pytest.raises(RLOOError, match="at least two finite"):
            prepare_episodes((group,), (), options, debug_validation=False)


@pytest.mark.parametrize("entropy", [0.0, 1e-12])
def test_zero_rloo_advantages_still_count_in_the_policy_denominators(entropy: float) -> None:
    options = RLOOOptions(
        advantage_norm_floor=0.01, combat_entropy_weight=entropy, difference_grad_cap=0.2,
    )
    # One run equals the mean of its two peers. Two more tie in a separate group.
    group = (_run(0.25), _run(0.5), _run(0.75))
    tie = tuple(replace(_run(0.5), steps=(_Step(True), _Step(False), _Step(False))) for _ in range(2))
    # A discarded run can still supply successor targets, never policy decisions.
    auxiliary = ((_Step(True, (1.0,)),),)
    episodes, ties, decisions = prepare_episodes((group, tie), auxiliary, options, debug_validation=False)
    assert ties == 1 and decisions == 8
    assert isinstance(episodes[-1], AuxiliaryEpisode)
    assert episodes[-1].covered == (True,)
    qualified = [e for e in episodes[:-1] if isinstance(e, PreparedEpisode)]
    assert len(qualified) == 5
    raw = {e.index: (e.advantage, 0.0, combat) for e, combat in zip(qualified, (-0.1, 0, 0.1, 0, 0), strict=True)}
    advantages = build_policy_advantages(episodes, raw, options)
    assert advantages[0][0] == pytest.approx(-sqrt(5 / 2))
    assert advantages[2][2] == pytest.approx(sqrt(3 / 2))
    scales = compute_policy_scales(episodes, options)
    assert scales.combat_policy == pytest.approx(0.65 / 3)
    assert scales.between_policy == pytest.approx(0.35 / 5)
    assert all(advantages[i][0] == 0 for i in (1, 3, 4))


def test_prepare_episodes_preserves_ascension_dual_boss_four_head_outcomes_and_lambdas() -> None:
    options = RLOOOptions()
    a9 = replace(
        _run(0.3),
        character="Ironclad",
        ascension=9,
        boss_cleared=(True, True, False, False),
        value_weights=milestone_value_weights(dual_boss=False),
        critic_lambda=0.97,
        combat_lambda=0.96,
    )
    a10 = replace(
        _run(0.8),
        character="Silent",
        ascension=10,
        boss_cleared=(True, True, True, False),
        value_weights=milestone_value_weights(dual_boss=True),
        critic_lambda=0.99,
        combat_lambda=0.98,
    )
    episodes, _, _ = prepare_episodes(((a9, a10),), (), options, debug_validation=False)
    ep_a9, ep_a10 = episodes
    assert isinstance(ep_a9, PreparedEpisode) and isinstance(ep_a10, PreparedEpisode)
    assert ep_a9.ascension == 9 and ep_a9.critic is not None
    assert ep_a9.critic.dual_boss is False
    assert ep_a9.critic.critic_lambda == pytest.approx(0.97)
    assert ep_a9.critic.combat_lambda == pytest.approx(0.96)
    assert ep_a10.ascension == 10 and ep_a10.critic is not None
    assert ep_a10.critic.dual_boss is True
    assert ep_a10.critic.boss_cleared == (True, True, True, False)
    assert ep_a10.critic.critic_lambda == pytest.approx(0.99)
    assert ep_a10.critic.combat_lambda == pytest.approx(0.98)

    bad_lambda = replace(a9, critic_lambda=1.5)
    with pytest.raises(RLOOError, match="critic_lambda"):
        prepare_episodes(((bad_lambda, a10),), (), options, debug_validation=False)

    payload = RLOOMetrics(
        1.0, 0.2, 0.0, None, 1, 0, 4, 4, 0, 0, True,
        critic_q4_loss=0.12, critic_q4_ev=0.45, critic_q4_mc_ev=0.40,
        effective_combat_lambda=0.981,
    ).to_json()
    assert payload["critic_q4_loss"] == pytest.approx(0.12)
    assert payload["critic_q4_ev"] == pytest.approx(0.45)
    assert payload["critic_q4_mc_ev"] == pytest.approx(0.40)
    assert payload["effective_combat_lambda"] == pytest.approx(0.981)
