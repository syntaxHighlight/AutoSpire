"""The two kinds of credit must not feed back into one another."""

from dataclasses import dataclass, replace
from math import sqrt

import pytest

from autospire.critic_inputs import CriticInputs
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo_math import (
    PolicyReduction,
    RLOOError,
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


def test_default_training_losses_keep_critic_active_in_both_modes() -> None:
    options = RLOOOptions.from_config({"behaviorLogProbabilityTolerance": 1e-3})
    assert options.critic_value_weight == replace(options, mode="gae").critic_value_weight > 0
    assert not options.difference_enabled


def test_rloo_uses_peer_returns_and_true_remaining_progress_for_the_critic() -> None:
    options = RLOOOptions(critic_value_weight=1.0)
    group = (_run(0.2), _run(0.5), _run(0.9))
    tie = (_run(0.4), _run(0.4))
    episodes, ties, decisions = prepare_episodes((group, tie), (), options, debug_validation=False)
    assert (ties, decisions) == (1, 10)
    assert [e.advantage for e in episodes] == pytest.approx([-0.5, -0.05, 0.55, 0, 0])
    assert episodes[1].critic is not None
    assert episodes[1].critic.mc_targets == pytest.approx((0.5, 0.4, 0.3))
    assert not episodes[-1].policy_signal and episodes[-1].critic is not None
    assert episodes[-1].critic.mc_targets == pytest.approx((0.4, 0.3, 0.2))
    advantages = build_policy_advantages(episodes, {}, options)
    assert advantages[0] == pytest.approx((-0.5,) * 3)


def test_gae_uses_only_current_segments_for_phase_normalization() -> None:
    options = RLOOOptions(mode="gae", critic_value_weight=1, advantage_norm_floor=0.1)
    cut = replace(_run(0.4), bootstrap_value=0.25, history_prefix=(_Step(True),) * 10)
    episodes, ties, decisions = prepare_episodes(((cut,), (_run(0.5),)), (), options, debug_validation=False)
    assert (ties, decisions) == (0, 4)
    assert episodes[0].history_prefix == cut.history_prefix
    assert episodes[0].critic is not None
    assert episodes[0].critic.mc_targets == pytest.approx((0.65, 0.55, 0.45))
    # The forced decisions have large magnitude but contribute to neither policy denominator.
    raw = {0: (0.02, 10.0, 0.2), 1: (-0.03, 5.0, -0.4)}
    scaled = build_policy_advantages(episodes, raw, options)
    rms = sqrt((0.2 ** 2 + 0.4 ** 2) / 2)
    assert scaled[0][0] == pytest.approx(0.2)
    assert scaled[1][0] == pytest.approx(-0.3)
    assert scaled[0][2] == pytest.approx(0.2 / rms)
    assert scaled[1][2] == pytest.approx(-0.4 / rms)
    scales = compute_policy_scales(episodes, options)
    assert scales.combat_policy == scales.between_policy == 0.25
    with pytest.raises(RLOOError, match="GAE advantage"):
        build_policy_advantages(episodes, {0: raw[0]}, options)


def test_segments_and_complete_groups_are_not_interchangeable() -> None:
    rloo = RLOOOptions(critic_value_weight=1)
    gae = replace(rloo, mode="gae")
    run = _run(0.5)
    with pytest.raises(RLOOError, match="one nonempty segment"):
        prepare_episodes(((run, run),), (), gae, debug_validation=False)
    for partial in (replace(run, bootstrap_value=0.0), replace(run, history_prefix=(_Step(True),))):
        with pytest.raises(RLOOError, match="complete runs"):
            prepare_episodes(((run, partial),), (), rloo, debug_validation=False)
    for value in (float("inf"), float("nan"), -0.1, 1.1):
        with pytest.raises(RLOOError, match="boundary"):
            prepare_episodes(((replace(run, bootstrap_value=value),),), (), gae, debug_validation=False)


@pytest.mark.parametrize("entropy", [0.0, 1e-12])
@pytest.mark.parametrize("reduction", ["balancedByPhase", "perDecision"])
def test_zero_rloo_advantages_still_count_in_the_policy_denominators(entropy: float, reduction: PolicyReduction) -> None:
    options = RLOOOptions(
        critic_value_weight=1.0, advantage_norm_floor=0.01, combat_entropy_weight=entropy,
        policy_reduction=reduction, difference_weight=0.1,
    )
    # One run equals the mean of its two peers. Two more tie in a separate group.
    group = (_run(0.25), _run(0.5), _run(0.75))
    tie = tuple(replace(_run(0.5), steps=(_Step(True), _Step(False), _Step(False))) for _ in range(2))
    # A discarded run can still supply successor targets, never policy decisions.
    auxiliary = ((_Step(True, (1.0,)),),)
    episodes, ties, decisions = prepare_episodes((group, tie), auxiliary, options, debug_validation=False)
    assert ties == 1 and decisions == 8
    advantages = build_policy_advantages(episodes, {}, options)
    assert advantages[0][0] == pytest.approx(-sqrt(5 / 2))
    assert advantages[2][2] == pytest.approx(sqrt(3 / 2))
    scales = compute_policy_scales(episodes, options)
    if reduction == "balancedByPhase":
        assert scales.combat_policy == pytest.approx(0.5 / 3)
        assert scales.between_policy == pytest.approx(0.5 / 5)
    else:
        assert scales.combat_policy == scales.between_policy == 1 / 8
    assert not any(episodes[-1].choices)
    if not entropy:
        assert all(not any(episodes[i].choices) for i in (1, 3, 4))
