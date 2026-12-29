"""Route B credit and phase weighting across full same-seed groups."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pytest

from autospire.representation.critic_inputs import CriticInputs
from autospire.training.critic_credit import (
    CriticCreditStep,
)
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


def test_training_defaults_keep_critic_active_with_independent_clipping() -> None:
    options = RLOOOptions.from_config({})
    assert (options.max_grad_norm, options.critic_max_grad_norm) == (1.2, 1.5)
    assert options.combat_lambda == 0.985
    assert options.between_causal_beta == 0.25


def test_rloo_uses_peer_returns_and_terminal_y_for_the_critic() -> None:
    options = RLOOOptions()
    group = (_run(0), _run(1), _run(1))
    tie = (_run(0), _run(0))
    episodes, ties, decisions = prepare_episodes((group, tie), options, debug_validation=False)
    assert (ties, decisions) == (1, 10)
    qualified = list(episodes)
    assert len(qualified) == 5
    assert [e.advantage for e in qualified] == pytest.approx([-1, 0.5, 0.5, 0, 0])
    assert qualified[1].critic is not None
    assert qualified[1].critic.terminal_y == 1
    assert qualified[1].critic.mean_other_y == 0.5
    assert all(e.policy_signal and e.choices == (True, False, True) for e in qualified)
    assert qualified[-1].critic is not None
    assert qualified[-1].critic.terminal_y == 0


def test_zero_advantage_choices_remain_in_denominators_and_all_zero_round_is_finite() -> None:
    options = RLOOOptions()
    group = (_run(0), _run(1))
    tie = tuple(replace(_run(0), steps=(_Step(True), _Step(False), _Step(False))) for _ in range(2))
    episodes, ties, decisions = prepare_episodes((group, tie), options, debug_validation=False)
    assert ties == 1 and decisions == 6
    raw = {e.index: (e.advantage, 0.0, 0.0) for e in episodes}
    advantages = build_policy_advantage_arrays(episodes, raw)
    # Per-domain RMS: between-combat choices are [-1, +1, 0, 0] -> rms = sqrt(2/4) = 1/sqrt(2).
    assert float(advantages[0][0]) == pytest.approx(-sqrt(2))
    scales = compute_policy_scales(episodes, options)
    assert scales.combat_policy == pytest.approx(0.65 / 2)
    assert scales.between_policy == pytest.approx(0.35 / 4)
    assert scales.combat_entropy == pytest.approx(0.0025 / 2)
    assert scales.between_entropy == pytest.approx(0.006 / 4)
    all_zero = build_policy_advantage_arrays(episodes[2:], raw)
    for values in all_zero.values():
        assert values.dtype == np.float32 and np.all(values == 0)
    with pytest.raises(RLOOError, match="advantage per settled step"):
        build_policy_advantage_arrays(episodes, {0: raw[0]})


def test_group_requires_a_finite_peer_for_leave_one_out_credit() -> None:
    options = RLOOOptions()
    for group in ((_run(0.5),), (_run(0.5), _run(float("nan")))):
        with pytest.raises(RLOOError, match="at least two finite"):
            prepare_episodes((group,), options, debug_validation=False)


def test_round_rms_normalizes_each_domain_across_characters_excluding_forced_steps() -> None:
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
    scaled = build_policy_advantage_arrays(episodes, raw)
    between_rms = sqrt(0.56 / 4)
    combat_rms = sqrt(0.84 / 4)
    assert scaled[0][2] == pytest.approx(-0.1 / combat_rms)
    assert scaled[3][0] == pytest.approx(0.6 / between_rms)


def test_partial_progress_is_not_a_terminal_label() -> None:
    with pytest.raises(RLOOError, match="binary"):
        prepare_episodes(((_run(1.0), _run(0.31)),), RLOOOptions(), debug_validation=False)
