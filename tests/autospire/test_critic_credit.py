from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.rollouts.trajectory import NativeMilestones, act_floor_fractions
from autospire.training.critic_credit import (
    ActClearRates,
    CriticCreditStep,
    ValueWeights,
    adaptive_value_weights,
    conditional_to_marginal,
    conditional_to_marginal_numpy,
    conditional_to_marginal_torch,
    extract_credit_step_arrays,
    macro_step_gae_targets,
    macro_step_gae_targets_numpy,
    policy_advantages_v2,
    policy_advantages_v2_numpy,
    state_value,
    state_value_numpy,
    state_value_torch,
    terminal_return,
)


def test_act_floor_fractions_normalizes_and_saturates_on_boss_or_victory() -> None:
    mid_act1 = NativeMilestones(floors_by_act=(8, 0, 0), bosses_by_act=(0, 0, 0))
    assert act_floor_fractions(mid_act1) == pytest.approx((0.5, 0.0, 0.0))

    act2_after_boss1 = NativeMilestones(floors_by_act=(15, 4, 0), bosses_by_act=(1, 0, 0))
    assert act_floor_fractions(act2_after_boss1) == pytest.approx((1.0, 0.25, 0.0))

    act3_defeat = NativeMilestones(floors_by_act=(16, 16, 12), bosses_by_act=(1, 1, 0))
    assert act_floor_fractions(act3_defeat, victory=False) == pytest.approx((1.0, 1.0, 0.8))
    assert act_floor_fractions(act3_defeat, victory=True) == pytest.approx((1.0, 1.0, 1.0))


def test_act_clear_rates_window_reset_and_json_roundtrip() -> None:
    rates = ActClearRates.initial(window=3)
    assert rates.rates("ironclad") == (0.0, 0.0, 0.0)

    rates = rates.observe("ironclad", cleared_act1=False, cleared_act2=False, victory=False)
    rates = rates.observe("ironclad", cleared_act1=True, cleared_act2=False, victory=False)
    rates = rates.observe("ironclad", cleared_act1=True, cleared_act2=True, victory=False)
    rates = rates.observe("ironclad", cleared_act1=True, cleared_act2=True, victory=True)
    rates = rates.observe("silent", cleared_act1=True, cleared_act2=False, victory=False)

    # First ironclad observation was evicted by window=3.
    assert rates.rates("ironclad") == pytest.approx((1.0, 2.0 / 3.0, 1.0 / 3.0))
    assert rates.rates("silent") == pytest.approx((1.0, 0.0, 0.0))

    restored = ActClearRates.from_json(rates.to_json())
    assert restored == rates

    after_reset = restored.reset_character("ironclad")
    assert after_reset.rates("ironclad") == (0.0, 0.0, 0.0)
    assert after_reset.rates("silent") == pytest.approx((1.0, 0.0, 0.0))


def test_adaptive_value_weights_cold_intermediate_and_mature() -> None:
    cold = adaptive_value_weights(0.0, 0.0, 0.0)
    assert cold.boss == pytest.approx((0.25, 0.30, 0.45))
    assert cold.floor == pytest.approx((1.0, 1.0, 1.0))

    mid = adaptive_value_weights(0.45, 0.225, 0.25)
    assert mid.floor == pytest.approx((0.0, 0.5, 1.0 - 0.25 / 0.45))
    assert mid.boss == pytest.approx((0.135, 0.165, 0.70))

    mature = adaptive_value_weights(0.8, 0.6, 0.5)
    assert mature.boss == pytest.approx((0.02, 0.03, 0.95))
    assert mature.floor == pytest.approx((0.0, 0.0, 0.0))


def test_conditional_to_marginal_monotonicity_and_torch_parity() -> None:
    samples = [
        (0.6, 0.5, 0.4, 0),
        (0.6, 0.5, 0.4, 1),
        (0.6, 0.5, 0.4, 2),
        (0.0, 0.8, 0.9, 0),
        (1.0, 1.0, 1.0, 2),
    ]
    q_tensor = torch.tensor([[q1, q2, q3] for q1, q2, q3, _ in samples], dtype=torch.float32)
    acts_tensor = torch.tensor([act for _, _, _, act in samples], dtype=torch.long)
    p_tensor = conditional_to_marginal_torch(q_tensor, acts_tensor)

    for idx, (q1, q2, q3, act) in enumerate(samples):
        p1, p2, p3 = conditional_to_marginal(q1, q2, q3, act)
        assert 1.0 >= p1 >= p2 >= p3 >= 0.0
        assert p_tensor[idx].tolist() == pytest.approx([p1, p2, p3])


def test_state_value_torch_parity_differentiability_and_terminal_isomorphism() -> None:
    weights = adaptive_value_weights(0.2, 0.1, 0.05)
    q_probs = torch.tensor(
        [[0.7, 0.5, 0.3], [0.2, 0.6, 0.4], [0.9, 0.8, 0.5]],
        dtype=torch.float32,
        requires_grad=True,
    )
    acts = torch.tensor([0, 1, 2], dtype=torch.long)
    fracs = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    bw = torch.tensor(weights.boss, dtype=torch.float32)
    fw = torch.tensor(weights.floor, dtype=torch.float32)

    v_torch = state_value_torch(q_probs, acts, fracs, bw, fw, floor_scale=weights.floor_scale)
    for i in range(3):
        q1, q2, q3 = q_probs[i].detach().tolist()
        p = conditional_to_marginal(q1, q2, q3, int(acts[i].item()))
        v_scalar = state_value(p, int(acts[i].item()), float(fracs[i].item()), weights)
        assert v_torch[i].item() == pytest.approx(v_scalar, abs=1e-6)

    v_torch.sum().backward()
    assert q_probs.grad is not None
    assert torch.isfinite(q_probs.grad).all()
    # In act 0 all 3 heads contribute; in act 2 only q3 contributes.
    assert q_probs.grad[0].abs().min().item() > 0.0
    assert q_probs.grad[2, 2].item() > 0.0

    # Strict isomorphism with terminal_return when u == (0, 0, 0) and efficiency_penalty == 0.
    mature = ValueWeights(boss=(0.02, 0.03, 0.95), floor=(0.0, 0.0, 0.0), floor_scale=0.15)
    for bosses in ((False, False, False), (True, False, False), (True, True, False), (True, True, True)):
        p_term = (float(bosses[0]), float(bosses[1]), float(bosses[2]))
        assert state_value(p_term, 2, 0.5, mature) == pytest.approx(
            terminal_return(bosses, (1.0, 1.0, 0.5), 100, 1000, mature, efficiency_penalty=0.0)
        )

    # Efficiency penalty scales terminal_return linearly up to decision_budget.
    raw = terminal_return((True, True, True), (1.0, 1.0, 1.0), 0, 100, mature, efficiency_penalty=0.03)
    penalized = terminal_return((True, True, True), (1.0, 1.0, 1.0), 50, 100, mature, efficiency_penalty=0.03)
    assert raw == pytest.approx(1.0)
    assert penalized == pytest.approx(1.0 * (1.0 - 0.03 * 0.5))


def test_macro_step_gae_targets_mc_degeneration_masks_and_combat_inheritance() -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.2, False, battle=1, act=0),
        CriticCreditStep(0.4, False, battle=2, act=1),
        CriticCreditStep(0.5, True, battle=3, act=1),
    )
    q_frozen = (
        (0.2, 0.3, 0.4),
        (0.9, 0.9, 0.9),
        (0.1, 0.1, 0.1),
        (0.6, 0.5, 0.4),
        (0.8, 0.7, 0.5),
        (0.3, 0.2, 0.1),
    )
    boss_cleared = (True, False, False)

    # critic_lambda == 1.0 degenerates to exact hard MC for all steps.
    mc_t, masks = macro_step_gae_targets(steps, q_frozen, boss_cleared, critic_lambda=1.0)
    assert masks == (
        (True, True, False),
        (True, True, False),
        (True, True, False),
        (True, True, False),
        (False, True, False),
        (False, True, False),
    )
    for row in mc_t:
        assert row == pytest.approx((1.0, 0.0, 0.0))

    # critic_lambda == 0.5: combat steps inherit next active macro-step target without lambda decay.
    soft_t, _ = macro_step_gae_targets(steps, q_frozen, boss_cleared, critic_lambda=0.5)
    # Head 0 active macro-steps: i=0, i=3. T[3]=1.0, T[1]=T[2]=1.0, T[0]=0.5*0.6 + 0.5*1.0 = 0.8.
    assert [row[0] for row in soft_t] == pytest.approx([0.8, 1.0, 1.0, 1.0, 1.0, 1.0])
    # Head 1 active macro-steps: i=0, i=3, i=4.
    # T[5]=0.0, T[4]=0.0, T[3]=0.5*0.7 + 0.5*0.0=0.35, T[1]=T[2]=0.35, T[0]=0.5*0.5 + 0.5*0.35=0.425.
    assert [row[1] for row in soft_t] == pytest.approx([0.425, 0.35, 0.35, 0.35, 0.0, 0.0])


def test_policy_advantages_v2_degeneration_and_combat_gae() -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.325, False, battle=1, act=0),
        CriticCreditStep(0.65, False, battle=2, act=1),
        CriticCreditStep(0.7, True, battle=3, act=2),
    )
    v_frozen = (0.20, 0.25, 0.30, 0.40, 0.50, 0.60)
    terminal_y = 0.80
    rloo_adv = 0.15  # mean_other_y = 0.65, mean_other_y - v0 = 0.45

    adv = policy_advantages_v2(
        steps,
        v_frozen,
        terminal_y=terminal_y,
        rloo_advantage=rloo_adv,
        combat_lambda=0.5,
        progress_betas=(1.0, 0.75, 0.5, 0.0),
    )
    # Step 0 (score_before=0.0, bucket 0): beta=1.0 -> exact rloo_advantage = 0.15.
    assert adv[0] == pytest.approx(rloo_adv)
    # Step 1-2 (battle 1): delta2 = 0.40 - 0.30 = 0.10; delta1 = (0.30 - 0.25) + 0.5 * 0.10 = 0.10.
    assert adv[2] == pytest.approx(0.10)
    assert adv[1] == pytest.approx(0.10)
    # Step 3 (score_before=0.325, bucket 2): beta=0.5 -> (0.80 - 0.40) - 0.5 * 0.45 = 0.175.
    assert adv[3] == pytest.approx(0.175)
    # Step 4 (score_before=0.65, bucket 3): beta=0.0 -> pure causal residual 0.80 - 0.50 = 0.30.
    assert adv[4] == pytest.approx(0.30)
    # Step 5 (final combat step): terminal_y - v_frozen[5] = 0.80 - 0.60 = 0.20.
    assert adv[5] == pytest.approx(0.20)

    assert policy_advantages_v2((), (), terminal_y=0.0, rloo_advantage=0.0) == ()
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_v2((CriticCreditStep(0.0, False),), (), terminal_y=0.5, rloo_advantage=0.1)


@pytest.mark.parametrize("critic_lambda", [0.0, 0.5, 0.92, 1.0])
@pytest.mark.parametrize("combat_lambda", [0.0, 0.5, 0.95, 1.0])
def test_numpy_credit_functions_match_scalar_reference_strictly(
    critic_lambda: float, combat_lambda: float,
) -> None:
    rng = np.random.default_rng(1234)
    weights = adaptive_value_weights(0.25, 0.15, 0.05)
    progress_betas = (1.0, 0.75, 0.4, 0.1)

    scenarios: list[tuple[tuple[CriticCreditStep, ...], tuple[bool, bool, bool]]] = [
        # Empty episode
        ((), (False, False, False)),
        # Single combat step
        ((CriticCreditStep(0.02, True, battle=1, act=0, act_floor_fraction=0.1),), (True, False, False)),
        # Single non-combat step
        ((CriticCreditStep(0.6, False, battle=0, act=2, act_floor_fraction=0.8),), (True, True, True)),
        # Adjacent distinct battles + mixed acts + long single combat (256 steps)
        (
            tuple(
                CriticCreditStep(
                    score_before=float(s),
                    in_combat=bool(c),
                    battle=int(b),
                    act=int(a),
                    act_floor_fraction=float(f),
                )
                for s, c, b, a, f in zip(
                    np.linspace(0.0, 0.95, 320),
                    [False, True, True, True, True, False, True, False] * 8 + [True] * 256,
                    [0, 1, 1, 2, 2, 2, 3, 3] * 8 + [99] * 256,
                    np.sort(rng.integers(0, 3, size=320)),
                    rng.random(320),
                    strict=True,
                )
            ),
            (True, True, False),
        ),
        # Pure non-combat across all 3 acts
        (
            tuple(
                CriticCreditStep(float(i) / 30.0, False, battle=0, act=i // 10, act_floor_fraction=(i % 10) / 10.0)
                for i in range(30)
            ),
            (True, False, False),
        ),
    ]

    for steps, boss_cleared in scenarios:
        n = len(steps)
        q_arr = rng.uniform(0.01, 0.99, size=(n, 3)).astype(np.float64)
        q_tuples = tuple((float(row[0]), float(row[1]), float(row[2])) for row in q_arr)
        arr = extract_credit_step_arrays(steps)

        # 1. conditional_to_marginal_numpy
        p_np = conditional_to_marginal_numpy(q_arr, arr.act)
        p_ref = np.array(
            [conditional_to_marginal(q[0], q[1], q[2], s.act) for q, s in zip(q_tuples, steps, strict=True)],
            dtype=np.float64,
        ).reshape((n, 3))
        assert np.allclose(p_np, p_ref, rtol=0.0, atol=1e-15)

        # 2. state_value_numpy
        v_np = state_value_numpy(q_arr, arr.act, arr.act_floor_fraction, weights)
        v_ref = tuple(
            state_value(conditional_to_marginal(q[0], q[1], q[2], s.act), s.act, s.act_floor_fraction, weights)
            for q, s in zip(q_tuples, steps, strict=True)
        )
        assert np.allclose(v_np, np.asarray(v_ref, dtype=np.float64), rtol=0.0, atol=1e-15)

        # 3. macro_step_gae_targets_numpy
        t_np, m_np = macro_step_gae_targets_numpy(
            arr.act, arr.in_combat, q_arr, boss_cleared, critic_lambda=critic_lambda,
        )
        t_ref, m_ref = macro_step_gae_targets(steps, q_tuples, boss_cleared, critic_lambda=critic_lambda)
        assert np.allclose(t_np, np.asarray(t_ref, dtype=np.float64).reshape((n, 3)), rtol=0.0, atol=1e-14)
        assert np.array_equal(m_np, np.asarray(m_ref, dtype=np.bool_).reshape((n, 3)))

        # 4. policy_advantages_v2_numpy
        adv_np = policy_advantages_v2_numpy(
            arr.score_before, arr.in_combat, arr.battle, v_np,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        adv_ref = policy_advantages_v2(
            steps, v_ref,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        assert np.allclose(adv_np, np.asarray(adv_ref, dtype=np.float64), rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="one frozen Critic prediction"):
        macro_step_gae_targets_numpy(
            np.array([0], dtype=np.int64), np.array([False]), np.empty((0, 3)), (False, False, False),
        )
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_v2_numpy(
            np.array([0.0]), np.array([False]), np.array([0]), np.empty(0), terminal_y=0.5, rloo_advantage=0.1,
        )
