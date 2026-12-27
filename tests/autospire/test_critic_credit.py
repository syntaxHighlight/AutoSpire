from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.rollouts.trajectory import NativeMilestones, act_floor_fractions
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    ActClearRates,
    CriticCreditStep,
    ValueWeights,
    adaptive_value_weights,
    conditional_to_marginal_numpy,
    conditional_to_marginal_torch,
    extract_credit_step_arrays,
    macro_step_gae_targets_numpy,
    milestone_value_weights,
    policy_advantages_v2_numpy,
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


def test_act_clear_rates_window_per_ascension_and_json_roundtrip() -> None:
    rates = ActClearRates.initial(window=3)
    assert rates.rates("ironclad", 0) == (0.0, 0.0, 0.0)

    rates = rates.observe("ironclad", 0, cleared_act1=False, cleared_act2=False, victory=False)
    rates = rates.observe("ironclad", 0, cleared_act1=True, cleared_act2=False, victory=False)
    rates = rates.observe("ironclad", 0, cleared_act1=True, cleared_act2=True, victory=False)
    rates = rates.observe("ironclad", 0, cleared_act1=True, cleared_act2=True, victory=True)
    rates = rates.observe("ironclad", 1, cleared_act1=False, cleared_act2=False, victory=False)
    rates = rates.observe("silent", 0, cleared_act1=True, cleared_act2=False, victory=False)

    # First (ironclad, 0) observation was evicted by window=3; ascension 1 stays isolated.
    assert rates.rates("ironclad", 0) == pytest.approx((1.0, 2.0 / 3.0, 1.0 / 3.0))
    assert rates.rates("ironclad", 1) == pytest.approx((0.0, 0.0, 0.0))
    assert rates.rates("silent", 0) == pytest.approx((1.0, 0.0, 0.0))

    encoded = rates.to_json()
    assert isinstance(encoded["history"], dict)
    assert set(encoded["history"]) == {"ironclad:0", "ironclad:1", "silent:0"}
    restored = ActClearRates.from_json(encoded)
    assert restored == rates

    with pytest.raises(ValueError, match="<character>:<ascension>"):
        ActClearRates.from_json({"window": 3, "history": {"ironclad": [[True, False, False]]}})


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
    q_np = np.array([[q1, q2, q3] for q1, q2, q3, _ in samples], dtype=np.float64)
    acts_np = np.array([act for _, _, _, act in samples], dtype=np.int64)
    p_np = conditional_to_marginal_numpy(q_np, acts_np)

    q_tensor = torch.tensor(q_np, dtype=torch.float32)
    acts_tensor = torch.tensor(acts_np, dtype=torch.long)
    p_tensor = conditional_to_marginal_torch(q_tensor, acts_tensor)

    for idx in range(len(samples)):
        p1, p2, p3 = p_np[idx].tolist()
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
    v_np = state_value_numpy(
        q_probs.detach().numpy(), acts.numpy(), fracs.numpy(), weights,
    )
    assert v_torch.detach().tolist() == pytest.approx(v_np.tolist(), abs=1e-6)

    v_torch.sum().backward()
    assert q_probs.grad is not None
    assert torch.isfinite(q_probs.grad).all()
    # In act 0 all 3 heads contribute; in act 2 only q3 contributes.
    assert q_probs.grad[0].abs().min().item() > 0.0
    assert q_probs.grad[2, 2].item() > 0.0

    # Strict isomorphism with terminal_return when u == (0, 0, 0) and efficiency_penalty == 0.
    mature = ValueWeights(boss=(0.02, 0.03, 0.95), floor=(0.0, 0.0, 0.0), floor_scale=0.15)
    terminal_cases = (
        ((False, False, False), 0, (0.0, 0.0, 0.0)),
        ((True, False, False), 1, (1.0, 0.0, 0.0)),
        ((True, True, False), 2, (1.0, 1.0, 0.0)),
        ((True, True, True), 2, (1.0, 1.0, 1.0)),
    )
    for bosses, act, q_row in terminal_cases:
        v_term = state_value_numpy(
            np.array([q_row], dtype=np.float64),
            np.array([act], dtype=np.int64),
            np.array([0.5], dtype=np.float64),
            mature,
        )[0]
        assert v_term == pytest.approx(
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
    arr = extract_credit_step_arrays(steps)
    q_frozen = np.array(
        [
            [0.2, 0.3, 0.4],
            [0.9, 0.9, 0.9],
            [0.1, 0.1, 0.1],
            [0.6, 0.5, 0.4],
            [0.8, 0.7, 0.5],
            [0.3, 0.2, 0.1],
        ],
        dtype=np.float64,
    )
    boss_cleared = (True, False, False)

    # critic_lambda == 1.0 degenerates to exact hard MC for all steps.
    mc_t, masks = macro_step_gae_targets_numpy(arr.act, arr.in_combat, q_frozen, boss_cleared, critic_lambda=1.0)
    assert masks.tolist() == [
        [True, True, False],
        [True, True, False],
        [True, True, False],
        [True, True, False],
        [False, True, False],
        [False, True, False],
    ]
    for row in mc_t.tolist():
        assert row == pytest.approx([1.0, 0.0, 0.0])

    # critic_lambda == 0.5: combat steps inherit next active macro-step target without lambda decay.
    soft_t, _ = macro_step_gae_targets_numpy(arr.act, arr.in_combat, q_frozen, boss_cleared, critic_lambda=0.5)
    # Head 0 active macro-steps: i=0, i=3. T[3]=1.0, T[1]=T[2]=1.0, T[0]=0.5*0.6 + 0.5*1.0 = 0.8.
    assert soft_t[:, 0].tolist() == pytest.approx([0.8, 1.0, 1.0, 1.0, 1.0, 1.0])
    # Head 1 active macro-steps: i=0, i=3, i=4.
    # T[5]=0.0, T[4]=0.0, T[3]=0.5*0.7 + 0.5*0.0=0.35, T[1]=T[2]=0.35, T[0]=0.5*0.5 + 0.5*0.35=0.425.
    assert soft_t[:, 1].tolist() == pytest.approx([0.425, 0.35, 0.35, 0.35, 0.0, 0.0])


def test_policy_advantages_v2_degeneration_and_combat_gae() -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.325, False, battle=1, act=0),
        CriticCreditStep(0.65, False, battle=2, act=1),
        CriticCreditStep(0.7, True, battle=3, act=2),
    )
    arr = extract_credit_step_arrays(steps)
    v_frozen = np.array([0.20, 0.25, 0.30, 0.40, 0.50, 0.60], dtype=np.float64)
    terminal_y = 0.80
    rloo_adv = 0.15  # mean_other_y = 0.65, mean_other_y - v0 = 0.45

    adv = policy_advantages_v2_numpy(
        arr.score_before,
        arr.in_combat,
        arr.battle,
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

    empty = extract_credit_step_arrays(())
    assert policy_advantages_v2_numpy(
        empty.score_before, empty.in_combat, empty.battle, np.empty(0, dtype=np.float64),
        terminal_y=0.0, rloo_advantage=0.0,
    ).size == 0
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_v2_numpy(
            np.array([0.0]), np.array([False]), np.array([0]), np.empty(0, dtype=np.float64),
            terminal_y=0.5, rloo_advantage=0.1,
        )


def _ref_conditional_to_marginal(q1: float, q2: float, q3: float, act: int) -> tuple[float, float, float]:
    p1 = 1.0 if act >= 1 else q1
    p2 = 1.0 if act >= 2 else p1 * q2
    return (p1, p2, p2 * q3)


def _ref_state_value(
    q: tuple[float, float, float], act: int, frac: float, weights: ValueWeights,
) -> float:
    p = _ref_conditional_to_marginal(q[0], q[1], q[2], act)
    f = tuple(1.0 if i < act else (frac + (1.0 - frac) * p[i] if i == act else p[i]) for i in range(3))
    num = sum(w * pv for w, pv in zip(weights.boss, p, strict=True)) + weights.floor_scale * sum(
        u * fv for u, fv in zip(weights.floor, f, strict=True)
    )
    return num / (1.0 + weights.floor_scale * sum(weights.floor))


def _ref_macro_step_gae_targets(
    steps: tuple[CriticCreditStep, ...],
    q_frozen: tuple[tuple[float, float, float], ...],
    boss_cleared: tuple[bool, bool, bool],
    critic_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(steps)
    targets = np.zeros((n, 3), dtype=np.float64)
    masks = np.zeros((n, 3), dtype=np.bool_)
    for i, s in enumerate(steps):
        masks[i, 0] = s.act == 0
        masks[i, 1] = s.act <= 1 and boss_cleared[0]
        masks[i, 2] = boss_cleared[1]
    for h in range(3):
        outcome = float(boss_cleared[h])
        next_t = outcome
        q_next = 0.0
        has_future_macro = False
        for i in range(n - 1, -1, -1):
            if critic_lambda == 1.0:
                targets[i, h] = outcome
            elif not steps[i].in_combat and masks[i, h]:
                t = next_t if not has_future_macro else min(max((1.0 - critic_lambda) * q_next + critic_lambda * next_t, 0.0), 1.0)
                targets[i, h] = t
                next_t = t
                q_next = q_frozen[i][h]
                has_future_macro = True
            else:
                targets[i, h] = next_t
    return targets, masks


def _ref_policy_advantages_v2(
    steps: tuple[CriticCreditStep, ...],
    v_frozen: tuple[float, ...],
    *,
    terminal_y: float,
    rloo_advantage: float,
    combat_lambda: float,
    progress_betas: tuple[float, float, float, float],
) -> np.ndarray:
    n = len(steps)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    mean_other_y = terminal_y - rloo_advantage
    v0 = v_frozen[0]
    adv = np.empty(n, dtype=np.float64)
    gae = 0.0
    for i in range(n - 1, -1, -1):
        s = steps[i]
        if s.in_combat:
            next_v = v_frozen[i + 1] if i + 1 < n else terminal_y
            cont = i + 1 < n and steps[i + 1].in_combat and steps[i + 1].battle == s.battle
            gae = (next_v - v_frozen[i]) + (combat_lambda * gae if cont else 0.0)
            adv[i] = gae
        else:
            gae = 0.0
            bucket = sum(s.score_before >= edge for edge in PROGRESS_BUCKET_EDGES)
            adv[i] = (terminal_y - v_frozen[i]) - progress_betas[bucket] * (mean_other_y - v0)
    return adv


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
            [_ref_conditional_to_marginal(q[0], q[1], q[2], s.act) for q, s in zip(q_tuples, steps, strict=True)],
            dtype=np.float64,
        ).reshape((n, 3))
        assert np.allclose(p_np, p_ref, rtol=0.0, atol=1e-15)

        # 2. state_value_numpy
        v_np = state_value_numpy(q_arr, arr.act, arr.act_floor_fraction, weights)
        v_ref = tuple(
            _ref_state_value(q, s.act, s.act_floor_fraction, weights)
            for q, s in zip(q_tuples, steps, strict=True)
        )
        assert np.allclose(v_np, np.asarray(v_ref, dtype=np.float64), rtol=0.0, atol=1e-15)

        # 3. macro_step_gae_targets_numpy
        t_np, m_np = macro_step_gae_targets_numpy(
            arr.act, arr.in_combat, q_arr, boss_cleared, critic_lambda=critic_lambda,
        )
        t_ref, m_ref = _ref_macro_step_gae_targets(steps, q_tuples, boss_cleared, critic_lambda=critic_lambda)
        assert np.allclose(t_np, t_ref, rtol=0.0, atol=1e-14)
        assert np.array_equal(m_np, m_ref)

        # 4. policy_advantages_v2_numpy
        adv_np = policy_advantages_v2_numpy(
            arr.score_before, arr.in_combat, arr.battle, v_np,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        adv_ref = _ref_policy_advantages_v2(
            steps, v_ref,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        assert np.allclose(adv_np, adv_ref, rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="one frozen Critic prediction"):
        macro_step_gae_targets_numpy(
            np.array([0], dtype=np.int64), np.array([False]), np.empty((0, 3)), (False, False, False),
        )
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_v2_numpy(
            np.array([0.0]), np.array([False]), np.array([0]), np.empty(0), terminal_y=0.5, rloo_advantage=0.1,
        )


def test_policy_advantages_combat_terminal_mix_interpolates_and_preserves_between_combat() -> None:
    scores = np.array([0.02, 0.04, 0.08, 0.25, 0.60], dtype=np.float64)
    in_combat = np.array([True, True, False, True, False], dtype=np.bool_)
    battle = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    v_frozen = np.array([0.30, 0.35, 0.42, 0.50, 0.65], dtype=np.float64)
    progress_betas = (0.4, 0.3, 0.2, 0.1)

    adv_gae = policy_advantages_v2_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=0.0, progress_betas=progress_betas,
    )
    adv_mc = policy_advantages_v2_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=1.0, progress_betas=progress_betas,
    )
    # Mix=1.0 must be invariant to combat_lambda and equal the zero-bootstrap MC+RLOO advantage everywhere.
    adv_mc_lam0 = policy_advantages_v2_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.0,
        combat_terminal_mix=1.0, progress_betas=progress_betas,
    )
    assert np.allclose(adv_mc, adv_mc_lam0, rtol=0.0, atol=1e-15)
    assert np.allclose(adv_gae[~in_combat], adv_mc[~in_combat], rtol=0.0, atol=1e-15)
    assert not np.allclose(adv_gae[in_combat], adv_mc[in_combat])

    alpha = 0.15
    adv_mix = policy_advantages_v2_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=alpha, progress_betas=progress_betas,
    )
    expected = np.where(in_combat, (1.0 - alpha) * adv_gae + alpha * adv_mc, adv_gae)
    assert np.allclose(adv_mix, expected, rtol=0.0, atol=1e-14)

    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="combat_terminal_mix"):
            policy_advantages_v2_numpy(
                scores, in_combat, battle, v_frozen,
                terminal_y=1.0, rloo_advantage=0.25, combat_terminal_mix=bad,
            )


def test_milestone_value_weights_stationary_and_pure_victory_modes() -> None:
    std_single = milestone_value_weights(pure_victory=False, dual_boss=False)
    assert std_single.boss == pytest.approx((0.03, 0.07, 0.90))
    assert std_single.floor == pytest.approx((1.0, 1.0, 1.0))
    assert std_single.floor_scale == pytest.approx(0.02)

    std_dual = milestone_value_weights(pure_victory=False, dual_boss=True)
    assert std_dual.boss == pytest.approx((0.03, 0.07, 0.18, 0.72))
    assert std_dual.floor == pytest.approx((1.0, 1.0, 1.0))
    assert std_dual.floor_scale == pytest.approx(0.02)

    pure_single = milestone_value_weights(pure_victory=True, dual_boss=False)
    assert pure_single.boss == pytest.approx((0.0, 0.0, 1.0))
    assert pure_single.floor == pytest.approx((0.0, 0.0, 0.0))
    assert pure_single.floor_scale == 0.0

    pure_dual = milestone_value_weights(pure_victory=True, dual_boss=True)
    assert pure_dual.boss == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert pure_dual.floor == pytest.approx((0.0, 0.0, 0.0))
    assert pure_dual.floor_scale == 0.0


def test_four_head_conditional_to_marginal_monotonicity_dual_boss_and_torch_parity() -> None:
    q_np = np.array(
        [
            [0.6, 0.5, 0.4, 0.3],
            [0.6, 0.5, 0.4, 0.3],
            [0.6, 0.5, 0.4, 0.3],
            [0.6, 0.5, 0.4, 0.3],
            [0.0, 0.8, 0.9, 0.7],
        ],
        dtype=np.float64,
    )
    acts_np = np.array([0, 1, 2, 3, 0], dtype=np.int64)

    # A10 dual boss: p4 = p3 * q4, strictly monotonic 1 >= p1 >= p2 >= p3 >= p4 >= 0.
    p_dual_np = conditional_to_marginal_numpy(q_np, acts_np, dual_boss=True)
    p_dual_torch = conditional_to_marginal_torch(
        torch.tensor(q_np, dtype=torch.float32),
        torch.tensor(acts_np, dtype=torch.long),
        dual_boss=True,
    )
    for idx in range(len(acts_np)):
        p1, p2, p3, p4 = p_dual_np[idx].tolist()
        assert 1.0 >= p1 >= p2 >= p3 >= p4 >= 0.0
        assert p4 == pytest.approx(p3 * q_np[idx, 3])
        assert p_dual_torch[idx].tolist() == pytest.approx([p1, p2, p3, p4], abs=1e-6)
    # Act 3 (past first Act 3 boss): p3 = 1.0, p4 = q4.
    assert p_dual_np[3].tolist() == pytest.approx([1.0, 1.0, 1.0, 0.3])

    # A0-A9 single boss: p4 == p3 identically, zero gradient wrt q4.
    q_t = torch.tensor(q_np[:3], dtype=torch.float32, requires_grad=True)
    acts_t = torch.tensor(acts_np[:3], dtype=torch.long)
    p_single_np = conditional_to_marginal_numpy(q_np[:3], acts_np[:3], dual_boss=False)
    p_single_t = conditional_to_marginal_torch(q_t, acts_t, dual_boss=False)
    assert np.allclose(p_single_np[:, 3], p_single_np[:, 2])
    assert np.allclose(p_single_t.detach().numpy(), p_single_np, atol=1e-6)
    p_single_t.sum().backward()
    assert q_t.grad is not None
    assert torch.all(q_t.grad[:, 3] == 0.0)

    # Mixed-ascension batch via per-row dual_boss mask.
    mixed_mask = np.array([False, True, False], dtype=np.bool_)
    p_mixed_np = conditional_to_marginal_numpy(q_np[:3], acts_np[:3], dual_boss=mixed_mask)
    p_mixed_t = conditional_to_marginal_torch(
        torch.tensor(q_np[:3], dtype=torch.float32),
        acts_t,
        dual_boss=torch.tensor(mixed_mask),
    )
    assert p_mixed_np[0].tolist() == pytest.approx(p_single_np[0].tolist())
    assert p_mixed_np[1].tolist() == pytest.approx(p_dual_np[1].tolist())
    assert p_mixed_np[2].tolist() == pytest.approx(p_single_np[2].tolist())
    assert np.allclose(p_mixed_t.numpy(), p_mixed_np, atol=1e-6)


def test_four_head_a10_ladder_zero_efficiency_penalty_and_strict_isomorphism() -> None:
    w_std = milestone_value_weights(pure_victory=False, dual_boss=True)
    w_pure = milestone_value_weights(pure_victory=True, dual_boss=True)

    # Default efficiency_penalty is 0.0: decision count does not bias normal terminal returns.
    r_fast = terminal_return((True, True, True, True), (1.0, 1.0, 1.0), 100, 1500, w_std)
    r_slow = terminal_return((True, True, True, True), (1.0, 1.0, 1.0), 1400, 1500, w_std)
    assert r_fast == pytest.approx(1.0)
    assert r_slow == pytest.approx(1.0)

    # Strict 5-step A10 milestone ladder: die Act1 < boss1 < boss2 < act3_boss1 < victory.
    ladder_cases = (
        ((False, False, False, False), 0, 0.5, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
        ((True, False, False, False), 1, 0.25, (1.0, 0.25, 0.0), (1.0, 0.0, 0.0, 0.0)),
        ((True, True, False, False), 2, 0.4, (1.0, 1.0, 0.4), (1.0, 1.0, 0.0, 0.0)),
        ((True, True, True, False), 2, 1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 0.0)),
        ((True, True, True, True), 2, 1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0)),
    )
    std_returns: list[float] = []
    for bosses, act, frac, final_floors, q_row in ladder_cases:
        y_std = terminal_return(bosses, final_floors, 400, 1500, w_std)
        v_np = state_value_numpy(
            np.array([q_row], dtype=np.float64),
            np.array([act], dtype=np.int64),
            np.array([frac], dtype=np.float64),
            w_std,
            dual_boss=True,
        )[0]
        v_torch = state_value_torch(
            torch.tensor([q_row], dtype=torch.float32),
            torch.tensor([act], dtype=torch.long),
            torch.tensor([frac], dtype=torch.float32),
            torch.tensor(w_std.boss, dtype=torch.float32),
            torch.tensor(w_std.floor, dtype=torch.float32),
            floor_scale=w_std.floor_scale,
            dual_boss=True,
        ).item()
        assert v_np == pytest.approx(y_std, abs=1e-12)
        assert v_torch == pytest.approx(y_std, abs=1e-6)
        std_returns.append(y_std)

        # pure_victory mode: 1.0 iff victory, 0.0 otherwise (even after Act 3 first boss).
        y_pure = terminal_return(bosses, final_floors, 400, 1500, w_pure)
        v_pure_np = state_value_numpy(
            np.array([q_row], dtype=np.float64),
            np.array([act], dtype=np.int64),
            np.array([frac], dtype=np.float64),
            w_pure,
            dual_boss=True,
        )[0]
        expected_pure = 1.0 if bosses[3] else 0.0
        assert y_pure == pytest.approx(expected_pure)
        assert v_pure_np == pytest.approx(expected_pure)

    assert all(a < b for a, b in zip(std_returns, std_returns[1:], strict=False))
    assert std_returns[-1] == pytest.approx(1.0)

    # A0-A9 single-boss with a 4-head Critic: q4 has zero effect on state_value and matches terminal_return.
    w_a9 = milestone_value_weights(pure_victory=False, dual_boss=False)
    q_a9_low = np.array([[0.7, 0.5, 0.4, 0.01]], dtype=np.float64)
    q_a9_high = np.array([[0.7, 0.5, 0.4, 0.99]], dtype=np.float64)
    v_low = state_value_numpy(q_a9_low, np.array([0]), np.array([0.2]), w_a9, dual_boss=False)[0]
    v_high = state_value_numpy(q_a9_high, np.array([0]), np.array([0.2]), w_a9, dual_boss=False)[0]
    v_3head = state_value_numpy(q_a9_low[:, :3], np.array([0]), np.array([0.2]), w_a9)[0]
    assert v_low == pytest.approx(v_high, abs=1e-15)
    assert v_low == pytest.approx(v_3head, abs=1e-15)


@pytest.mark.parametrize("critic_lambda", [0.5, 0.95, 1.0])
def test_four_head_macro_step_gae_targets_a0_a9_mask_and_a10_strict_conditional(
    critic_lambda: float,
) -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, act=0),
        CriticCreditStep(0.1, True, battle=1, act=0),
        CriticCreditStep(0.2, False, battle=1, act=1),
        CriticCreditStep(0.4, False, battle=2, act=2),
        CriticCreditStep(0.6, True, battle=3, act=2),
        CriticCreditStep(0.8, False, battle=3, act=2),
    )
    arr = extract_credit_step_arrays(steps)
    q_frozen = np.array(
        [
            [0.2, 0.3, 0.4, 0.5],
            [0.9, 0.9, 0.9, 0.9],
            [0.6, 0.5, 0.4, 0.6],
            [0.8, 0.7, 0.6, 0.7],
            [0.3, 0.2, 0.1, 0.4],
            [0.7, 0.6, 0.5, 0.8],
        ],
        dtype=np.float64,
    )

    # A0-A9 (dual_boss=False): q4 mask is identically False even on a victory.
    _, masks_a9 = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, (True, True, True, True),
        critic_lambda=critic_lambda, dual_boss=False,
    )
    assert masks_a9.shape == (6, 4)
    assert not bool(masks_a9[:, 3].any())
    assert masks_a9[:, 0].tolist() == [True, True, False, False, False, False]
    assert masks_a9[:, 1].tolist() == [True, True, True, False, False, False]
    assert masks_a9[:, 2].tolist() == [True] * 6

    # A10 died on Act 3 Boss 1: q3 active, q4 strictly masked out.
    _, masks_a10_b1_fail = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, (True, True, False, False),
        critic_lambda=critic_lambda, dual_boss=True,
    )
    assert bool(masks_a10_b1_fail[:, 2].all())
    assert not bool(masks_a10_b1_fail[:, 3].any())

    # A10 cleared Act 3 Boss 1, lost Boss 2: all 4 heads active on their conditional domains.
    targets_a10, masks_a10 = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, (True, True, True, False),
        critic_lambda=critic_lambda, dual_boss=True,
    )
    assert bool(masks_a10[:, 3].all())
    if critic_lambda == 1.0:
        assert np.allclose(targets_a10[:, 3], 0.0)
    elif critic_lambda == 0.5:
        # Active non-combat indices for head 3: 0, 2, 3, 5.
        # T[5]=0.0, T[4]=0.0, T[3]=0.5*0.8 + 0.5*0.0=0.4,
        # T[2]=0.5*0.7 + 0.5*0.4=0.55, T[1]=0.55, T[0]=0.5*0.6 + 0.5*0.55=0.575.
        assert targets_a10[:, 3].tolist() == pytest.approx([0.575, 0.55, 0.55, 0.4, 0.0, 0.0])
