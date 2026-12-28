from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.rollouts.trajectory import (
    PROGRESS_MAX_POINTS_ASCENSION_10,
    PROGRESS_MAX_POINTS_STANDARD,
    LiveArchiveError,
    NativeMilestones,
    act_floor_fractions,
    native_score,
)
from autospire.training._support import _cpu_snapshot, _snapshot_device_group
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    CriticCreditStep,
    ValueWeights,
    combat_gae_numpy,
    conditional_to_marginal_numpy,
    conditional_to_marginal_torch,
    extract_credit_step_arrays,
    macro_step_gae_targets_numpy,
    milestone_value_weights,
    policy_advantages_numpy,
    state_value_numpy,
    state_value_torch,
    terminal_return,
)
from autospire.training.rloo_math import (
    CriticEpisodeData,
    PreparedEpisode,
    RLOOOptions,
    build_policy_advantage_arrays,
    compute_policy_scales,
)


def test_act_floor_fractions_normalizes_and_saturates_on_boss_or_victory() -> None:
    mid_act1 = NativeMilestones(floors_by_act=(8, 0, 0), bosses_by_act=(0, 0, 0))
    assert act_floor_fractions(mid_act1) == pytest.approx((0.5, 0.0, 0.0))

    act2_after_boss1 = NativeMilestones(floors_by_act=(15, 4, 0), bosses_by_act=(1, 0, 0))
    assert act_floor_fractions(act2_after_boss1) == pytest.approx((1.0, 0.25, 0.0))

    act3_defeat = NativeMilestones(floors_by_act=(16, 16, 12), bosses_by_act=(1, 1, 0))
    assert act_floor_fractions(act3_defeat, victory=False) == pytest.approx((1.0, 1.0, 0.8))
    assert act_floor_fractions(act3_defeat, victory=True) == pytest.approx((1.0, 1.0, 1.0))


def test_three_head_credit_functions_are_rejected() -> None:
    q3_np = np.array([[0.6, 0.5, 0.4]], dtype=np.float64)
    q3_t = torch.tensor(q3_np, dtype=torch.float32)
    acts_np = np.array([0], dtype=np.int64)
    acts_t = torch.tensor([0], dtype=torch.long)
    w = milestone_value_weights(pure_victory=False, dual_boss=False)

    with pytest.raises(ValueError, match="Expected 4 conditional probability heads"):
        conditional_to_marginal_numpy(q3_np, acts_np)
    with pytest.raises(ValueError, match="Expected 4 conditional probability heads"):
        conditional_to_marginal_torch(q3_t, acts_t)
    with pytest.raises(ValueError, match="Expected 4 conditional probability heads"):
        state_value_numpy(q3_np, acts_np, np.array([0.5]), w)
    with pytest.raises(ValueError, match="Expected 4 conditional probability heads"):
        state_value_torch(
            q3_t, acts_t, torch.tensor([0.5]),
            torch.tensor(w.boss, dtype=torch.float32),
            torch.tensor(w.floor, dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="4-head frozen Critic"):
        macro_step_gae_targets_numpy(acts_np, np.array([False]), q3_np, (False, False, False, False))


def test_state_value_torch_parity_differentiability_and_terminal_isomorphism() -> None:
    weights = milestone_value_weights(pure_victory=False, dual_boss=True)
    q_probs = torch.tensor(
        [[0.7, 0.5, 0.3, 0.4], [0.2, 0.6, 0.4, 0.5], [0.9, 0.8, 0.5, 0.6], [0.9, 0.8, 0.5, 0.7]],
        dtype=torch.float32,
        requires_grad=True,
    )
    acts = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    fracs = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float32)
    bw = torch.tensor(weights.boss, dtype=torch.float32)
    fw = torch.tensor(weights.floor, dtype=torch.float32)

    v_torch = state_value_torch(q_probs, acts, fracs, bw, fw, floor_scale=weights.floor_scale, dual_boss=True)
    v_np = state_value_numpy(
        q_probs.detach().numpy(), acts.numpy(), fracs.numpy(), weights, dual_boss=True,
    )
    assert v_torch.detach().tolist() == pytest.approx(v_np.tolist(), abs=1e-6)

    v_torch.sum().backward()
    assert q_probs.grad is not None
    assert torch.isfinite(q_probs.grad).all()
    # In act 0 all 4 heads contribute; in act 3 (post-Act3-Boss1) only q4 contributes.
    assert q_probs.grad[0].abs().min().item() > 0.0
    assert q_probs.grad[3, :3].abs().max().item() == 0.0
    assert q_probs.grad[3, 3].item() > 0.0

    # Strict isomorphism with terminal_return when u == (0, 0, 0) and efficiency_penalty == 0.
    mature = ValueWeights(boss=(0.02, 0.03, 0.15, 0.80), floor=(0.0, 0.0, 0.0), floor_scale=0.0)
    terminal_cases = (
        ((False, False, False, False), 0, (0.0, 0.0, 0.0, 0.0)),
        ((True, False, False, False), 1, (1.0, 0.0, 0.0, 0.0)),
        ((True, True, False, False), 2, (1.0, 1.0, 0.0, 0.0)),
        ((True, True, True, False), 3, (1.0, 1.0, 1.0, 0.0)),
        ((True, True, True, True), 3, (1.0, 1.0, 1.0, 1.0)),
    )
    for bosses, act, q_row in terminal_cases:
        v_term = state_value_numpy(
            np.array([q_row], dtype=np.float64),
            np.array([act], dtype=np.int64),
            np.array([0.5], dtype=np.float64),
            mature,
            dual_boss=True,
        )[0]
        assert v_term == pytest.approx(
            terminal_return(bosses, (1.0, 1.0, 0.5), 100, 1000, mature, efficiency_penalty=0.0)
        )

    # Efficiency penalty scales terminal_return linearly up to decision_budget.
    raw = terminal_return((True, True, True, True), (1.0, 1.0, 1.0), 0, 100, mature, efficiency_penalty=0.03)
    penalized = terminal_return((True, True, True, True), (1.0, 1.0, 1.0), 50, 100, mature, efficiency_penalty=0.03)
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
            [0.2, 0.3, 0.4, 0.5],
            [0.9, 0.9, 0.9, 0.9],
            [0.1, 0.1, 0.1, 0.1],
            [0.6, 0.5, 0.4, 0.5],
            [0.8, 0.7, 0.5, 0.6],
            [0.3, 0.2, 0.1, 0.2],
        ],
        dtype=np.float64,
    )
    boss_cleared = (True, False, False, False)

    # critic_lambda == 1.0 degenerates to exact hard MC for all steps.
    mc_t, masks = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, boss_cleared, critic_lambda=1.0, dual_boss=True,
    )
    assert masks.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [True, True, False, False],
        [True, True, False, False],
        [False, True, False, False],
        [False, True, False, False],
    ]
    for row in mc_t.tolist():
        assert row == pytest.approx([1.0, 0.0, 0.0, 0.0])

    # critic_lambda == 0.5: combat steps inherit next active macro-step target without lambda decay.
    soft_t, _ = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, boss_cleared, critic_lambda=0.5, dual_boss=True,
    )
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

    adv = policy_advantages_numpy(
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
    assert policy_advantages_numpy(
        empty.score_before, empty.in_combat, empty.battle, np.empty(0, dtype=np.float64),
        terminal_y=0.0, rloo_advantage=0.0,
    ).size == 0
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_numpy(
            np.array([0.0]), np.array([False]), np.array([0]), np.empty(0, dtype=np.float64),
            terminal_y=0.5, rloo_advantage=0.1,
        )


def _ref_conditional_to_marginal_4(
    q1: float, q2: float, q3: float, q4: float, act: int, *, dual_boss: bool,
) -> tuple[float, float, float, float]:
    p1 = 1.0 if act >= 1 else q1
    p2 = 1.0 if act >= 2 else p1 * q2
    p3 = 1.0 if act >= 3 else p2 * q3
    p4 = p3 * q4 if dual_boss else p3
    return (p1, p2, p3, p4)


def _ref_state_value_4(
    q: tuple[float, float, float, float], act: int, frac: float, weights: ValueWeights, *, dual_boss: bool,
) -> float:
    p = _ref_conditional_to_marginal_4(q[0], q[1], q[2], q[3], act, dual_boss=dual_boss)
    f = tuple(1.0 if i < act else (frac + (1.0 - frac) * p[i] if i == act else p[i]) for i in range(3))
    w = weights.boss if len(weights.boss) == 4 else (weights.boss[0], weights.boss[1], 0.0, weights.boss[2])
    num = sum(wi * pv for wi, pv in zip(w, p, strict=True)) + weights.floor_scale * sum(
        u * fv for u, fv in zip(weights.floor, f, strict=True)
    )
    return num / (1.0 + weights.floor_scale * sum(weights.floor))


def _ref_macro_step_gae_targets_4(
    steps: tuple[CriticCreditStep, ...],
    q_frozen: tuple[tuple[float, float, float, float], ...],
    boss_cleared: tuple[bool, bool, bool, bool],
    critic_lambda: float,
    *,
    dual_boss: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(steps)
    targets = np.zeros((n, 4), dtype=np.float64)
    masks = np.zeros((n, 4), dtype=np.bool_)
    for i, s in enumerate(steps):
        masks[i, 0] = s.act == 0
        masks[i, 1] = s.act <= 1 and boss_cleared[0]
        masks[i, 2] = s.act <= 2 and boss_cleared[1]
        masks[i, 3] = boss_cleared[2] and dual_boss
    for h in range(4):
        outcome = float(boss_cleared[h])
        next_t = outcome
        q_next = 0.0
        has_future_macro = False
        for i in range(n - 1, -1, -1):
            if h == 3 or critic_lambda == 1.0:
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
    weights = milestone_value_weights(pure_victory=False, dual_boss=True)
    progress_betas = (1.0, 0.75, 0.4, 0.1)

    scenarios: list[tuple[tuple[CriticCreditStep, ...], tuple[bool, bool, bool, bool]]] = [
        # Empty episode
        ((), (False, False, False, False)),
        # Single combat step
        ((CriticCreditStep(0.02, True, battle=1, act=0, act_floor_fraction=0.1),), (True, False, False, False)),
        # Single non-combat step
        ((CriticCreditStep(0.6, False, battle=0, act=2, act_floor_fraction=0.8),), (True, True, True, True)),
        # Adjacent distinct battles + mixed acts (including act=3 A10 inter-boss) + long single combat (256 steps)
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
                    np.sort(rng.integers(0, 4, size=320)),
                    rng.random(320),
                    strict=True,
                )
            ),
            (True, True, True, False),
        ),
        # Pure non-combat across all 3 acts
        (
            tuple(
                CriticCreditStep(float(i) / 30.0, False, battle=0, act=i // 10, act_floor_fraction=(i % 10) / 10.0)
                for i in range(30)
            ),
            (True, False, False, False),
        ),
    ]

    for steps, boss_cleared in scenarios:
        n = len(steps)
        q_arr = rng.uniform(0.01, 0.99, size=(n, 4)).astype(np.float64)
        q_tuples = tuple((float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in q_arr)
        arr = extract_credit_step_arrays(steps)

        # 1. conditional_to_marginal_numpy
        p_np = conditional_to_marginal_numpy(q_arr, arr.act, dual_boss=True)
        p_ref = np.array(
            [
                _ref_conditional_to_marginal_4(q[0], q[1], q[2], q[3], s.act, dual_boss=True)
                for q, s in zip(q_tuples, steps, strict=True)
            ],
            dtype=np.float64,
        ).reshape((n, 4))
        assert np.allclose(p_np, p_ref, rtol=0.0, atol=1e-15)

        # 2. state_value_numpy
        v_np = state_value_numpy(q_arr, arr.act, arr.act_floor_fraction, weights, dual_boss=True)
        v_ref = tuple(
            _ref_state_value_4(q, s.act, s.act_floor_fraction, weights, dual_boss=True)
            for q, s in zip(q_tuples, steps, strict=True)
        )
        assert np.allclose(v_np, np.asarray(v_ref, dtype=np.float64), rtol=0.0, atol=1e-15)

        # 3. macro_step_gae_targets_numpy
        t_np, m_np = macro_step_gae_targets_numpy(
            arr.act, arr.in_combat, q_arr, boss_cleared, critic_lambda=critic_lambda, dual_boss=True,
        )
        t_ref, m_ref = _ref_macro_step_gae_targets_4(
            steps, q_tuples, boss_cleared, critic_lambda=critic_lambda, dual_boss=True,
        )
        assert np.allclose(t_np, t_ref, rtol=0.0, atol=1e-14)
        assert np.array_equal(m_np, m_ref)

        # 4. policy_advantages_numpy
        adv_np = policy_advantages_numpy(
            arr.score_before, arr.in_combat, arr.battle, v_np,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        adv_ref = _ref_policy_advantages_v2(
            steps, v_ref,
            terminal_y=0.73, rloo_advantage=-0.14, combat_lambda=combat_lambda, progress_betas=progress_betas,
        )
        assert np.allclose(adv_np, adv_ref, rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="4-head frozen Critic"):
        macro_step_gae_targets_numpy(
            np.array([0], dtype=np.int64), np.array([False]), np.empty((0, 4)), (False, False, False, False),
        )
    with pytest.raises(ValueError, match="one frozen Critic value"):
        policy_advantages_numpy(
            np.array([0.0]), np.array([False]), np.array([0]), np.empty(0), terminal_y=0.5, rloo_advantage=0.1,
        )


def test_policy_advantages_combat_terminal_mix_interpolates_and_preserves_between_combat() -> None:
    scores = np.array([0.02, 0.04, 0.08, 0.25, 0.60], dtype=np.float64)
    in_combat = np.array([True, True, False, True, False], dtype=np.bool_)
    battle = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    v_frozen = np.array([0.30, 0.35, 0.42, 0.50, 0.65], dtype=np.float64)
    progress_betas = (0.4, 0.3, 0.2, 0.1)

    adv_gae = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=0.0, progress_betas=progress_betas,
    )
    adv_mc = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=1.0, progress_betas=progress_betas,
    )
    # Mix=1.0 must be invariant to combat_lambda and equal the zero-bootstrap MC+RLOO advantage everywhere.
    adv_mc_lam0 = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.0,
        combat_terminal_mix=1.0, progress_betas=progress_betas,
    )
    assert np.allclose(adv_mc, adv_mc_lam0, rtol=0.0, atol=1e-15)
    assert np.allclose(adv_gae[~in_combat], adv_mc[~in_combat], rtol=0.0, atol=1e-15)
    assert not np.allclose(adv_gae[in_combat], adv_mc[in_combat])

    alpha = 0.15
    adv_mix = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=1.0, rloo_advantage=0.25, combat_lambda=0.9,
        combat_terminal_mix=alpha, progress_betas=progress_betas,
    )
    expected = np.where(in_combat, (1.0 - alpha) * adv_gae + alpha * adv_mc, adv_gae)
    assert np.allclose(adv_mix, expected, rtol=0.0, atol=1e-14)

    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="combat_terminal_mix"):
            policy_advantages_numpy(
                scores, in_combat, battle, v_frozen,
                terminal_y=1.0, rloo_advantage=0.25, combat_terminal_mix=bad,
            )


def test_between_macro_gae_and_adaptive_between_critic_mix() -> None:
    from autospire.training.critic_credit import between_macro_gae_numpy

    in_combat = np.array([False, True, True, False, True, False], dtype=np.bool_)
    battle = np.array([0, 1, 1, 1, 2, 2], dtype=np.int32)
    scores = np.array([0.02, 0.04, 0.05, 0.12, 0.25, 0.60], dtype=np.float64)
    v_frozen = np.array([0.30, 0.32, 0.35, 0.50, 0.55, 0.80], dtype=np.float64)
    terminal_y = 1.0

    # Non-combat macro indices are [0, 3, 5] with values [0.30, 0.50, 0.80].
    # Deltas: d0 = 0.50 - 0.30 = 0.20, d1 = 0.80 - 0.50 = 0.30, d2 = 1.00 - 0.80 = 0.20.
    gae_lam1 = between_macro_gae_numpy(in_combat, v_frozen, terminal_y=terminal_y, macro_lambda=1.0)
    assert gae_lam1[0] == pytest.approx(0.70)
    assert gae_lam1[3] == pytest.approx(0.50)
    assert gae_lam1[5] == pytest.approx(0.20)
    assert gae_lam1[1] == 0.0 and gae_lam1[2] == 0.0 and gae_lam1[4] == 0.0

    lam = 0.90
    gae_lam = between_macro_gae_numpy(in_combat, v_frozen, terminal_y=terminal_y, macro_lambda=lam)
    expected_d2 = 0.20
    expected_d1 = 0.30 + lam * expected_d2
    expected_d0 = 0.20 + lam * expected_d1
    assert gae_lam[0] == pytest.approx(expected_d0)
    assert gae_lam[3] == pytest.approx(expected_d1)
    assert gae_lam[5] == pytest.approx(expected_d2)

    adv_pure = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=terminal_y, rloo_advantage=0.25, combat_terminal_mix=0.15,
        between_critic_mix=0.0, between_macro_lambda=lam,
    )
    adv_mix = policy_advantages_numpy(
        scores, in_combat, battle, v_frozen,
        terminal_y=terminal_y, rloo_advantage=0.25, combat_terminal_mix=0.15,
        between_critic_mix=0.35, between_macro_lambda=lam,
    )
    # Combat steps remain untouched; non-combat steps blend (1 - 0.35) * mc + 0.35 * macro_gae.
    assert np.allclose(adv_mix[in_combat], adv_pure[in_combat], atol=1e-12)
    assert np.allclose(
        adv_mix[~in_combat],
        0.65 * adv_pure[~in_combat] + 0.35 * gae_lam[~in_combat],
        atol=1e-12,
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
    assert v_low == pytest.approx(v_high, abs=1e-15)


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

    # A10 cleared Act 3 Boss 1, lost Boss 2: all 4 heads active on their conditional domains,
    # and q4 uses unbiased pure Monte Carlo outcome regardless of critic_lambda.
    targets_a10, masks_a10 = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, (True, True, True, False),
        critic_lambda=critic_lambda, dual_boss=True,
    )
    assert bool(masks_a10[:, 3].all())
    assert np.allclose(targets_a10[:, 3], 0.0)

    # A10 cleared both Act 3 bosses: q4 target is identically 1.0 across all steps.
    targets_a10_win, masks_a10_win = macro_step_gae_targets_numpy(
        arr.act, arr.in_combat, q_frozen, (True, True, True, True),
        critic_lambda=critic_lambda, dual_boss=True,
    )
    assert bool(masks_a10_win[:, 3].all())
    assert np.allclose(targets_a10_win[:, 3], 1.0)


def test_credit_step_arrays_compact_dtypes_passthrough_and_caching() -> None:
    steps = (
        CriticCreditStep(0.05, False, battle=0, act=0, act_floor_fraction=0.25),
        CriticCreditStep(0.20, True, battle=3, act=1, act_floor_fraction=0.5),
        CriticCreditStep(0.85, True, battle=7, act=3, act_floor_fraction=1.0),
    )
    arr = extract_credit_step_arrays(steps)
    assert len(arr) == 3
    assert arr.in_combat.dtype == np.bool_
    assert arr.battle.dtype == np.int32
    assert arr.act.dtype == np.uint8
    assert arr.score_before.dtype == np.float64
    assert arr.act_floor_fraction.dtype == np.float64
    assert np.allclose(arr.act_floor_fraction, np.array([0.25, 0.5, 1.0], dtype=np.float64))

    # Zero-copy passthrough when already columnar, and tuple identity cache hit.
    assert extract_credit_step_arrays(arr) is arr
    assert extract_credit_step_arrays(steps) is arr

    # Mutable list must NOT serve stale cached arrays after mutation.
    mutable = list(steps)
    arr_list_1 = extract_credit_step_arrays(mutable)
    mutable[0] = CriticCreditStep(0.99, True, battle=9, act=2, act_floor_fraction=0.75)
    arr_list_2 = extract_credit_step_arrays(mutable)
    assert arr_list_1 is not arr_list_2
    assert arr_list_2.in_combat[0]
    assert int(arr_list_2.battle[0]) == 9

    # Empty sequence reuses empty singleton.
    assert len(extract_credit_step_arrays(())) == 0
    assert extract_credit_step_arrays(()) is extract_credit_step_arrays([])


def test_combat_gae_numpy_and_macro_out_of_range_clamp_fallback() -> None:
    in_combat = np.array([True, True, True, False, True, True], dtype=np.bool_)
    battle = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    v = np.array([0.1, 0.2, 0.4, 0.5, 0.6, 0.8], dtype=np.float64)
    gae = combat_gae_numpy(in_combat, battle, v, terminal_y=1.0, combat_lambda=0.5)
    # idx 5: 1.0 - 0.8 = 0.2; idx 4: (0.8 - 0.6) + 0.5 * 0.2 = 0.3
    # idx 2 (battle 2, next is non-combat): 0.5 - 0.4 = 0.1
    # idx 1 (battle 1, next is battle 2 -> boundary): 0.4 - 0.2 = 0.2
    # idx 0 (battle 1): (0.2 - 0.1) + 0.5 * 0.2 = 0.2
    assert gae[[0, 1, 2, 4, 5]].tolist() == pytest.approx([0.2, 0.2, 0.1, 0.3, 0.2])
    assert combat_gae_numpy(
        np.empty(0, dtype=np.bool_), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64),
        terminal_y=0.0,
    ).size == 0

    # Out-of-range q_frozen triggers clamped fallback matching scalar reference.
    acts = np.array([0, 0, 0], dtype=np.uint8)
    nc = np.array([False, False, False], dtype=np.bool_)
    q_oob = np.array([[0.5, 0.5, 0.5, 0.5], [1.8, -0.5, 0.5, 0.5], [1.5, -0.4, 0.5, 0.5]], dtype=np.float64)
    t_oob, _ = macro_step_gae_targets_numpy(acts, nc, q_oob, (True, False, False, False), critic_lambda=0.5)
    assert t_oob[:, 0].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert t_oob[:, 1].tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_vectorized_policy_advantages_and_scales_match_scalar_reference() -> None:
    from dataclasses import dataclass
    from math import fsum, sqrt

    @dataclass(frozen=True)
    class _DummyStep:
        has_choice: bool

    rng = np.random.default_rng(2026)
    options = RLOOOptions(advantage_norm_floor=0.05, combat_policy_share=0.65)
    episodes: list[PreparedEpisode[_DummyStep]] = []
    raw_tuples: dict[int, tuple[float, ...]] = {}
    raw_arrays: dict[int, np.ndarray] = {}

    specs = [
        ("Ironclad", True, True, 40),
        ("Ironclad", True, False, 30),  # policy_signal=False still contributes zeros to norm denominators
        ("Silent", True, True, 35),
        ("Silent", False, True, 25),    # critic=None treats all choices as combat
    ]
    for idx, (char, has_critic, has_signal, length) in enumerate(specs):
        norm_choices = tuple(bool(x) for x in rng.random(length) < 0.7)
        steps = tuple(_DummyStep(c) for c in norm_choices)
        critic = None
        if has_critic:
            credit = tuple(
                CriticCreditStep(
                    score_before=float(i) / length,
                    in_combat=bool(rng.random() < 0.6),
                    battle=int(i // 5),
                    act=int(min(i // 15, 2)),
                    act_floor_fraction=0.5,
                )
                for i in range(length)
            )
            critic = CriticEpisodeData(
                inputs=(),
                credit=credit,
                boss_cleared=(True, False, False, False),
                value_weights=milestone_value_weights(dual_boss=True),
                terminal_y=0.5,
                mean_other_y=0.4,
                dual_boss=True,
                step_arrays=extract_credit_step_arrays(credit),
            )
            adv_vals = rng.normal(0.0, 0.2, size=length).astype(np.float64)
            if has_signal:
                raw_tuples[idx] = tuple(adv_vals.tolist())
                raw_arrays[idx] = adv_vals
        episodes.append(PreparedEpisode(
            index=idx,
            steps=steps,
            choices=norm_choices,
            behavior_logs=(0.0,) * length,
            advantage=0.15 if idx % 2 == 0 else -0.1,
            policy_signal=has_signal,
            critic=critic,
            normalization_choices=norm_choices,
            character=char,
            ascension=10,
        ))

    # Scalar reference computation
    ref_base: dict[int, tuple[float, ...]] = {}
    for ep in episodes:
        if not ep.policy_signal:
            continue
        ref_base[ep.index] = raw_tuples[ep.index] if ep.critic is not None else (ep.advantage,) * len(ep.steps)
    c_sq: dict[str, list[float]] = {}
    b_sq: dict[str, list[float]] = {}
    for ep in episodes:
        ch = ep.character or "*"
        advs = ref_base.get(ep.index)
        for pos, chosen in enumerate(ep.normalization_choices):
            if not chosen:
                continue
            val_sq = advs[pos] * advs[pos] if advs is not None else 0.0
            if ep.critic is None or ep.critic.credit[pos].in_combat:
                c_sq.setdefault(ch, []).append(val_sq)
            else:
                b_sq.setdefault(ch, []).append(val_sq)
    assert options.advantage_norm_floor is not None
    floor = options.advantage_norm_floor
    c_scales = {ch: max(sqrt(fsum(vs) / len(vs)), floor) for ch, vs in c_sq.items() if vs}
    b_scales = {ch: max(sqrt(fsum(vs) / len(vs)), floor) for ch, vs in b_sq.items() if vs}
    ref_scaled = {
        ep.index: (
            tuple(v / c_scales.get(ep.character or "*", 1.0) for v in ref_base[ep.index])
            if ep.critic is None
            else tuple(
                v / (c_scales.get(ep.character or "*", 1.0) if s.in_combat else b_scales.get(ep.character or "*", 1.0))
                for v, s in zip(ref_base[ep.index], ep.critic.credit, strict=True)
            )
        )
        for ep in episodes
        if ep.index in ref_base
    }

    got_from_tuples = build_policy_advantage_arrays(episodes, raw_tuples, options)
    got_fp32 = build_policy_advantage_arrays(episodes, raw_arrays, options)
    assert set(got_from_tuples) == set(ref_scaled) == set(got_fp32)
    for ep_idx, expected in ref_scaled.items():
        assert got_from_tuples[ep_idx].dtype == np.float32
        assert got_from_tuples[ep_idx].tolist() == pytest.approx(expected, rel=1e-6, abs=1e-6)
        assert got_fp32[ep_idx].dtype == np.float32
        assert got_fp32[ep_idx].tolist() == pytest.approx(expected, rel=1e-6, abs=1e-6)

    # Advantage norm floor disabled returns raw values unchanged.
    no_norm_opts = RLOOOptions(advantage_norm_floor=None)
    unscaled_from_tuples = build_policy_advantage_arrays(episodes, raw_tuples, no_norm_opts)
    assert unscaled_from_tuples[0].dtype == np.float32
    assert unscaled_from_tuples[0].tolist() == pytest.approx(raw_tuples[0], rel=1e-6, abs=1e-6)
    unscaled_fp32 = build_policy_advantage_arrays(episodes, raw_arrays, no_norm_opts)
    assert unscaled_fp32[0].dtype == np.float32
    assert unscaled_fp32[0].tolist() == pytest.approx(raw_tuples[0], rel=1e-6, abs=1e-6)

    # Vectorized compute_policy_scales matches scalar counts.
    scales = compute_policy_scales(episodes, options)
    total_c = sum(len(vs) for vs in c_sq.values())
    total_b = sum(len(vs) for vs in b_sq.values())
    assert scales.combat_policy == pytest.approx(options.combat_policy_share / total_c)
    assert scales.between_policy == pytest.approx((1.0 - options.combat_policy_share) / total_b)


def test_cpu_snapshot_multi_dtype_multi_shape_isolation_and_coalescing(tmp_path) -> None:
    from unittest.mock import patch

    non_contig = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not non_contig.is_contiguous()
    grad_tensor = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)

    views: dict[str, torch.Tensor] = {
        "fp32_scalar": torch.tensor(3.5, dtype=torch.float32),
        "fp32_empty": torch.empty((0, 4), dtype=torch.float32),
        "fp32_non_contig": non_contig,
        "fp32_3d_grad": grad_tensor,
        "bf16_weight": torch.randn(4, 5, dtype=torch.bfloat16),
        "fp16_bias": torch.randn(5, dtype=torch.float16),
        "i64_step": torch.tensor(17, dtype=torch.int64),
        "i32_vec": torch.tensor([1, -2, 3], dtype=torch.int32),
        "bool_mask": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
    }

    snap = _cpu_snapshot(views)
    assert list(snap.keys()) == list(views.keys())
    for name, src in views.items():
        dst = snap[name]
        assert dst.device.type == "cpu"
        assert dst.dtype == src.dtype
        assert dst.shape == src.shape
        assert dst.is_contiguous()
        assert not dst.requires_grad
        assert torch.equal(dst, src.detach())

    # Mutating source tensors after snapshot must not affect snapshot values.
    orig_val = snap["fp32_scalar"].clone()
    views["fp32_scalar"].fill_(-99.0)
    assert torch.equal(snap["fp32_scalar"], orig_val)

    # Coalesced group path: test multi-tensor (float32) + multi-tensor (bfloat16) + single-tensor (int64)
    # and verify exact D2H transfer count (one .to(device="cpu", ...) per (device, dtype) group).
    fp32_items = [
        ("a_scalar", torch.tensor(1.25, dtype=torch.float32)),
        ("b_empty", torch.empty((0, 3), dtype=torch.float32)),
        ("c_non_contig", torch.arange(6, dtype=torch.float32).reshape(2, 3).t()),
        ("d_3d", torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)),
    ]
    bf16_items = [
        ("e_bf16", torch.randn(3, 2, dtype=torch.bfloat16)),
        ("f_bf16_1d", torch.randn(7, dtype=torch.bfloat16)),
    ]
    i64_items = [("g_i64", torch.tensor([42, 99], dtype=torch.int64))]

    to_calls: list[tuple[torch.dtype, tuple[int, ...]]] = []
    real_to = torch.Tensor.to

    def recording_to(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if kwargs.get("device") == "cpu" or (args and args[0] == "cpu"):
            to_calls.append((self.dtype, tuple(self.shape)))
        return real_to(self, *args, **kwargs)

    with patch.object(torch.Tensor, "to", recording_to):
        grouped_out: dict[str, torch.Tensor] = {}
        for grp in (fp32_items, bf16_items, i64_items):
            for name, tensor in _snapshot_device_group(grp):
                grouped_out[name] = tensor

    # Exactly 1 coalesced D2H call per (device, dtype) group (3 calls for 7 tensors).
    assert len(to_calls) == 3
    assert to_calls[0] == (torch.float32, (1 + 0 + 6 + 24,))
    assert to_calls[1] == (torch.bfloat16, (6 + 7,))
    assert to_calls[2] == (torch.int64, (2,))

    for name, src in (*fp32_items, *bf16_items, *i64_items):
        dst = grouped_out[name]
        assert dst.device.type == "cpu"
        assert dst.dtype == src.dtype
        assert dst.shape == src.shape
        assert dst.is_contiguous()
        assert torch.equal(dst, src)

    # Verify torch.save / torch.load roundtrip of shared-storage coalesced snapshot.
    ckpt_file = tmp_path / "snap.pt"
    torch.save(grouped_out, ckpt_file)
    reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert list(reloaded.keys()) == list(grouped_out.keys())
    for name, expected in grouped_out.items():
        assert reloaded[name].dtype == expected.dtype
        assert reloaded[name].shape == expected.shape
        assert torch.equal(reloaded[name], expected)

    # Empty snapshot returns empty dict.
    assert _cpu_snapshot({}) == {}

    # If a CUDA device is available, exercise full end-to-end CUDA coalescing in _cpu_snapshot.
    if torch.cuda.is_available():
        cuda_views = {
            "w1": torch.randn(3, 4, device="cuda", dtype=torch.float32),
            "w2": torch.randn(2, 5, device="cuda", dtype=torch.float32).t(),
            "b1": torch.randn(4, device="cuda", dtype=torch.bfloat16),
            "b2": torch.randn(2, 2, device="cuda", dtype=torch.bfloat16),
            "cpu_step": torch.tensor(5, dtype=torch.int64),
        }
        cuda_calls: list[torch.dtype] = []

        def rec_cuda_to(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            if self.is_cuda and (kwargs.get("device") == "cpu" or (args and args[0] == "cpu")):
                cuda_calls.append(self.dtype)
            return real_to(self, *args, **kwargs)

        with patch.object(torch.Tensor, "to", rec_cuda_to):
            cuda_snap = _cpu_snapshot(cuda_views)
        assert len(cuda_calls) == 2
        assert list(cuda_snap.keys()) == list(cuda_views.keys())
        for name, src in cuda_views.items():
            assert cuda_snap[name].device.type == "cpu"
            assert cuda_snap[name].shape == src.shape
            assert cuda_snap[name].dtype == src.dtype
            assert torch.equal(cuda_snap[name], src.cpu())


@pytest.mark.parametrize(("ascension", "progress", "points", "max_points"), [
    (9, NativeMilestones((16, 16, 15), (1, 1, 0)), 26.0 + 39.0 + 30.0, PROGRESS_MAX_POINTS_STANDARD),
    (9, NativeMilestones((16, 16, 15), (1, 1, 1)), 26.0 + 39.0 + 50.0, PROGRESS_MAX_POINTS_STANDARD),
    (10, NativeMilestones((16, 16, 16), (1, 1, 1)), 26.0 + 39.0 + 52.0, PROGRESS_MAX_POINTS_ASCENSION_10),
    (10, NativeMilestones((16, 16, 16), (1, 1, 2)), 26.0 + 39.0 + 72.0, PROGRESS_MAX_POINTS_ASCENSION_10),
])
def test_boss_victory_scores_smoothly_without_cliff(
    ascension: int, progress: NativeMilestones, points: float, max_points: float,
) -> None:
    assert native_score(progress, ascension) == pytest.approx(points / max_points)


def test_terminal_return_rewards_victory_and_efficiency_without_suicide() -> None:
    weights = milestone_value_weights()
    r_loss = terminal_return((True, True, False), (1.0, 1.0, 1.0), 500, 1500, weights, efficiency_penalty=0.03)
    r_win_fast = terminal_return((True, True, True), (1.0, 1.0, 1.0), 400, 1500, weights, efficiency_penalty=0.03)
    r_win_slow = terminal_return((True, True, True), (1.0, 1.0, 1.0), 900, 1500, weights, efficiency_penalty=0.03)
    assert r_win_fast > r_win_slow > r_loss
    f5 = act_floor_fractions(NativeMilestones((5, 0, 0), (0, 0, 0)))
    f6 = act_floor_fractions(NativeMilestones((6, 0, 0), (0, 0, 0)))
    assert terminal_return((False, False, False), f6, 400, 1500, weights) > terminal_return(
        (False, False, False), f5, 100, 1500, weights,
    )


def test_act_floor_fractions_bound_each_act_to_unit_interval() -> None:
    assert act_floor_fractions(NativeMilestones((16, 0, 0), (1, 0, 0))) == (1.0, 0.0, 0.0)
    assert act_floor_fractions(NativeMilestones((16, 16, 15), (1, 1, 1)), victory=True) == (1.0, 1.0, 1.0)
    assert act_floor_fractions(NativeMilestones((8, 0, 0), (0, 0, 0))) == (0.5, 0.0, 0.0)


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_credit_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_score(progress, ascension)
