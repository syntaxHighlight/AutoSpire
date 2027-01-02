"""Tests for general K-way Y-Tree counterfactual RB-RLOO math, gating, and standardization."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from autospire.config import ForkingConfig, RewardConfig
from autospire.representation.critic_inputs import CriticInputs
from autospire.training.critic_credit import (
    CreditStepArrays,
    CriticCreditStep,
    step_milestone_rewards_numpy,
)
from autospire.training.rloo_math import (
    RLOOError,
    RLOOOptions,
    Rollout,
    build_policy_advantage_arrays,
    build_policy_and_fork_advantages,
    prepare_episodes,
    scale_fork_advantages,
)
from autospire.training.ytree_rloo import (
    ForkBranchTarget,
    ForkStepSpec,
    compute_kway_pairwise_weights,
    compute_kway_rb_rloo_advantages,
    compute_suffix_macro_return,
    select_fork_branch_count,
    wor_subset_probability,
)


@dataclass(frozen=True)
class _Step:
    has_choice: bool


def _ordered_wor_probability(probs: np.ndarray, seq: tuple[int, ...]) -> float:
    drawn: set[int] = set()
    p_seq = 1.0
    for idx in seq:
        remaining = math.fsum(float(probs[a]) for a in range(len(probs)) if a not in drawn)
        p_a = float(probs[idx])
        p_seq *= p_a / remaining
        drawn.add(idx)
    return p_seq


def _softmax_entropy(probs: np.ndarray) -> float:
    pos = probs[probs > 0.0]
    return float(-np.sum(pos * np.log(pos)))


def _make_distribution(a: int, kind: str) -> np.ndarray:
    if kind == "uniform":
        return np.full(a, 1.0 / a, dtype=np.float64)
    if kind == "skewed":
        raw = np.array([0.45 ** i for i in range(a)], dtype=np.float64)
        return raw / raw.sum()
    if kind == "sharp":
        tail = np.array([1.0 / (i + 1) for i in range(a - 1)], dtype=np.float64)
        tail = tail / tail.sum() * 1e-5
        return np.concatenate(([1.0 - 1e-5], tail))
    raise ValueError(kind)


@pytest.mark.parametrize("a", [2, 3, 5, 7])
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("dist_kind", ["uniform", "skewed", "sharp"])
def test_kway_rb_rloo_unbiased_policy_gradient_by_full_permutation_enumeration(
    a: int, k: int, dist_kind: str,
) -> None:
    if k > a:
        pytest.skip("K must not exceed action count A")
    probs = _make_distribution(a, dist_kind)
    q_values = np.array([(-1.0) ** i * (0.37 * (i + 1)) + 1.25 for i in range(a)], dtype=np.float64)
    v_value = float(np.dot(probs, q_values))
    true_grad = probs * (q_values - v_value)

    expected_grad_all = np.zeros(a, dtype=np.float64)
    expected_grad_base = np.zeros(a, dtype=np.float64)
    total_prob = 0.0
    per_draw_grads: list[np.ndarray] = []

    for seq in itertools.permutations(range(a), k):
        p_seq = _ordered_wor_probability(probs, seq)
        total_prob += p_seq
        sel_probs = probs[list(seq)]
        sel_returns = q_values[list(seq)]

        adv_all = compute_kway_rb_rloo_advantages(
            sel_probs, sel_returns, all_probs=probs, selected_ordinals=seq,
        )
        adv_base = compute_kway_rb_rloo_advantages(sel_probs, sel_returns)
        assert abs(float(adv_all.sum())) < 1e-14
        assert abs(float(adv_base.sum())) < 1e-14

        # Softmax score grad for action m is e_m - probs; sum_m A_m (e_m - probs).
        grad_all = np.zeros(a, dtype=np.float64)
        grad_base = np.zeros(a, dtype=np.float64)
        for m, act_idx in enumerate(seq):
            score_vec = -probs.copy()
            score_vec[act_idx] += 1.0
            grad_all += adv_all[m] * score_vec
            grad_base += adv_base[m] * score_vec

        expected_grad_all += p_seq * grad_all
        expected_grad_base += p_seq * grad_base
        per_draw_grads.append(grad_all)

    assert total_prob == pytest.approx(1.0, abs=1e-13)
    np.testing.assert_allclose(expected_grad_all, true_grad, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(expected_grad_base, true_grad, atol=1e-11, rtol=1e-11)

    if k == a:
        # Full enumeration has exact zero action-sampling variance.
        stacked = np.stack(per_draw_grads, axis=0)
        np.testing.assert_allclose(stacked, np.broadcast_to(true_grad, stacked.shape), atol=1e-13)
        assert float(np.var(stacked, axis=0).max()) < 1e-26


@pytest.mark.parametrize("k", [2, 3, 4])
def test_kway_weights_match_direct_p_wor_formula_and_symmetries(k: int) -> None:
    probs = _make_distribution(6, "skewed")
    seq = tuple(range(k))
    sel = probs[list(seq)]
    weights = compute_kway_pairwise_weights(sel, all_probs=probs, selected_ordinals=seq)
    assert weights.shape == (k, k)
    np.testing.assert_allclose(weights, weights.T, atol=1e-15)
    np.testing.assert_array_equal(np.diag(weights), np.zeros(k, dtype=np.float64))

    p_s = wor_subset_probability(sel, 1.0)
    for i in range(k):
        for j in range(i + 1, k):
            others = [float(sel[u]) for u in range(k) if u not in (i, j)]
            m_ij = 1.0 - float(sel[i]) - float(sel[j])
            expected_c = float(sel[i]) * float(sel[j]) * wor_subset_probability(others, m_ij) / p_s
            assert weights[i, j] == pytest.approx(expected_c, rel=1e-13, abs=1e-14)

    # Empty set boundary P_WOR(empty; M) == 1 even when M == 0.
    assert wor_subset_probability([], 0.0) == 1.0
    assert wor_subset_probability([], 0.37) == 1.0

    # Permutation invariance and constant return shift invariance.
    returns = np.array([0.4 + 1.3 * i for i in range(k)], dtype=np.float64)
    adv = compute_kway_rb_rloo_advantages(sel, returns, all_probs=probs, selected_ordinals=seq)
    adv_shifted = compute_kway_rb_rloo_advantages(sel, returns + 17.5, all_probs=probs, selected_ordinals=seq)
    np.testing.assert_allclose(adv, adv_shifted, atol=1e-14)
    for perm in itertools.permutations(range(k)):
        p_idx = list(perm)
        perm_seq = tuple(seq[i] for i in p_idx)
        adv_perm = compute_kway_rb_rloo_advantages(
            sel[p_idx], returns[p_idx], all_probs=probs, selected_ordinals=perm_seq,
        )
        np.testing.assert_allclose(adv_perm, adv[p_idx], atol=1e-14)

    # Identical returns give bitwise exact zeros.
    tied = compute_kway_rb_rloo_advantages(sel, np.full(k, 3.14, dtype=np.float64))
    np.testing.assert_array_equal(tied, np.zeros(k, dtype=np.float64))


def test_k2_closed_form_and_extreme_sharp_stability() -> None:
    for p0, p1 in ((0.8, 0.2), (0.6, 0.15), (1.0 - 1e-11, 1e-11), (1.0, 0.0)):
        r0, r1 = 2.5, -0.75
        adv = compute_kway_rb_rloo_advantages((p0, p1), (r0, r1))
        c01 = (1.0 - p0) * (1.0 - p1) / (2.0 - p0 - p1)
        assert adv[0] == pytest.approx(c01 * (r0 - r1), rel=1e-12, abs=1e-14)
        assert adv[1] == pytest.approx(-adv[0], abs=1e-15)

    # Extreme log-space fallback regime (remaining_mass = 1e-200, tiny probabilities).
    tiny_probs = (0.5, 0.5 - 3e-200, 1e-200, 1e-200)
    weights = compute_kway_pairwise_weights(tiny_probs, remaining_mass=1e-200)
    assert bool(np.all(np.isfinite(weights)))
    assert bool(np.all(weights >= 0.0))
    np.testing.assert_allclose(weights, weights.T, atol=1e-15)


def test_p0_2_tied_fork_regression_zero_gradient_and_domain_stat_isolation() -> None:
    # P0-2 regression: p=(0.8, 0.2), tied returns R0=R1 => A_fork=[0, 0], mixed in the same
    # (character, domain) with normal strategic steps having strongly nonzero advantages (+3, +5).
    p = np.array([0.8, 0.2], dtype=np.float64)
    raw_fork_adv = compute_kway_rb_rloo_advantages(p, (1.0, 1.0))
    np.testing.assert_array_equal(raw_fork_adv, np.zeros(2, dtype=np.float64))

    priv = CriticInputs("rev", None, None, None, None, None)
    credit = (
        CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=1),
        CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=2),
    )
    ep0_run = Rollout(
        (_Step(True), _Step(True)), 1.0, (-0.2231, -0.6931),
        critic_inputs=(priv, priv), critic_credit=credit,
        step_rewards=np.array([0.02, 4.02], dtype=np.float64),
        character="Ironclad", ascension=10,
    )
    ep1_run = Rollout(
        (_Step(True), _Step(True)), 1.0, (-0.6931, -0.6931),
        critic_inputs=(priv, priv), critic_credit=credit,
        step_rewards=np.array([0.02, 4.02], dtype=np.float64),
        character="Ironclad", ascension=10,
    )
    episodes, _, _ = prepare_episodes(((ep0_run, ep1_run),), RLOOOptions(), debug_validation=False)

    # Put a huge dummy value at the forked step (ep 0, step 0) to prove it is excluded from domain stats.
    raw_advs = {0: (999.0, 3.0), 1: (3.0, 5.0)}
    fork_spec = ForkStepSpec(
        step_index=0,
        ordinals=(0, 1),
        base_logps=(math.log(0.8), math.log(0.2)),
        advantages=(float(raw_fork_adv[0]), float(raw_fork_adv[1])),
        returns=(1.0, 1.0),
    )
    step_advs, fork_advs = build_policy_and_fork_advantages(
        episodes, raw_advs, std_floor=0.1, fork_steps_by_episode={0: {0: fork_spec}},
    )

    # Normal steps in ("Ironclad", 0) are [3.0, 3.0, 5.0]: mean=11/3, std=sqrt(8/9).
    normal_vals = np.array([3.0, 3.0, 5.0], dtype=np.float64)
    expected_mean = float(normal_vals.mean())
    expected_denom = max(float(normal_vals.std()), 0.1)
    assert float(step_advs[0][1]) == pytest.approx((3.0 - expected_mean) / expected_denom, abs=1e-6)
    assert float(step_advs[1][0]) == pytest.approx((3.0 - expected_mean) / expected_denom, abs=1e-6)
    assert float(step_advs[1][1]) == pytest.approx((5.0 - expected_mean) / expected_denom, abs=1e-6)

    # Tied fork step must remain strictly [0.0, 0.0] with zero gradient on logits!
    scaled_fork = fork_advs[0][0]
    np.testing.assert_array_equal(scaled_fork, np.zeros(2, dtype=np.float32))
    assert float(step_advs[0][0]) == 0.0

    logits = torch.tensor([math.log(0.8), math.log(0.2)], dtype=torch.float32, requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    fork_loss = -torch.sum(torch.from_numpy(scaled_fork) * log_probs)
    fork_loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad, torch.zeros(2, dtype=torch.float32), atol=0.0, rtol=0.0)

    # Non-tied returns: scaled fork vector preserves strict zero-sum and divides ONLY by expected_denom.
    nontied_raw = compute_kway_rb_rloo_advantages(p, (2.0, 0.0))
    scaled_nontied = scale_fork_advantages(
        episodes, raw_advs, {0: {0: nontied_raw}}, std_floor=0.1,
    )[0][0]
    np.testing.assert_allclose(scaled_nontied, (nontied_raw / expected_denom).astype(np.float32), atol=1e-6)
    assert abs(float(scaled_nontied.sum())) < 1e-6

    # Domain with ONLY fork steps falls back to std_floor.
    single_ep_run = Rollout(
        (_Step(True),), 1.0, (-0.2231,),
        critic_inputs=(priv,),
        critic_credit=(CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=1),),
        step_rewards=np.array([4.0], dtype=np.float64),
        character="Silent", ascension=9,
    )
    only_fork_eps, _, _ = prepare_episodes(((single_ep_run,),), RLOOOptions(), debug_validation=False)
    only_step, only_fork = build_policy_and_fork_advantages(
        only_fork_eps, {0: (0.0,)}, std_floor=0.25, fork_steps_by_episode={0: {0: nontied_raw}},
    )
    np.testing.assert_allclose(only_fork[0][0], (nontied_raw / 0.25).astype(np.float32), atol=1e-6)
    assert float(only_step[0][0]) == pytest.approx(float(only_fork[0][0][0]), abs=1e-7)

    # Backward compatibility: fork_steps_by_episode=None matches existing behavior.
    plain = build_policy_advantage_arrays(episodes, {0: (1.0, 3.0), 1: (3.0, 5.0)}, std_floor=0.1)
    assert plain[0].shape == (2,) and plain[1].shape == (2,)

    # Zero-win root round: root -V(s) normal steps are gated to 0, while a fork where a counterfactual
    # child wins keeps its unbiased zero-sum signal scaled by std_floor.
    loss_run = Rollout(
        (_Step(True), _Step(True)), 0.0, (-0.2231, -0.6931),
        critic_inputs=(priv, priv), critic_credit=credit,
        step_rewards=np.zeros(2, dtype=np.float64),
        character="Defect", ascension=10,
    )
    zero_win_eps, _, _ = prepare_episodes(((loss_run,),), RLOOOptions(), debug_validation=False)
    win_fork_raw = compute_kway_rb_rloo_advantages(p, (0.0, 4.0))
    zw_step, zw_fork = build_policy_and_fork_advantages(
        zero_win_eps, {0: (-0.5, -0.8)}, std_floor=0.2, fork_steps_by_episode={0: {0: win_fork_raw}},
    )
    assert float(zw_step[0][1]) == 0.0
    np.testing.assert_allclose(zw_fork[0][0], (win_fork_raw / 0.2).astype(np.float32), atol=1e-6)
    assert abs(float(zw_fork[0][0].sum())) < 1e-6


def test_select_fork_branch_count_enforces_and_gate_and_all_caps() -> None:
    cfg = ForkingConfig(
        enabled=True,
        max_branches=4,
        min_action_prob=0.05,
        max_top1_prob=0.85,
        min_entropy=0.20,
        min_floor=2,
        max_act=2,
        min_win_rate=0.10,
        max_win_rate=0.90,
        scene_weights={"card_select": 0.5, "map": 0.25},
    )

    # Disabled config never forks.
    assert select_fork_branch_count(
        probs_or_logps=[0.5, 0.5], top1_prob=0.5, entropy=math.log(2.0),
        scene_kind="card_select", act=1, floor=3,
        config=ForkingConfig(enabled=False), recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0

    # Strict AND gate: (0.94, 0.06) has entropy ~0.227 >= 0.20, but top1_prob = 0.94 > 0.85 -> MUST reject!
    p_skew = np.array([0.94, 0.06], dtype=np.float64)
    ent_skew = _softmax_entropy(p_skew)
    assert ent_skew >= cfg.min_entropy
    assert select_fork_branch_count(
        probs_or_logps=p_skew, top1_prob=0.94, entropy=ent_skew,
        scene_kind="card_select", act=1, floor=3, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0

    # Strict AND gate other direction: top1_prob <= 0.85 but entropy < min_entropy -> MUST reject!
    strict_ent_cfg = ForkingConfig(enabled=True, max_top1_prob=0.85, min_entropy=0.60, scene_weights={"card_select": 1.0})
    p_two = np.array([0.80, 0.20], dtype=np.float64)
    assert _softmax_entropy(p_two) < 0.60
    assert select_fork_branch_count(
        probs_or_logps=p_two, top1_prob=0.80, entropy=_softmax_entropy(p_two),
        scene_kind="card_select", act=1, floor=3, config=strict_ent_cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0

    # Sizing K from min_action_prob (0.05) and clamping by max_branches / A / slots / budget.
    p_five = np.array([0.45, 0.30, 0.20, 0.03, 0.02], dtype=np.float64)  # 3 actions >= 0.05
    ent_five = _softmax_entropy(p_five)
    common = dict(
        probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
        scene_kind="card_select", act=1, floor=3, config=cfg, recent_win_rate=0.5, rng_draw=0.1,
    )
    assert select_fork_branch_count(**common, free_fork_slots=4, remaining_round_fork_budget=4) == 3
    assert select_fork_branch_count(**common, free_fork_slots=1, remaining_round_fork_budget=4) == 2
    assert select_fork_branch_count(**common, free_fork_slots=4, remaining_round_fork_budget=1) == 2
    assert select_fork_branch_count(**common, free_fork_slots=0, remaining_round_fork_budget=4) == 0
    assert select_fork_branch_count(**common, free_fork_slots=4, remaining_round_fork_budget=0) == 0

    # Log-probabilities with -inf padding work identically and infer legal_action_count.
    logps_padded = np.array([math.log(0.4), math.log(0.3), math.log(0.2), math.log(0.1), -math.inf, -math.inf])
    assert select_fork_branch_count(
        probs_or_logps=logps_padded, top1_prob=0.4, entropy=_softmax_entropy(np.array([0.4, 0.3, 0.2, 0.1])),
        scene_kind=1, act=2, floor=2, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.49,
    ) == 4

    # Flat tail with only 1 action >= min_action_prob still clips up to K=2 when AND gate passes.
    p_flat_tail = np.array([0.80, 0.04, 0.04, 0.04, 0.04, 0.04], dtype=np.float64)
    assert select_fork_branch_count(
        probs_or_logps=p_flat_tail, top1_prob=0.80, entropy=_softmax_entropy(p_flat_tail),
        scene_kind="map", act=1, floor=2, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.1,
    ) == 2

    # Gate rejections: rng_draw >= weight, scene absent, floor < min_floor, act > max_act, win_rate bounds, A < 2.
    assert select_fork_branch_count(
        probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
        scene_kind="card_select", act=1, floor=3, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.5,
    ) == 0
    assert select_fork_branch_count(
        probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
        scene_kind="combat", act=1, floor=3, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0
    assert select_fork_branch_count(
        probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
        scene_kind="card_select", act=1, floor=1, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0
    assert select_fork_branch_count(
        probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
        scene_kind="card_select", act=3, floor=3, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0
    for wr in (None, 0.05, 0.95):
        assert select_fork_branch_count(
            probs_or_logps=p_five, top1_prob=0.45, entropy=ent_five,
            scene_kind="card_select", act=1, floor=3, config=cfg, recent_win_rate=wr,
            free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
        ) == 0
    assert select_fork_branch_count(
        probs_or_logps=[1.0], top1_prob=0.5, entropy=1.0,
        scene_kind="card_select", act=1, floor=3, config=cfg, recent_win_rate=0.5,
        free_fork_slots=4, remaining_round_fork_budget=4, rng_draw=0.0,
    ) == 0

    # Untightened win-rate range [0.0, 1.0] allows recent_win_rate=None.
    open_wr_cfg = ForkingConfig(enabled=True, scene_weights={"card_select": 1.0})
    assert select_fork_branch_count(
        probs_or_logps=[0.5, 0.5], top1_prob=0.5, entropy=math.log(2.0),
        scene_kind="card_select", act=1, floor=1, config=open_wr_cfg, recent_win_rate=None,
        free_fork_slots=2, remaining_round_fork_budget=2, rng_draw=0.0,
    ) == 2


@pytest.mark.parametrize("gamma", [1.0, 0.99])
@pytest.mark.parametrize("ascension", [9, 10])
@pytest.mark.parametrize("victory", [False, True])
@pytest.mark.parametrize("macro_scale", [None, 0.15])
def test_compute_suffix_macro_return_matches_main_line_step_milestone_rewards(
    gamma: float, ascension: int, victory: bool, macro_scale: float | None,
) -> None:
    # Full episode spanning Act 1, Act 2, and Act 3 (including A10 double boss).
    cfg = RewardConfig(
        floor_reward=0.02,
        act1_boss_reward=0.10,
        act2_boss_reward=0.50,
        act3_first_boss_reward=1.50,
        victory_reward=8.00,
        progress_scale=0.50,
        macro_progress_scale=macro_scale,
    )
    n = 12
    floor_delta = np.array([1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0], dtype=np.int32)
    act1_boss = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    act2_boss = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int32)
    act3_first = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int32)
    floors_so_far = np.cumsum(np.concatenate(([0], floor_delta[:-1])), dtype=np.int32)

    full_arrays = CreditStepArrays(
        in_combat=np.array([i % 2 == 1 for i in range(n)], dtype=np.bool_),
        battle=np.arange(n, dtype=np.int32) // 2,
        floor_delta=floor_delta,
        act1_boss_delta=act1_boss,
        act2_boss_delta=act2_boss,
        act3_first_boss_delta=act3_first,
        floors_so_far=floors_so_far,
        hp_fraction=np.full(n, 0.75, dtype=np.float32),
    )
    main_rewards = step_milestone_rewards_numpy(
        full_arrays,
        victory=victory,
        ascension=ascension,
        config=cfg,
        gamma=gamma,
        progress_scale_override=cfg.macro_progress_scale,
    )

    for t_star in (0, 2, 5, 9, n - 1):
        expected = 0.0
        for k in range(n - 1, t_star - 1, -1):
            expected = float(main_rewards[k]) + gamma * expected
        actual = compute_suffix_macro_return(
            floor_delta[t_star:],
            act1_boss[t_star:],
            act2_boss[t_star:],
            act3_first[t_star:],
            victory=victory,
            ascension=ascension,
            config=cfg,
            gamma=gamma,
        )
        assert actual == pytest.approx(expected, rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("gamma", [1.0, 0.99])
def test_compute_suffix_macro_return_pbrs_pairwise_difference_matches_full_trajectory(gamma: float) -> None:
    cfg = RewardConfig(progress_scale=0.5, macro_progress_scale=0.15, pbrs_scale=0.25, victory_reward=8.0)
    prefix_fd = np.array([1, 1, 0], dtype=np.int32)
    prefix_a1 = np.array([0, 0, 0], dtype=np.int32)
    prefix_a2 = np.array([0, 0, 0], dtype=np.int32)
    prefix_a3 = np.array([0, 0, 0], dtype=np.int32)

    suf0 = (
        np.array([1, 1, 0, 1], dtype=np.int32),
        np.array([0, 1, 0, 0], dtype=np.int32),
        np.array([0, 0, 0, 0], dtype=np.int32),
        np.array([0, 0, 0, 0], dtype=np.int32),
        False,
    )
    suf1 = (
        np.array([1, 0, 1, 1, 1, 0], dtype=np.int32),
        np.array([0, 0, 1, 0, 0, 0], dtype=np.int32),
        np.array([0, 0, 0, 0, 1, 0], dtype=np.int32),
        np.array([0, 0, 0, 0, 0, 1], dtype=np.int32),
        True,
    )
    t_star = len(prefix_fd)
    full_returns: list[float] = []
    suffix_returns: list[float] = []
    for fd_s, a1_s, a2_s, a3_s, vic in (suf0, suf1):
        fd = np.concatenate((prefix_fd, fd_s))
        a1 = np.concatenate((prefix_a1, a1_s))
        a2 = np.concatenate((prefix_a2, a2_s))
        a3 = np.concatenate((prefix_a3, a3_s))
        n = len(fd)
        arr = CreditStepArrays(
            in_combat=np.zeros(n, dtype=np.bool_),
            battle=np.zeros(n, dtype=np.int32),
            floor_delta=fd,
            act1_boss_delta=a1,
            act2_boss_delta=a2,
            act3_first_boss_delta=a3,
            floors_so_far=np.cumsum(np.concatenate(([0], fd[:-1])), dtype=np.int32),
            hp_fraction=np.ones(n, dtype=np.float32),
        )
        r_full = step_milestone_rewards_numpy(
            arr, victory=vic, ascension=10, config=cfg, gamma=gamma,
            progress_scale_override=cfg.macro_progress_scale,
        )
        g = 0.0
        for k in range(n - 1, t_star - 1, -1):
            g = float(r_full[k]) + gamma * g
        full_returns.append(g)
        suffix_returns.append(
            compute_suffix_macro_return(
                fd_s, a1_s, a2_s, a3_s, victory=vic, ascension=10, config=cfg, gamma=gamma,
            )
        )
    # Constant prefix potential cancels identically in R_0 - R_1.
    assert (suffix_returns[0] - suffix_returns[1]) == pytest.approx(
        full_returns[0] - full_returns[1], rel=1e-12, abs=1e-13,
    )


def test_fork_branch_target_and_step_spec_validation() -> None:
    b0 = ForkBranchTarget(ordinal=0, base_logp=math.log(0.6), advantage=0.2, suffix_return=4.0)
    b1 = ForkBranchTarget(ordinal=2, base_logp=math.log(0.4), advantage=-0.2, suffix_return=2.0)
    spec = ForkStepSpec.from_branches(step_index=7, branches=(b0, b1))
    assert spec.num_branches == 2
    assert spec.branches == (b0, b1)
    scaled = spec.with_scaled_advantages((1.0, -1.0))
    assert scaled.advantages == (1.0, -1.0)
    assert scaled.ordinals == (0, 2)

    with pytest.raises(ValueError, match="distinct"):
        ForkStepSpec(step_index=0, ordinals=(1, 1), base_logps=(-0.5, -0.5), advantages=(0.0, 0.0), returns=(0.0, 0.0))
    with pytest.raises(ValueError, match="2..4"):
        ForkStepSpec(step_index=0, ordinals=(0,), base_logps=(-0.5,), advantages=(0.0,), returns=(0.0,))
    with pytest.raises(RLOOError, match="choice step"):
        priv = CriticInputs("rev", None, None, None, None, None)
        ep_run = Rollout(
            (_Step(False), _Step(True)), 1.0, (0.0, -0.5),
            critic_inputs=(priv, priv),
            critic_credit=(CriticCreditStep(False), CriticCreditStep(False)),
            step_rewards=np.array([0.0, 1.0], dtype=np.float64),
        )
        eps, _, _ = prepare_episodes(((ep_run,),), RLOOOptions(), debug_validation=False)
        build_policy_advantage_arrays(eps, {0: (0.0, 1.0)}, fork_steps_by_episode={0: {0: (0.1, -0.1)}})


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("off_policy", [False, True])
def test_single_forward_kway_fork_gradients_match_manual_independent_ppo_sum(
    k: int, off_policy: bool,
) -> None:
    """Single forward + backward matches summing K independent single-action PPO surrogates (<1e-5)."""
    from unittest.mock import patch

    from test_recipe_critic import _decode, _rows, _self_step

    from autospire.config import CriticConfig
    from autospire.recipes import RecipeAction, RecipeOperand, RecipeRoutes
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.rloo_math import compute_policy_scales
    from autospire.training.rloo_plan import Block
    from autospire.training.rloo_update import (
        PolicyReportHost,
        ProximalBatch,
        _batch_report,
        _build_policy_report_host,
        _Reports,
    )

    torch.manual_seed(701 + k)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1),
    )
    frame = _decode(
        _rows(1, 2, 3, 4),
        RecipeRoutes((
            RecipeAction("play_card", 0, (RecipeOperand("source", "row", 0),)),
            RecipeAction("play_card", 1, (RecipeOperand("source", "row", 1),)),
            RecipeAction("play_card", 2, (RecipeOperand("source", "row", 2),)),
            RecipeAction("end_turn", 3, ()),
        )),
    )
    prepared_dec = model.prepare_decision(frame)
    steps_by_act = tuple(_self_step(frame, i, prepared=prepared_dec) for i in range(4))

    # Create shifted behavior (mu) and proximal (nu) log-probs for off-policy testing.
    with torch.no_grad():
        cur_all = model.training_batch_losses(
            (((steps_by_act[0],), (0,), (True,)),),
        ).all_log_probs
        assert cur_all is not None
        cur_lp_row = cur_all[0].clone()
        # Perturb model weights slightly to get a distinct proximal snapshot nu != pi_theta.
        prox_model = model.make_public_snapshot()
        for p in prox_model.parameters():
            p.add_(0.08 * torch.randn_like(p))
        prox_model.publish_compute_weights("all")
        prox_all = prox_model.decisions((prepared_dec,))[0].root_log_probs.detach().float().unsqueeze(0)
        beh_logits = prox_all[0] + torch.tensor([0.15, -0.20, 0.10, -0.05], dtype=torch.float32)
        beh_all = torch.log_softmax(beh_logits, dim=-1)

    ordinals = (0, 2) if k == 2 else (0, 2, 3)
    returns = (4.0, 0.5) if k == 2 else (4.0, 1.5, 0.0)
    base_probs = np.exp(beh_all[list(ordinals)].numpy().astype(np.float64))
    raw_fork_adv = compute_kway_rb_rloo_advantages(
        base_probs, returns, all_probs=np.exp(beh_all.numpy().astype(np.float64)),
        selected_ordinals=ordinals,
    )
    scaled_fork_adv = (raw_fork_adv / 0.25).astype(np.float32)

    spec = ForkStepSpec(
        step_index=0,
        ordinals=ordinals,
        base_logps=tuple(float(beh_all[o].item()) for o in ordinals),
        advantages=tuple(float(x) for x in raw_fork_adv),
        returns=returns,
    )
    priv = CriticInputs(frame.revision, None, None, None, None, None)
    credit = (CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=1),)
    rollout = Rollout(
        (steps_by_act[0],),
        1.0,
        (float(beh_all[0].item()),),
        critic_inputs=(priv,),
        critic_credit=credit,
        step_rewards=np.array([4.0], dtype=np.float64),
        character="Ironclad",
        ascension=10,
        fork_steps=(spec,),
    )
    opts = RLOOOptions(
        ppo_clip_eps=0.2,
        proximal_weight_clip=2.0,
        combat_entropy_weight=0.0,
        between_combat_entropy_weight=0.0,
        tail_barrier_weight=0.0,
    )
    episodes, _, _ = prepare_episodes(((rollout,),), opts, debug_validation=False)
    blocks = (Block(episodes[0], (0,)),)
    report_host = _build_policy_report_host(
        blocks,
        advantages_by_episode={0: np.array([float(scaled_fork_adv[0])], dtype=np.float32)},
        policy_scales=compute_policy_scales(episodes, opts),
        include_behavior=True,
        fork_advantages_by_episode={0: {0: scaled_fork_adv}},
    )
    assert report_host.fork_ordinals is not None
    prox_batch = (
        ProximalBatch(selected_logps=prox_all[:, 0], all_logps=prox_all)
        if off_policy
        else None
    )

    # 1. Single-forward fork path
    model.zero_grad(set_to_none=True)
    with patch.object(
        model.action_head, "score_dense_bucketed", wraps=model.action_head.score_dense_bucketed,
    ) as score_spy:
        losses = model.training_batch_losses(
            (blocks[0].request,), fork_ordinals=report_host.fork_ordinals,
        )
        assert score_spy.call_count == 1
    loss_fork, _, _ = _batch_report(
        losses, opts, reports=_Reports(), debug_validation=True, audit_behavior=False,
        off_policy=off_policy, at_proximal=False, prepared=report_host, uploaded=None,
        proximal_batch=prox_batch,
    )
    loss_fork.backward()
    grads_fork = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    # 2. Manual K independent single-action PPO surrogates summed together
    model.zero_grad(set_to_none=True)
    manual_losses: list[torch.Tensor] = []
    for branch_idx, ord_val in enumerate(ordinals):
        alt_step = steps_by_act[ord_val]
        alt_req = (((alt_step,), (0,), (True,)),)
        alt_out = model.training_batch_losses(alt_req)
        host_m = np.zeros((7, 1), dtype=np.float32)
        host_m[0, 0] = 0.0
        host_m[1, 0] = float(scaled_fork_adv[branch_idx])
        host_m[2, 0] = 1.0
        host_m[4, 0] = float(beh_all[ord_val].item())
        host_m[6, 0] = 0.0
        prep_m = PolicyReportHost(1, 1, True, host_m)
        prox_m = (
            ProximalBatch(selected_logps=prox_all[:, ord_val], all_logps=prox_all)
            if off_policy
            else None
        )
        loss_m, _, _ = _batch_report(
            alt_out, opts, reports=_Reports(), debug_validation=True, audit_behavior=False,
            off_policy=off_policy, at_proximal=False, prepared=prep_m, uploaded=None,
            proximal_batch=prox_m,
        )
        manual_losses.append(loss_m)
    loss_manual = torch.stack(manual_losses).sum()
    loss_manual.backward()
    grads_manual = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    assert loss_fork.item() == pytest.approx(loss_manual.item(), abs=1e-5)
    assert set(grads_fork) == set(grads_manual)
    for name, expected_grad in grads_manual.items():
        torch.testing.assert_close(grads_fork[name], expected_grad, atol=1e-5, rtol=1e-5, msg=name)
    # Sanity check: cur_lp_row is finite and non-trivial gradient actually flowed!
    assert bool(torch.isfinite(cur_lp_row).all())
    assert sum(g.abs().sum().item() for g in grads_fork.values()) > 0.0


@pytest.mark.parametrize("off_policy", [False, True])
def test_p0_2_tied_fork_end_to_end_train_rloo_zero_logit_gradient(off_policy: bool) -> None:
    """End-to-end train_rloo: tied fork R0 == R1 mixed with nonzero domain advantages emits exact 0 logit grad."""
    from unittest.mock import patch

    from test_recipe_critic import _decode, _rows, _self_step

    from autospire.config import CriticConfig, OptimizerConfig
    from autospire.recipes import RecipeAction, RecipeOperand, RecipeRoutes
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo import train_rloo

    torch.manual_seed(809)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1, stop_gradient=True),
    )
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.005))
    frame = _decode(
        _rows(1, 2, 3),
        RecipeRoutes((
            RecipeAction("play_card", 0, (RecipeOperand("source", "row", 0),)),
            RecipeAction("play_card", 1, (RecipeOperand("source", "row", 1),)),
            RecipeAction("end_turn", 2, ()),
        )),
    )
    prepared = model.prepare_decision(frame)
    steps_t = tuple(_self_step(frame, i, prepared=prepared) for i in range(3))
    priv = CriticInputs(frame.revision, None, None, None, None, None)

    with torch.no_grad():
        all_lp = model.training_batch_losses((((steps_t[0],), (0,), (True,)),)).all_log_probs
        assert all_lp is not None
        beh = all_lp[0].cpu().numpy().astype(np.float64)
        base_probs = np.exp(beh[:2])

    # Tied fork at ep 0 step 0: R_0 == R_1 == 2.0 => A_fork == [0.0, 0.0].
    tied_adv = compute_kway_rb_rloo_advantages(
        base_probs, (2.0, 2.0), all_probs=np.exp(beh), selected_ordinals=(0, 1),
    )
    np.testing.assert_array_equal(tied_adv, np.zeros(2, dtype=np.float64))
    tied_spec = ForkStepSpec(
        step_index=0,
        ordinals=(0, 1),
        base_logps=(float(beh[0]), float(beh[1])),
        advantages=(float(tied_adv[0]), float(tied_adv[1])),
        returns=(2.0, 2.0),
    )
    credit = (
        CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=1),
        CriticCreditStep(in_combat=False, battle=0, floor_delta=1, floors_so_far=2),
    )
    # Ep 0 has tied fork at step 0 and normal step at step 1 (large +3.0 reward); Ep 1 has two normal steps.
    ep0 = Rollout(
        (steps_t[0], steps_t[1]),
        1.0,
        (float(beh[0]), float(beh[1])),
        critic_inputs=(priv, priv),
        critic_credit=credit,
        step_rewards=np.array([0.0, 3.0], dtype=np.float64),
        macro_step_rewards=np.array([0.0, 3.0], dtype=np.float64),
        character="Ironclad",
        ascension=10,
        fork_steps=(tied_spec,),
    )
    ep1 = Rollout(
        (steps_t[1], steps_t[2]),
        0.0,
        (float(beh[1]), float(beh[2])),
        critic_inputs=(priv, priv),
        critic_credit=credit,
        step_rewards=np.array([0.0, 0.0], dtype=np.float64),
        macro_step_rewards=np.array([0.0, 0.0], dtype=np.float64),
        character="Ironclad",
        ascension=10,
    )

    captured_logp_grads: list[torch.Tensor] = []
    orig_score = model.action_head.score_dense_bucketed

    def hooked_score(*args, **kwargs):
        out = orig_score(*args, **kwargs)
        if out.log_probs.requires_grad:
            out.log_probs.register_hook(lambda g: captured_logp_grads.append(g.detach().clone()))
        return out

    opts = RLOOOptions(
        update_minibatches=1,
        ppo_epochs=1,
        combat_entropy_weight=0.0,
        between_combat_entropy_weight=0.0,
        tail_barrier_weight=0.0,
    )
    with patch.object(model.action_head, "score_dense_bucketed", side_effect=hooked_score):
        metrics = train_rloo(
            model,
            optimizer,
            ((ep0, ep1),),
            options=opts,
            training_memory_budget_bytes=128 << 20,
            debug_validation=True,
            off_policy=off_policy,
        )

    assert metrics.did_update is True
    assert metrics.fork_steps == 1
    assert metrics.critic_decisions == 4
    assert len(captured_logp_grads) == 1
    logp_grad = captured_logp_grads[0]
    assert logp_grad.shape == (4, 3)
    # Row 0 is episode 0 step 0 (the tied fork step): gradient to ALL action log-probs MUST be strictly 0.0!
    torch.testing.assert_close(logp_grad[0], torch.zeros(3, dtype=torch.float32), atol=0.0, rtol=0.0)
    # Normal steps in the same (Ironclad, between-combat) domain receive nonzero policy gradients.
    assert float(logp_grad[1:].abs().sum().item()) > 0.0


def test_select_fork_branch_count_precomputed_eligible_count_parity() -> None:
    cfg = ForkingConfig(
        enabled=True,
        max_branches=4,
        min_action_prob=0.10,
        max_top1_prob=0.85,
        min_entropy=0.20,
        min_floor=1,
        max_act=3,
        scene_weights={"card_select": 1.0, "map": 1.0},
    )
    probs = np.array([0.40, 0.30, 0.20, 0.05, 0.05], dtype=np.float64)
    ent = _softmax_entropy(probs)

    expected = select_fork_branch_count(
        probs_or_logps=probs,
        top1_prob=0.40,
        entropy=ent,
        scene_kind="card_select",
        act=1,
        floor=2,
        config=cfg,
        recent_win_rate=None,
        free_fork_slots=4,
        remaining_round_fork_budget=4,
        rng_draw=0.1,
    )
    fast = select_fork_branch_count(
        probs_or_logps=None,
        top1_prob=0.40,
        entropy=ent,
        scene_kind=1,
        act=1,
        floor=2,
        config=cfg,
        recent_win_rate=None,
        free_fork_slots=4,
        remaining_round_fork_budget=4,
        rng_draw=0.1,
        legal_action_count=5,
        eligible_action_count=3,
    )
    assert expected == fast == 3

    with pytest.raises(ValueError, match="eligible_action_count"):
        select_fork_branch_count(
            probs_or_logps=None,
            top1_prob=0.40,
            entropy=ent,
            scene_kind="card_select",
            act=1,
            floor=2,
            config=cfg,
            recent_win_rate=None,
            free_fork_slots=4,
            remaining_round_fork_budget=4,
            rng_draw=0.1,
            legal_action_count=5,
        )


def test_family_buffer_kway_pairing_degradation_and_critic_diagnostics() -> None:
    from types import SimpleNamespace

    from autospire.engine import EffectiveStart
    from autospire.rollouts.native_steps import RecipeEpisode, _Attempt
    from autospire.rollouts.qualification import GroupPlan, SlotReport
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.rollouts.trajectory import ArchiveOutcome
    from autospire.rollouts.ytree_families import FamilyBuffer, compute_fork_critic_diagnostics
    from autospire.training.online_outcomes import _group_objectives

    cfg = ForkingConfig(
        enabled=True,
        max_branches=3,
        min_action_prob=0.05,
        max_top1_prob=0.95,
        min_entropy=0.10,
        min_floor=1,
        max_act=3,
        scene_weights={"card_select": 1.0},
        max_fork_budget_fraction=0.5,
        max_family_lag_rounds=2,
    )
    rewards = RewardConfig(floor_reward=0.1, victory_reward=4.0, progress_scale=1.0, macro_progress_scale=1.0)
    buf = FamilyBuffer(
        root_capacity=4,
        config=cfg,
        reward_config=rewards,
        gamma=1.0,
        training_seed=123,
    )
    assert buf.fork_reserve == 2
    assert buf.native_capacity == 6

    plans = [
        GroupPlan.create(EffectiveStart(seed=f"S{i}", character="Ironclad", ascension=0), policy_id="p:0", group_size=1, policy_seed=i + 1)
        for i in range(4)
    ]
    buf.register_roots(plans)
    assert buf.in_flight_roots == 4
    assert buf.free_fork_slots == 2

    # Trigger a K=3 fork on root 0 (uses all 2 reserve slots); root 1 in the same batch must skip cleanly.
    r0 = plans[0].slots[0].run_id
    r1 = plans[1].slots[0].run_id
    lp3 = [math.log(0.5), math.log(0.3), math.log(0.2)]
    planned = buf.plan_batch_forks(
        slots=[0, 1],
        run_ids=[r0, r1],
        characters=["Ironclad", "Ironclad"],
        scene_kinds=[1, 1],
        acts=[1, 1],
        floors=[3, 3],
        positions=[0, 0],
        policy_seeds=[1, 2],
        visible_keys=[100, 101],
        action_counts=[3, 3],
        reset_flags=[True, True],
        main_ordinals=[0, 0],
        kway_ordinals=[[0, 1, 2], [0, 1, 2]],
        kway_base_logps=[lp3, lp3],
        kway_top1_probs=[0.5, 0.5],
        kway_entropies=[1.0, 1.0],
        kway_eligible_counts=[3, 3],
    )
    assert len(planned) == 1
    assert planned[0].parent_run_id == r0
    assert len(planned[0].requests) == 2
    assert buf.reserved_fork_slots == 2
    assert buf.free_fork_slots == 0

    buf.commit_batch_forks(planned, [4, 5], current_epoch=0, current_round=0, dispatched_at=1.0)
    assert buf.in_flight_children == 2
    assert buf.reserved_fork_slots == 0
    assert buf.is_fork_child_slot(4) and buf.is_fork_child_slot(5)
    assert not buf.is_fork_child_slot(0)

    # Parent finishes BEFORE children -> parked in FamilyBuffer.
    buf.on_root_ended(r0)
    step0 = SimpleNamespace(visible_key=100, has_choice=True)
    credit = CreditStepArrays(
        in_combat=np.array([False], dtype=np.bool_),
        battle=np.array([0], dtype=np.int32),
        floor_delta=np.array([2], dtype=np.int32),
        act1_boss_delta=np.array([0], dtype=np.int32),
        act2_boss_delta=np.array([0], dtype=np.int32),
        act3_first_boss_delta=np.array([0], dtype=np.int32),
        floors_so_far=np.array([0], dtype=np.int32),
        hp_fraction=np.array([1.0], dtype=np.float32),
    )
    ep0 = RecipeEpisode(
        run_id=r0,
        steps=(step0,),  # type: ignore[arg-type]
        behavior_logps=(lp3[0],),
        outcome=ArchiveOutcome(result="victory", source="mock"),
        progress=None,
        ascension=0,
        policy_id="p:0",
        critic_inputs=None,
        critic_credit=credit,
    )
    assert buf.on_parent_materialized(
        plans[0], _Attempt(row={"stop": "terminal"}, run=ep0), None, parent_attempt=0, current_epoch=1,
    ) is None

    # Child 1 finishes -> still waiting for child 2.
    c1_id = planned[0].requests[0].child_run_id
    c2_id = planned[0].requests[1].child_run_id
    c1 = buf.pop_ended_child(c1_id)
    assert c1 is not None
    assert not buf.is_fork_child_slot(4)
    assert buf.in_flight_children == 1
    assert buf.on_child_completed(c1, suffix_return=1.0, failure_reason=None, wall_ms=4.0, now=1.01, current_epoch=1) is None

    # Child 2 finishes -> family pairs immediately and returns parent with K=3 ForkStepSpec!
    c2 = buf.pop_ended_child(c2_id)
    assert c2 is not None
    released = buf.on_child_completed(c2, suffix_return=0.2, failure_reason=None, wall_ms=5.0, now=1.02, current_epoch=2)
    assert released is not None
    assert buf.in_flight_children == 0
    paired_ep = released[1].run
    assert paired_ep is not None
    assert len(paired_ep.fork_steps) == 1
    spec = paired_ep.fork_steps[0]
    assert spec.num_branches == 3
    assert spec.ordinals == (0, 1, 2)
    assert abs(sum(spec.advantages)) < 1e-12
    assert spec.returns[0] == pytest.approx(4.2)  # 2 floors * 0.1 + 4.0 victory
    assert spec.returns[1] == pytest.approx(1.0)
    assert spec.returns[2] == pytest.approx(0.2)

    # Verify offline Critic pair accuracy & MAE on two forked episodes.
    step1 = SimpleNamespace(visible_key=200, has_choice=True)
    spec_low = ForkStepSpec(
        step_index=0, ordinals=(0, 1), base_logps=(math.log(0.5), math.log(0.5)),
        advantages=(0.0, 0.0), returns=(0.2, 0.2),
    )
    ep_low = RecipeEpisode(
        run_id="r-low", steps=(step1,), behavior_logps=(math.log(0.5),),  # type: ignore[arg-type]
        outcome=ArchiveOutcome(result="defeat", source="mock"), progress=None, ascension=0, policy_id="p:0",
        fork_steps=(spec_low,),
    )
    pair_acc, mae = compute_fork_critic_diagnostics(
        [paired_ep, ep_low], {100: (0.0, 2.5), 200: (0.0, 0.5)},
    )
    assert pair_acc == pytest.approx(1.0)
    assert mae is not None and mae > 0.0

    # Verify _group_objectives forwards fork_steps and rejects fork_child episodes.
    report = SlotReport(plans[0].slots[0], "terminal", 1, 1, paired_ep.outcome, 1.0)
    rollouts = _group_objectives(
        plans[0],
        RecipeGroupResult(manifest={}, reports=(report,), episodes=(paired_ep,), scores=(1.0,)),
        [],
        [],
        rewards=rewards,
    )
    assert len(rollouts) == 1
    assert rollouts[0].fork_steps == (spec,)

    bad_child = RecipeEpisode(
        run_id="child-leak", steps=(), behavior_logps=(),
        outcome=ArchiveOutcome(result="defeat", source="mock"), progress=None, ascension=0, policy_id="p:0",
        episode_kind="fork_child",
    )
    with pytest.raises(ValueError, match="fork_child"):
        _group_objectives(
            plans[0],
            RecipeGroupResult(manifest={}, reports=(report,), episodes=(bad_child,), scores=(0.0,)),
            [],
            [],
            rewards=rewards,
        )


def test_suffix_macro_return_matches_full_episode_with_pbrs_and_withhold_progress() -> None:
    """Prefix-aligned compute_suffix_macro_return must match full-episode step_milestone_rewards_numpy under PBRS & withhold."""
    from types import SimpleNamespace

    from autospire.engine import EffectiveStart
    from autospire.rollouts.native_steps import RecipeEpisode, _Attempt
    from autospire.rollouts.qualification import GroupPlan
    from autospire.rollouts.trajectory import ArchiveOutcome
    from autospire.rollouts.ytree_families import FamilyBuffer, compute_child_suffix_outcome
    from autospire.training.critic_credit import CreditStepArrays, step_milestone_rewards_numpy
    from autospire.training.ytree_rloo import prefix_macro_credit_summary

    for reward_cfg in (
        RewardConfig(floor_reward=0.05, act1_boss_reward=0.4, act2_boss_reward=0.8, victory_reward=8.0,
                     progress_scale=0.5, macro_progress_scale=0.25, pbrs_scale=0.3, withhold_progress_until_win=False),
        RewardConfig(floor_reward=0.05, act1_boss_reward=0.4, act2_boss_reward=0.8, victory_reward=8.0,
                     progress_scale=0.5, macro_progress_scale=0.25, pbrs_scale=0.2, withhold_progress_until_win=True),
    ):
        gamma = 0.97
        # 5-step episode; fork happens at step_index = 2 (after 6 floors and Act-1 boss in prefix).
        full_fd = np.array([3, 3, 2, 4, 1], dtype=np.int32)
        full_a1 = np.array([0, 1, 0, 0, 0], dtype=np.int32)
        full_a2 = np.array([0, 0, 0, 1, 0], dtype=np.int32)
        full_a3 = np.array([0, 0, 0, 0, 0], dtype=np.int32)
        full_floors_so_far = np.array([0, 3, 6, 8, 12], dtype=np.int32)
        full_arrays = CreditStepArrays(
            in_combat=np.zeros(5, dtype=np.bool_),
            battle=np.zeros(5, dtype=np.int32),
            floor_delta=full_fd,
            act1_boss_delta=full_a1,
            act2_boss_delta=full_a2,
            act3_first_boss_delta=full_a3,
            floors_so_far=full_floors_so_far,
            hp_fraction=np.ones(5, dtype=np.float32),
        )
        for victory in (True, False):
            full_step_r = step_milestone_rewards_numpy(
                full_arrays, victory=victory, ascension=0, config=reward_cfg,
                gamma=gamma, progress_scale_override=reward_cfg.macro_progress_scale,
            )
            expected = 0.0
            for k in range(4, 1, -1):
                expected = float(full_step_r[k]) + gamma * expected
            fb, b1, b2, pprog = prefix_macro_credit_summary(full_arrays, 2, ascension=0, config=reward_cfg)
            actual = compute_suffix_macro_return(
                full_fd[2:], full_a1[2:], full_a2[2:], full_a3[2:],
                victory=victory, ascension=0, config=reward_cfg, gamma=gamma,
                floors_before=fb, act1_boss_before=b1, act2_boss_before=b2, prefix_progress=pprog,
            )
            assert actual == pytest.approx(expected, abs=1e-12)

        # Also verify FamilyBuffer pairing applies exact prefix adjustment to child & survives Reset retry attempt=1.
        fcfg = ForkingConfig(enabled=True, max_branches=2, max_top1_prob=0.95, min_entropy=0.01,
                             scene_weights={"card_select": 1.0}, max_fork_budget_fraction=0.5)
        buf = FamilyBuffer(root_capacity=2, config=fcfg, reward_config=reward_cfg, gamma=gamma, training_seed=7)
        plan = GroupPlan.create(EffectiveStart(seed="S-PBRS", character="Ironclad", ascension=0),
                                policy_id="p:0", group_size=1, policy_seed=1)
        buf.register_roots([plan])
        r0 = plan.slots[0].run_id
        lp2 = [math.log(0.6), math.log(0.4)]
        planned = buf.plan_batch_forks(
            slots=[0], run_ids=[r0], characters=["Ironclad"], scene_kinds=[1], acts=[2], floors=[6],
            positions=[2], policy_seeds=[1], visible_keys=[777], action_counts=[2], reset_flags=[True],
            main_ordinals=[0], kway_ordinals=[[0, 1]], kway_base_logps=[lp2],
            kway_top1_probs=[0.6], kway_entropies=[0.67], kway_eligible_counts=[2],
        )
        assert len(planned) == 1
        buf.commit_batch_forks(planned, [2], current_epoch=0, current_round=0, dispatched_at=0.0)
        child_id = planned[0].requests[0].child_run_id
        child = buf.pop_ended_child(child_id)
        assert child is not None
        # Child wins with different suffix deltas [1, 3] (len=2).
        c_fd = np.array([1, 3], dtype=np.int32)
        c_a1 = np.array([0, 0], dtype=np.int32)
        c_a2 = np.array([0, 1], dtype=np.int32)
        c_a3 = np.array([0, 0], dtype=np.int32)
        fake_completed = SimpleNamespace(
            failure=None, victory=True, ascension=0, suffix_credit_deltas=(c_fd, c_a1, c_a2, c_a3),
        )
        c_ret, c_fail, c_win, c_len = compute_child_suffix_outcome(fake_completed, reward_config=reward_cfg, gamma=gamma)
        assert c_fail is None and c_win is True and c_len == 2
        assert buf.on_child_completed(
            child, suffix_return=c_ret, failure_reason=None, wall_ms=1.0, now=1.0, current_epoch=0,
            child_victory=c_win, child_suffix_len=c_len,
        ) is None

        # Parent completes with attempt=1 (e.g. had an earlier Reset retry) -> must still pair cleanly via visible_key!
        steps = tuple(SimpleNamespace(visible_key=775 + i, has_choice=True) for i in range(5))
        ep_parent = RecipeEpisode(
            run_id=r0, steps=steps, behavior_logps=tuple([lp2[0]] * 5),  # type: ignore[arg-type]
            outcome=ArchiveOutcome(result="defeat", source="mock"), progress=None, ascension=0,
            policy_id="p:0", critic_inputs=None, critic_credit=full_arrays,
        )
        released = buf.on_parent_materialized(
            plan, _Attempt({}, run=ep_parent), None, parent_attempt=1, current_epoch=0,
        )
        assert released is not None and released[1].run is not None
        assert len(released[1].run.fork_steps) == 1
        paired_spec = released[1].run.fork_steps[0]

        # Compare paired child return against constructing a full 4-step episode (2-step prefix + 2-step child suffix).
        c_full_arrays = CreditStepArrays(
            in_combat=np.zeros(4, dtype=np.bool_),
            battle=np.zeros(4, dtype=np.int32),
            floor_delta=np.concatenate([full_fd[:2], c_fd]),
            act1_boss_delta=np.concatenate([full_a1[:2], c_a1]),
            act2_boss_delta=np.concatenate([full_a2[:2], c_a2]),
            act3_first_boss_delta=np.concatenate([full_a3[:2], c_a3]),
            floors_so_far=np.array([0, 3, 6, 7], dtype=np.int32),
            hp_fraction=np.ones(4, dtype=np.float32),
        )
        c_full_r = step_milestone_rewards_numpy(
            c_full_arrays, victory=True, ascension=0, config=reward_cfg,
            gamma=gamma, progress_scale_override=reward_cfg.macro_progress_scale,
        )
        expected_child = float(c_full_r[2]) + gamma * float(c_full_r[3])
        assert paired_spec.returns[1] == pytest.approx(expected_child, abs=1e-12)


def test_completed_streaming_run_resume_with_forking_does_not_hit_batch_adapter() -> None:
    """Resuming when initial_completed >= rounds with asyncPipelineLag >= 2 & forking enabled must succeed."""
    import asyncio
    from types import SimpleNamespace

    from autospire.config import TrainingConfig
    from autospire.training.online import _OnlineTrainer

    cfg_fields = TrainingConfig.from_json({
        "rounds": 2,
        "groupsPerRound": 2,
        "groupSize": 1,
        "asyncPipelineLag": 2,
        "trainingSeed": 11,
        "checkpointEveryRounds": 1,
        "learningRate": 1e-4,
        "rolloutConcurrency": 2,
        "rolloutBatchSize": 2,
        "forking": {"enabled": True, "maxBranches": 2},
        "engine": {"fork": "vendor/spire-sim", "character": "Ironclad", "decisionBudget": 30, "timeoutSeconds": 5},
    })
    trainer = object.__new__(_OnlineTrainer)
    trainer._configuration = cfg_fields
    trainer.training_state = SimpleNamespace(
        version=SimpleNamespace(completed_rounds=2, policy_id="p:2", optimizer_updates=8),
    )
    events: list[dict[str, object]] = []

    async def _noop_async(*_a: object, **_k: object) -> None:
        return None

    trainer.evaluate = _noop_async  # type: ignore[method-assign]
    trainer._bridge = SimpleNamespace(install=_noop_async, seal_graphs=_noop_async)  # type: ignore[assignment]
    trainer._cpu_sampler = SimpleNamespace(sample=lambda: None)  # type: ignore[assignment]
    trainer._publisher = SimpleNamespace(publish=_noop_async, close=_noop_async)  # type: ignore[assignment]
    trainer._emit = events.append  # type: ignore[assignment]
    trainer._run_id = "run-done"
    trainer._drain_commit = _noop_async  # type: ignore[method-assign]
    trainer._drain_releasing = _noop_async  # type: ignore[method-assign]
    trainer._committing = None
    trainer._releasing = None
    trainer._last_commit = 0.0

    asyncio.run(trainer.run())
    assert events and events[-1]["type"] == "rloo_completed"


def test_b2_strict_k_admission_and_config_wiring() -> None:
    """Strict-K prevents free_fork_slots=1 from downgrading a desired K=3 fork to K=2."""
    from pathlib import Path

    from autospire.config import ModelConfig, TrainingConfig, read_config, validate_rl_training_config

    cfg_strict = ForkingConfig(
        enabled=True,
        max_branches=3,
        min_action_prob=0.05,
        max_top1_prob=0.85,
        min_entropy=0.20,
        min_floor=1,
        max_act=3,
        scene_weights={"card_select": 1.0, "meta": 1.0},
        fork_loss_weight=12.0,
        max_forks_per_root=3,
        require_full_branches=True,
    )
    p3 = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    ent3 = _softmax_entropy(p3)
    # desired_k=3 with only 1 free slot -> skip (0) instead of starving K=3 into K=2!
    assert select_fork_branch_count(
        probs_or_logps=p3, top1_prob=0.45, entropy=ent3,
        scene_kind="card_select", act=3, floor=35, config=cfg_strict, recent_win_rate=0.4,
        free_fork_slots=1, remaining_round_fork_budget=10, rng_draw=0.0,
    ) == 0
    # With 2 free slots -> triggers full K=3.
    assert select_fork_branch_count(
        probs_or_logps=p3, top1_prob=0.45, entropy=ent3,
        scene_kind="card_select", act=3, floor=35, config=cfg_strict, recent_win_rate=0.4,
        free_fork_slots=2, remaining_round_fork_budget=10, rng_draw=0.0,
    ) == 3
    # A 2-action state (desired_k=2) still triggers cleanly with 1 free slot.
    p2 = np.array([0.60, 0.40], dtype=np.float64)
    assert select_fork_branch_count(
        probs_or_logps=p2, top1_prob=0.60, entropy=_softmax_entropy(p2),
        scene_kind="meta", act=3, floor=35, config=cfg_strict, recent_win_rate=0.4,
        free_fork_slots=1, remaining_round_fork_budget=10, rng_draw=0.0,
    ) == 2

    # Preset YAML validates and wires forkLossWeight into rloo_options.
    repo = Path(__file__).resolve().parents[2]
    m_cfg = ModelConfig.from_json(read_config(repo / "configs/models/scene-l8-d256-moe-v8.yaml"))
    t_cfg = TrainingConfig.from_json(read_config(repo / "configs/training/ppo-384x1-g4-v8-ytree.yaml"))
    validate_rl_training_config(m_cfg, t_cfg)
    assert t_cfg.forking is not None and t_cfg.forking.enabled
    assert t_cfg.forking.require_full_branches is True
    assert t_cfg.forking.max_forks_per_root == 3
    assert t_cfg.forking.fork_loss_weight == pytest.approx(12.0)
    assert t_cfg.rloo_options.fork_loss_weight == pytest.approx(12.0)


def test_b2_family_buffer_multi_forks_per_root_and_partial_degradation() -> None:
    """One root can hold multiple K-way families; partial failure degrades only the failed family."""
    from types import SimpleNamespace

    from autospire.config import RewardConfig
    from autospire.engine import EffectiveStart
    from autospire.rollouts.native_steps import RecipeEpisode, _Attempt
    from autospire.rollouts.qualification import GroupPlan
    from autospire.rollouts.trajectory import ArchiveOutcome
    from autospire.rollouts.ytree_families import FamilyBuffer
    from autospire.training.critic_credit import CreditStepArrays

    cfg = ForkingConfig(
        enabled=True,
        max_branches=3,
        min_action_prob=0.05,
        max_top1_prob=0.85,
        min_entropy=0.20,
        min_floor=1,
        max_act=3,
        scene_weights={"card_select": 1.0, "map": 1.0},
        max_fork_budget_fraction=1.0,
        max_forks_per_root=3,
        require_full_branches=True,
    )
    buf = FamilyBuffer(
        root_capacity=4, config=cfg, reward_config=RewardConfig(), gamma=1.0, training_seed=77,
    )
    # Round budget is decoupled (4x fork_reserve) so short suffixes do not hit mid-round cliffs.
    assert buf.fork_reserve == 4
    assert buf.remaining_round_fork_budget == 16

    plan = GroupPlan.create(
        EffectiveStart(seed="SEED-M", character="Ironclad", ascension=10),
        policy_id="p:0", group_size=1, policy_seed=1001,
    )
    r0 = plan.slots[0].run_id
    buf.register_roots([plan])

    lp3 = [math.log(0.45), math.log(0.35), math.log(0.20)]
    ent3 = _softmax_entropy(np.exp(lp3))
    # Fork 1 at step_index=1 (visible_key=101, K=3 -> 2 children)
    p1 = buf.plan_batch_forks(
        slots=[0], run_ids=[r0], characters=["Ironclad"], scene_kinds=[1], acts=[1], floors=[2],
        positions=[1], policy_seeds=[1001], visible_keys=[101], action_counts=[3], reset_flags=[False],
        main_ordinals=[0], kway_ordinals=[[0, 1, 2]], kway_base_logps=[lp3],
        kway_top1_probs=[0.45], kway_entropies=[ent3], kway_eligible_counts=[3],
    )
    assert len(p1) == 1 and len(p1[0].requests) == 2
    buf.commit_batch_forks(p1, [4, 5], current_epoch=0, current_round=0, dispatched_at=0.0)

    # Fork 2 on the SAME root at step_index=3 (visible_key=103, K=3 -> 2 children)
    p2 = buf.plan_batch_forks(
        slots=[0], run_ids=[r0], characters=["Ironclad"], scene_kinds=[2], acts=[2], floors=[18],
        positions=[3], policy_seeds=[1001], visible_keys=[103], action_counts=[3], reset_flags=[False],
        main_ordinals=[0], kway_ordinals=[[0, 2, 1]], kway_base_logps=[[lp3[0], lp3[2], lp3[1]]],
        kway_top1_probs=[0.45], kway_entropies=[ent3], kway_eligible_counts=[3],
    )
    assert len(p2) == 1 and len(p2[0].requests) == 2
    buf.commit_batch_forks(p2, [6, 7], current_epoch=0, current_round=0, dispatched_at=0.0)
    assert buf.free_fork_slots == 0

    # Family 1's children both complete cleanly BEFORE parent ends.
    for req, ret in zip(p1[0].requests, (4.0, 0.0), strict=True):
        ch = buf.pop_ended_child(req.child_run_id)
        assert ch is not None
        assert buf.on_child_completed(
            ch, suffix_return=ret, failure_reason=None, wall_ms=1.0, now=1.0, current_epoch=0,
        ) is None

    # Parent finishes while Family 2's children are still running -> held cleanly.
    steps = tuple(SimpleNamespace(visible_key=100 + i, has_choice=True) for i in range(5))
    arrays = CreditStepArrays(
        in_combat=np.zeros(5, dtype=np.bool_),
        battle=np.zeros(5, dtype=np.int32),
        floor_delta=np.ones(5, dtype=np.int32),
        act1_boss_delta=np.zeros(5, dtype=np.int32),
        act2_boss_delta=np.zeros(5, dtype=np.int32),
        act3_first_boss_delta=np.zeros(5, dtype=np.int32),
        floors_so_far=np.arange(1, 6, dtype=np.int32),
        hp_fraction=np.ones(5, dtype=np.float32),
    )
    ep = RecipeEpisode(
        run_id=r0, steps=steps, behavior_logps=tuple([lp3[0]] * 5),  # type: ignore[arg-type]
        outcome=ArchiveOutcome(result="victory", source="mock"), progress=None, ascension=10,
        policy_id="p:0", critic_inputs=None, critic_credit=arrays,
    )
    assert buf.on_parent_materialized(
        plan, _Attempt({}, run=ep), None, parent_attempt=0, current_epoch=0,
    ) is None

    # Family 2 child 1 fails -> Family 2 degrades AND parent releases immediately with Family 1 preserved!
    ch2a = buf.pop_ended_child(p2[0].requests[0].child_run_id)
    assert ch2a is not None
    released = buf.on_child_completed(
        ch2a, suffix_return=None, failure_reason="child_budget", wall_ms=1.0, now=1.0, current_epoch=0,
    )
    assert released is not None and released[1].run is not None
    assert len(released[1].run.fork_steps) == 1
    assert released[1].run.fork_steps[0].step_index == 1

    # Family 2 child 2 arriving late is ignored harmlessly.
    ch2b = buf.pop_ended_child(p2[0].requests[1].child_run_id)
    assert ch2b is not None
    assert buf.on_child_completed(
        ch2b, suffix_return=1.0, failure_reason=None, wall_ms=1.0, now=1.0, current_epoch=0,
    ) is None
    assert buf.pending_family_count == 0


def test_b2_fork_loss_weight_scales_only_fork_gradient() -> None:
    """fork_loss_weight scales only the forked step's actor loss/gradient, leaving normal steps & KL 1x."""
    from autospire.training.rloo_update import PolicyStat, _policy_report_core_fork

    for off_policy in (False, True):
        grads: dict[float, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for weight in (1.0, 12.0):
            cur = torch.tensor([-0.5, -0.8], dtype=torch.float32, requires_grad=True)
            ent = torch.tensor([0.6, 0.7], dtype=torch.float32)
            # Row 0: normal step; Row 1: forked K=3 step.
            # Metadata rows: (combat_mask, adv, p_scale, ent_scale, behavior_logp, tail_scale, char_idx)
            metadata = torch.tensor([
                [0.0, 0.0],     # combat_mask
                [1.0, 0.0],     # adv (unused on fork row)
                [0.5, 0.5],     # p_scale
                [0.0, 0.0],     # ent_scale
                [-0.5, -0.8],   # behavior_logp
                [0.0, 0.0],     # tail_scale
                [0.0, 0.0],     # char_idx
            ], dtype=torch.float32)
            fork_lp = torch.tensor([[-0.5, 0.0, 0.0], [-0.8, -1.1, -1.5]], dtype=torch.float32, requires_grad=True)
            fork_beh = fork_lp.detach().clone()
            fork_adv = torch.tensor([[0.0, 0.0, 0.0], [0.4, -0.3, -0.1]], dtype=torch.float32)
            fork_mask = torch.tensor([[False, False, False], [True, True, True]], dtype=torch.bool)
            is_fork = torch.tensor([False, True], dtype=torch.bool)

            total, row = _policy_report_core_fork(
                cur, ent, metadata, None, None, None, None, None, None, None, None, None,
                fork_lp, fork_beh, fork_adv, None, fork_mask, is_fork,
                policy_active=True, off_policy=off_policy, at_proximal=True,
                entropy_enabled=False, ppo_clip_eps=0.2, proximal_weight_clip=2.0,
                fork_loss_weight=weight,
            )
            total.backward()
            assert cur.grad is not None and fork_lp.grad is not None
            grads[weight] = (cur.grad.clone(), fork_lp.grad.clone(), float(row[0, PolicyStat.FORK_STEPS].item()))

        # Normal step gradient unchanged; fork step gradient scaled by exact 12.0x; FORK_STEPS unchanged (1.0).
        torch.testing.assert_close(grads[12.0][0], grads[1.0][0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(grads[12.0][1], grads[1.0][1] * 12.0, atol=1e-6, rtol=1e-6)
        assert grads[1.0][2] == 1.0 and grads[12.0][2] == 1.0


def test_actor_hotpath_unpack_array_matches_list_unpack() -> None:
    """NumPy _unpack_packed_draws_array must match _unpack_packed_draws identically for K=1..4."""
    from autospire.torch_model.actor_graph import _unpack_packed_draws, _unpack_packed_draws_array

    rng = np.random.default_rng(123)
    for k in (1, 2, 3, 4):
        n = 17
        rows = 2 if k == 1 else (2 * k + 3)
        arr = np.zeros((rows, n), dtype=np.float32)
        if k == 1:
            arr[0] = rng.integers(0, 8, size=n).astype(np.float32)
            arr[1] = -rng.uniform(0.1, 3.0, size=n).astype(np.float32)
        else:
            arr[:k] = rng.integers(0, 8, size=(k, n)).astype(np.float32)
            arr[k : 2 * k] = -rng.uniform(0.1, 3.0, size=(k, n)).astype(np.float32)
            arr[2 * k] = rng.uniform(0.2, 0.9, size=n).astype(np.float32)
            arr[2 * k + 1] = rng.uniform(0.1, 1.5, size=n).astype(np.float32)
            arr[2 * k + 2] = rng.integers(1, 5, size=n).astype(np.float32)
        for read_logps in (False, True):
            ref = _unpack_packed_draws(arr.tolist(), k, read_logps=read_logps)
            fast = _unpack_packed_draws_array(arr, k, read_logps=read_logps)
            assert fast == ref


def test_slot_filtered_critic_prefilters_fork_children_before_rust_pack_and_gpu_forward() -> None:
    """_SlotFilteredCriticRecorder must exclude fork_child items BEFORE pack_actor_critic_batches_native & GPU forward."""
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from typing import Any

    from autospire.config import CriticConfig, ModelConfig
    from autospire.engine.native import load_native_extension
    from autospire.engine.rollout import NativeRollout
    from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids
    from autospire.torch_model.recipe_runtime import _SlotFilteredCriticRecorder, recipe_policy
    from kernels.torch_device import DeviceExecutor

    repo = Path(__file__).resolve().parents[2]
    ext = load_native_extension()
    vocab = InstalledVocabulary.load(ext, repo, repo / "vendor/spire-sim")
    model = recipe_policy(
        vocab.table_size,
        ModelConfig(32, 2, "AB", critic=CriticConfig(layers=1)),
        critic_move_count=len(vocab.moves),
        device="cpu",
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    )
    model.eval()

    starts = [
        ("ironclad", f"CRITFLT{i}", 0, f"run-{i}", i, 10 + i, True, False)
        for i in range(4)
    ]
    engine = NativeRollout.new_batched(
        vocab, starts, workers=2, privileged=True, timeout_ms=5000, max_steps=10,
        capacity=4, scene_depth=model.noncombat_map_depth,
    )
    try:
        batch, _ended, _done = engine.take_batch(4, 4, 4096, 200)
        assert batch is not None and len(batch) == 4
        t_counts = list(batch.token_counts)
        total_rows = sum(1 + int(tc) for tc in t_counts)
        ctx = torch.randn((total_rows, 32), dtype=torch.float32)

        # Keep only items 0 and 2 (pretending 1 and 3 are fork_child slots).
        keep_mask = (True, False, True, False)
        vkeys = [int(k) for k in batch.visible_keys]

        with (
            DeviceExecutor("test-actor", torch.device("cpu")) as dev_exec,
            ThreadPoolExecutor(max_workers=1) as prep_exec,
        ):
            rec_all = _SlotFilteredCriticRecorder(
                get_model=lambda: model, actor_executor=dev_exec, get_prepare_executor=lambda: prep_exec, enabled=True,
            )
            rec_all.enqueue_filtered(batch, ctx, None, keep_mask=None)
            vals_all = rec_all.flush()
            assert len(vals_all) == 4

            eval_batch_sizes: list[int] = []
            orig_eval = model.evaluate_actor_critic_batch

            def _spy_eval(plan: Any, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                out = orig_eval(plan, context)
                eval_batch_sizes.append(int(out[0].shape[0]))
                return out

            model.evaluate_actor_critic_batch = _spy_eval  # type: ignore[method-assign]
            try:
                rec_flt = _SlotFilteredCriticRecorder(
                    get_model=lambda: model, actor_executor=dev_exec, get_prepare_executor=lambda: prep_exec, enabled=True,
                )
                rec_flt.enqueue_filtered(batch, ctx, None, keep_mask=keep_mask)
                vals_flt = rec_flt.flush()
            finally:
                model.evaluate_actor_critic_batch = orig_eval  # type: ignore[method-assign]

            # Critic GPU forward MUST only evaluate the 2 kept root items, NOT all 4!
            assert eval_batch_sizes == [2]
            assert set(vals_flt.keys()) == {vkeys[0], vkeys[2]}
            for vk in (vkeys[0], vkeys[2]):
                assert vals_flt[vk][0] == pytest.approx(vals_all[vk][0], abs=1e-6)
                assert vals_flt[vk][1] == pytest.approx(vals_all[vk][1], abs=1e-6)

        # Also verify Pass-2 Rust PyActorBatch fast paths: max_action_count, fork_candidates, cached visible_keys.
        assert batch.max_action_count == max(batch.action_counts)
        assert batch.visible_keys == tuple(batch._raw.visible_keys)
        sparse = batch.fork_candidates([0, 2])
        assert sparse[0] == [batch.run_ids[0], batch.run_ids[2]]
        assert sparse[1] == [batch.characters[0], batch.characters[2]]
        assert sparse[6] == [batch.visible_keys[0], batch.visible_keys[2]]
        assert sparse[7] == [batch.action_counts[0], batch.action_counts[2]]
        # Submit with errors=None exercises Rust Option<Vec<Option<String>>> zero-alloc fast path.
        engine.submit_batch(batch, [0, 0, 0, 0], [-0.5, -0.5, -0.5, -0.5], None)
    finally:
        engine.close()


def test_pass2_review_fixes_capacity_skips_and_cached_child_slots() -> None:
    """Win-rate/NaN rejections must not pollute capacity_skips, and fork_child_slots cache tracks mutations."""
    from autospire.config import RewardConfig
    from autospire.engine import EffectiveStart
    from autospire.rollouts.qualification import GroupPlan
    from autospire.rollouts.ytree_families import FamilyBuffer

    cfg = ForkingConfig(
        enabled=True,
        max_branches=3,
        min_action_prob=0.05,
        max_top1_prob=0.85,
        min_entropy=0.20,
        min_floor=1,
        max_act=3,
        min_win_rate=0.20,
        max_win_rate=0.80,
        scene_weights={"card_select": 1.0},
        max_fork_budget_fraction=0.5,
        require_full_branches=True,
    )
    # root_capacity=2, budget=0.5 -> fork_reserve=max(2, 1)=2; reserve 1 slot so free_now=1 (< desired_k-1=2).
    buf = FamilyBuffer(
        root_capacity=2, config=cfg, reward_config=RewardConfig(), gamma=1.0, training_seed=5,
        win_rate_provider=lambda _c: 0.05,  # outside [0.20, 0.80]
    )
    buf.in_flight_children = 1  # free_now == 1
    p0 = GroupPlan.create(EffectiveStart(seed="WR0", character="Ironclad", ascension=10), policy_id="p:0", group_size=1, policy_seed=1)
    buf.register_roots([p0])
    r0 = p0.slots[0].run_id
    lp3 = [math.log(0.45), math.log(0.35), math.log(0.20)]

    # Win-rate rejected & NaN top1 rejected -> MUST NOT increment capacity_skips!
    planned = buf.plan_batch_forks(
        slots=[0, 0], run_ids=[r0, r0], characters=["Ironclad", "Ironclad"], scene_kinds=[1, 1],
        acts=[2, 2], floors=[10, 10], positions=[5, 6], policy_seeds=[1, 1], visible_keys=[10, 11],
        action_counts=[3, 3], reset_flags=[False, False], main_ordinals=[0, 0],
        kway_ordinals=[[0, 1, 2], [0, 1, 2]], kway_base_logps=[lp3, lp3],
        kway_top1_probs=[0.45, float("nan")], kway_entropies=[1.0, 1.0], kway_eligible_counts=[3, 3],
    )
    assert planned == []
    diag = buf.drain_round_diagnostics(episodes=[], sampled_critic_values={})
    assert diag["fork_fallback_breakdown"]["capacity_skips"] == 0  # type: ignore[index]

    # Cached fork_child_slots returns same object when unchanged and invalidates on commit/pop.
    s1 = buf.fork_child_slots
    assert buf.fork_child_slots is s1 and s1 == frozenset()
