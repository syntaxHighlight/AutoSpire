"""Behavioral verification tests for dual-timescale SMDP GAE, action head softcap/tail barrier, proximal KL, and trunk grad scaling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig, ModelConfig, RewardConfig, TrainingConfig
from autospire.recipes import RecipeAction
from autospire.representation.critic_inputs import CriticInputs
from autospire.torch_model.action_head import ActionHead
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.torch_model.static_buckets import default_actor_bucket
from autospire.training.critic_credit import (
    CriticCreditStep,
    continuous_gae_numpy,
    dual_timescale_gae_numpy,
    extract_credit_step_arrays,
    step_milestone_rewards_numpy,
)
from tests.autospire._support_fields import base_training_fields as _base_training_fields


def test_dual_timescale_smdp_gae_preserves_early_strategic_credit() -> None:
    # Simulate a 400-step winning run: 40 strategic decisions interleaved with 360 combat steps.
    steps: list[CriticCreditStep] = []
    for i in range(400):
        is_combat = (i % 10) != 0
        steps.append(CriticCreditStep(in_combat=is_combat, battle=i // 10, floor_delta=0, floors_so_far=i // 10))
    arrays = extract_credit_step_arrays(steps)
    rewards = np.zeros(400, dtype=np.float64)
    rewards[-1] = 4.0
    zeros = np.zeros(400, dtype=np.float64)

    single_adv, _ = continuous_gae_numpy(rewards, zeros, gamma=1.0, gae_lambda=0.99, monte_carlo_mix=0.0)
    dual_adv, micro_ret, macro_ret = dual_timescale_gae_numpy(
        rewards,
        zeros,
        zeros,
        arrays.in_combat,
        gamma=1.0,
        combat_lambda=0.99,
        macro_lambda=0.97,
        combat_mc_mix=0.0,
        strategic_mc_mix=0.15,
    )

    # Single-scale GAE decays Floor-1 strategic credit by 0.99^399 ≈ 0.018.
    # Dual-timescale SMDP GAE contracts only over the ~40 strategic decisions + 0.15 MC mix (>15x larger).
    assert single_adv[0] < 0.08
    assert dual_adv[0] > 15.0 * single_adv[0]
    assert macro_ret[0] == pytest.approx(4.0 * (0.97**39), rel=1e-6)
    assert dual_adv[0] == pytest.approx(0.85 * macro_ret[0] + 0.15 * 4.0, rel=1e-6)
    # Combat steps still strictly follow micro-scale continuous GAE.
    combat_mask = arrays.in_combat
    np.testing.assert_allclose(dual_adv[combat_mask], single_adv[combat_mask], atol=1e-10)
    np.testing.assert_allclose(micro_ret, single_adv, atol=1e-10)


def test_conservative_pbrs_has_exact_zero_telescoping_sum() -> None:
    steps = (
        CriticCreditStep(False, battle=0, floor_delta=0, floors_so_far=0),
        CriticCreditStep(True, battle=1, floor_delta=1, act1_boss_delta=1, floors_so_far=17),
        CriticCreditStep(False, battle=1, floor_delta=1, floors_so_far=18),
        CriticCreditStep(True, battle=2, floor_delta=1, act2_boss_delta=1, floors_so_far=34),
        CriticCreditStep(True, battle=3, floor_delta=1, floors_so_far=50),
    )
    arrays = extract_credit_step_arrays(steps)
    pure = RewardConfig(progress_scale=0.0, pbrs_scale=0.0)
    pbrs = RewardConfig(progress_scale=0.0, pbrs_scale=0.5)

    for victory in (False, True):
        r_pure = step_milestone_rewards_numpy(arrays, victory=victory, ascension=0, config=pure)
        r_pbrs = step_milestone_rewards_numpy(arrays, victory=victory, ascension=0, config=pbrs)
        # Intermediate rewards differ (dense signal), but total undiscounted return is strictly invariant!
        assert not np.allclose(r_pure, r_pbrs)
        assert float(r_pbrs.sum()) == pytest.approx(float(r_pure.sum()), abs=1e-12)


def test_centered_softcap_is_shift_invariant_and_tail_barrier_revives_buried_options() -> None:
    # Test L_tail: buried strategic option (p << 0.02/3) gets positive barrier & leaf gradient,
    # while group-level prior projection (group_scorer_out_w) receives strictly zero gradient,
    # and adding a constant bias (+100.0) to raw leaf/group logits leaves centered-softcap log_probs invariant.
    torch.manual_seed(7)
    head = ActionHead(
        8, 2,
        num_operations=4,
        logit_softcap=24.0,
        scene_logit_softcaps={"combat": 24.0, "card_select": 12.0, "map": 12.0, "meta": 12.0},
        group_logit_softcap=16.0,
    )
    # 1 strategic card_select decision with 2 groups: group 0 has 3 options, group 1 has 1 (skip).
    context = torch.ones((4, 8), dtype=torch.float32)
    context[1, 0] = 3.0
    context[2, 1] = 3.0
    context[3, 1] = 3.0
    with torch.no_grad():
        for m in (head.cross_attn, head.cross_attn2, head.group_attn):
            for p in m.parameters():
                p.zero_()
        head.operation_embeddings.weight.zero_()
        head.ref_role_embeddings.weight.zero_()
        head.scalar_proj.weight.zero_()
        head.scene_film.weight.zero_()
        head.scorer_in.weight.zero_()
        head.scorer_in.weight[0, 0] = 3.0
        head.scorer_out_w.zero_()
        head.scorer_out_w[1, 0] = 0.7  # card_select row: buries options 1 & 2 (p < 1e-4) within softcap=12

    action_ops = torch.zeros((1, 4), dtype=torch.int32)
    action_groups = torch.tensor([[0, 0, 0, 1]], dtype=torch.int32)
    action_refs = torch.tensor([[[1, -1, -1], [2, -1, -1], [3, -1, -1], [2, -1, -1]]], dtype=torch.int32)
    action_scalars = torch.zeros((1, 4, 15), dtype=torch.float32)
    summary_indices = torch.zeros((1,), dtype=torch.int32)

    strat_scores = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.ones((1,), dtype=torch.int32),
        summary_indices=summary_indices,
        compute_dtype=torch.float32,
        compute_entropy=False,
        compute_tail_barrier=True,
        tail_uniform_mass=0.02,
    )
    # Shift-invariance check: adding +100.0 to scorer_out_b and group_scorer_out_b must not change log_probs.
    with torch.no_grad():
        head.scorer_out_b.add_(100.0)
        head.group_scorer_out_b.add_(100.0)
        shifted_scores = head.score_dense(
            context,
            action_ops=action_ops,
            action_groups=action_groups,
            action_refs=action_refs,
            action_scalars=action_scalars,
            decision_scene_kinds=torch.ones((1,), dtype=torch.int32),
            summary_indices=summary_indices,
            compute_dtype=torch.float32,
            compute_entropy=False,
        )
        head.scorer_out_b.sub_(100.0)
        head.group_scorer_out_b.sub_(100.0)
    torch.testing.assert_close(shifted_scores.log_probs, strat_scores.log_probs.detach(), atol=1e-5, rtol=1e-5)
    assert strat_scores.tail_barrier is not None and strat_scores.tail_barrier.item() > 0.0
    assert strat_scores.dead_option is not None and strat_scores.dead_option.item() > 0.0
    assert strat_scores.raw_max_gap is not None and strat_scores.raw_max_gap.item() > 10.0
    assert strat_scores.strat_multi_mask is not None and strat_scores.strat_multi_mask.item() == 1.0

    leaf_grad, group_grad = torch.autograd.grad(
        strat_scores.tail_barrier.sum(), (head.scorer_out_w, head.group_scorer_out_w), allow_unused=True,
    )
    assert leaf_grad is not None and leaf_grad.abs().sum().item() > 0.0
    assert group_grad is None or group_grad.abs().sum().item() == 0.0

    # Combat scene (scene_kind == 0) never incurs strategic L_tail barrier.
    combat_scores = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.zeros((1,), dtype=torch.int32),
        summary_indices=summary_indices,
        compute_dtype=torch.float32,
        compute_entropy=False,
        compute_tail_barrier=True,
        tail_uniform_mass=0.02,
    )
    assert combat_scores.tail_barrier is not None and combat_scores.tail_barrier.item() == 0.0
    assert combat_scores.strat_multi_mask is not None and combat_scores.strat_multi_mask.item() == 0.0


def test_critic_trunk_grad_scale_scales_only_shared_trunk_gradients() -> None:
    torch.manual_seed(29)
    cfg_full = ModelConfig(
        16, 2, "A", precision="float32",
        critic=CriticConfig(layers=1, stop_gradient=False, trunk_grad_scale=1.0),
    )
    cfg_scaled = ModelConfig(
        16, 2, "A", precision="float32",
        critic=CriticConfig(layers=1, stop_gradient=False, trunk_grad_scale=0.2),
    )
    m_full = recipe_policy(16, cfg_full, critic_move_count=2, device="cpu")
    m_scaled = recipe_policy(16, cfg_scaled, critic_move_count=2, device="cpu")
    m_scaled.load_state_dict(m_full.state_dict())

    from tests.autospire.conftest import native_decision, native_step

    frame = native_decision(
        "r", [[1], [2]], sections=(("combat", 1), ("hand", 1)),
        actions=(RecipeAction("end_turn", 0, ()),),
    )
    step = native_step(frame, frame, 0)
    priv = (CriticInputs(frame.revision, None, None, None, None, None),)
    req = (((step,), (0,), (False,)),)

    out_full = m_full.training_batch_losses(req, critic_inputs=priv, policy_grad=False).critic_output
    out_scaled = m_scaled.training_batch_losses(req, critic_inputs=priv, policy_grad=False).critic_output
    assert out_full is not None and out_scaled is not None
    (out_full.value_logits.square().mean() + out_full.macro_value_logits.square().mean()).backward()
    (out_scaled.value_logits.square().mean() + out_scaled.macro_value_logits.square().mean()).backward()

    trunk_g_full = m_full.scene.blocks[0].self_attention.qkv_proj.weight.grad
    trunk_g_scaled = m_scaled.scene.blocks[0].self_attention.qkv_proj.weight.grad
    critic_g_full = m_full.critic.readout.weight.grad
    critic_g_scaled = m_scaled.critic.readout.weight.grad
    assert trunk_g_full is not None and trunk_g_scaled is not None
    assert critic_g_full is not None and critic_g_scaled is not None
    torch.testing.assert_close(trunk_g_scaled, trunk_g_full * 0.2, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(critic_g_scaled, critic_g_full, atol=1e-5, rtol=1e-4)


def test_v8_static_bucket_spec_and_rejects_removed_fields() -> None:
    spec = default_actor_bucket(4)
    assert spec.batch == 4 and spec.action_k_cap == 32
    base_model = {"width": 32, "heads": 2, "sceneLayers": "A", "precision": "float32"}
    for key, val in (("strategyAdapterRank", 16), ("explorationStyles", 4), ("sceneExperts", {"layers": "A", "expertWidth": 16})):
        with pytest.raises(ValueError, match=key):
            ModelConfig.from_json({**base_model, key: val})
    for key, val in (("exploration", {}), ("plateau", {}), ("neutralDistillWeight", 0.02)):
        with pytest.raises(ValueError, match=key):
            TrainingConfig.from_json(_base_training_fields(**{key: val}))


def test_off_policy_update_kl_matches_true_proximal_kl() -> None:
    """Verify D_update = KL(nu || pi) under behavior mu != nu on both exact full-action & IS fallback paths."""
    import math

    import torch

    from autospire.training.rloo_math import RLOOOptions, TrainingBatchLosses
    from autospire.training.rloo_update import PolicyReportHost, ProximalBatch, _batch_report, _Reports

    opts = RLOOOptions(ppo_epochs=1, update_minibatches=2, target_kl=0.015)

    for mu_p, nu_p, pi_p, expected_kl in (
        # False-stop counterexample under old unweighted mu sampling (old=0.017479 > 0.015, true=0.013162 < 0.015).
        (0.04, 0.03, 0.01, 0.013162),
        # Missed-stop counterexample under old unweighted mu sampling (old=0.012017 < 0.015, true=0.017898 > 0.015).
        (0.02, 0.03, 0.008, 0.017898),
    ):
        # Construct exact frequency batch matching mu = (mu_p, 1 - mu_p) with N=100 samples.
        n0 = int(round(mu_p * 100))
        n1 = 100 - n0
        n = n0 + n1
        cur_chosen = torch.tensor([math.log(pi_p)] * n0 + [math.log(1.0 - pi_p)] * n1, dtype=torch.float32)
        nu_chosen = torch.tensor([math.log(nu_p)] * n0 + [math.log(1.0 - nu_p)] * n1, dtype=torch.float32)
        mu_chosen = np.array([math.log(mu_p)] * n0 + [math.log(1.0 - mu_p)] * n1, dtype=np.float32)
        host = np.zeros((7, n), dtype=np.float32)
        host[0] = 1.0  # combat_mask
        host[1] = 1.0  # adv
        host[2] = 1.0 / n  # p_scale
        host[4] = mu_chosen
        prepared = PolicyReportHost(n, n, True, host)

        # 1. Exact full-action path (all_log_probs supplied)
        nu_full = torch.tensor([[math.log(nu_p), math.log(1.0 - nu_p)]] * n, dtype=torch.float32)
        pi_full = torch.tensor([[math.log(pi_p), math.log(1.0 - pi_p)]] * n, dtype=torch.float32)
        losses_full = TrainingBatchLosses(
            log_probs=cur_chosen, entropies=torch.zeros(n), all_log_probs=pi_full,
        )
        _, row_full, _ = _batch_report(
            losses_full, opts, reports=_Reports(), debug_validation=False,
            audit_behavior=False, off_policy=True, at_proximal=False,
            prepared=prepared, uploaded=None,
            proximal_batch=ProximalBatch(selected_logps=nu_chosen, all_logps=nu_full),
        )
        kl_full = float(row_full[0, 8].item() / row_full[0, 10].item())
        assert kl_full == pytest.approx(expected_kl, abs=2e-5)

        # 2. Scalar importance-weighted fallback path (all_log_probs=None)
        losses_scalar = TrainingBatchLosses(log_probs=cur_chosen, entropies=torch.zeros(n))
        _, row_scalar, _ = _batch_report(
            losses_scalar, opts, reports=_Reports(), debug_validation=False,
            audit_behavior=False, off_policy=True, at_proximal=False,
            prepared=prepared, uploaded=None,
            proximal_batch=ProximalBatch(selected_logps=nu_chosen, all_logps=None),
        )
        kl_scalar = float(row_scalar[0, 8].item() / row_scalar[0, 10].item())
        assert kl_scalar == pytest.approx(expected_kl, abs=2e-5)

    # Identical distributions in FP32 must yield exact zero KL (guards against BF16 quantization drift ~0.0035).
    n = 16
    uni_lp = torch.full((n, 4), math.log(0.25), dtype=torch.float32)
    host_zero = np.zeros((7, n), dtype=np.float32)
    host_zero[0] = 1.0
    host_zero[1] = 1.0
    host_zero[2] = 1.0 / n
    host_zero[4] = math.log(0.25)
    _, row_zero, _ = _batch_report(
        TrainingBatchLosses(log_probs=uni_lp[:, 0], entropies=torch.zeros(n), all_log_probs=uni_lp),
        opts, reports=_Reports(), debug_validation=False,
        audit_behavior=False, off_policy=True, at_proximal=False,
        prepared=PolicyReportHost(n, n, True, host_zero), uploaded=None,
        proximal_batch=ProximalBatch(selected_logps=uni_lp[:, 0], all_logps=uni_lp),
    )
    assert float(row_zero[0, 8].item() / row_zero[0, 10].item()) == pytest.approx(0.0, abs=1e-7)


def test_cross_minibatch_prefetcher_orders_batches_and_cancels_inflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from autospire.training import rloo

    submitted: list[object] = []

    def fake_prepare(_model, batch, **_kwargs):
        submitted.append(batch)
        return batch

    monkeypatch.setattr(rloo, "_prepare_joint_batch", fake_prepare)
    mb0 = [f"mb0-{i}" for i in range(5)]
    mb1 = ["mb1-0", "mb1-1"]
    mb_plans = [
        ((), SimpleNamespace(shared_batches=mb0)),
        ((), SimpleNamespace(shared_batches=mb1)),
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        prefetcher = rloo._CrossMinibatchPrefetcher(
            pool,
            None,  # type: ignore[arg-type]
            mb_plans,  # type: ignore[arg-type]
            advantages_by_episode={},
            lambda_returns_by_episode={},
            macro_returns_by_episode={},
            mb_scales=[None, None],  # type: ignore[list-item]
            off_policy=True,
            debug_validation=False,
            cache_batch_metadata=False,
            device=torch.device("cpu"),
            prefetch_depth=3,
        )
        got_mb0 = [prefetcher.pop(0, i) for i in range(len(mb0))]
        got_mb1 = [prefetcher.pop(1, i) for i in range(len(mb1))]
        prefetcher.cancel_all()
    assert got_mb0 == mb0
    assert got_mb1 == mb1
    assert sorted(submitted) == sorted(mb0 + mb1)


@pytest.mark.parametrize("ppo_epochs", [1, 2])
def test_proximal_jit_respects_owner_tag_perm_and_skips_after_early_stop(
    monkeypatch: pytest.MonkeyPatch, ppo_epochs: int,
) -> None:
    """JIT proximal snapshot must match fresh snapshots, respect owner_tag_perm, and skip on early stop."""
    import torch
    from test_rloo import _LARGE_BUDGET, _make_group, _tiny_model, _tiny_optimizer

    from autospire.training.rloo import RLOOOptions, train_rloo

    base = _tiny_model(seed=53)
    perm = torch.arange(base.entities.owner_tag_perm.numel(), dtype=torch.long).flip(0)
    base.entities.set_owner_tag_perm(perm)
    groups = tuple(
        _make_group(base, (1.0 if i % 2 == 0 else 0.0,), actions=((0, 1),), bad_logp=-1.4)
        for i in range(4)
    )
    opts = RLOOOptions(ppo_epochs=ppo_epochs, update_minibatches=4, target_kl=None)

    # 1. JIT run with auto-created snapshot
    m_auto = _tiny_model(seed=53)
    m_auto.entities.set_owner_tag_perm(perm)
    opt_auto = _tiny_optimizer(m_auto, lr=0.02)
    metrics_auto = train_rloo(
        m_auto, opt_auto, groups,
        options=opts, training_memory_budget_bytes=_LARGE_BUDGET,
        off_policy=True, shuffle_seed=77,
    )

    # 2. JIT run with persistent reusable public snapshot must match bit-for-bit
    m_jit = _tiny_model(seed=53)
    m_jit.entities.set_owner_tag_perm(perm)
    opt_jit = _tiny_optimizer(m_jit, lr=0.02)
    snapshot = m_jit.make_public_snapshot()
    metrics_jit = train_rloo(
        m_jit, opt_jit, groups,
        options=opts, training_memory_budget_bytes=_LARGE_BUDGET,
        off_policy=True, shuffle_seed=77, proximal_snapshot=snapshot,
    )

    assert metrics_jit.lag_kl is not None and metrics_jit.lag_kl > 0.0
    assert metrics_jit.update_kl is not None and metrics_jit.update_kl > 0.0
    assert metrics_jit.lag_kl == pytest.approx(metrics_auto.lag_kl, rel=1e-6, abs=1e-7)
    assert metrics_jit.update_kl == pytest.approx(metrics_auto.update_kl, rel=1e-6, abs=1e-7)
    assert metrics_jit.policy_loss == pytest.approx(metrics_auto.policy_loss, rel=1e-6, abs=1e-7)
    for (name, p_jit), (_, p_auto) in zip(m_jit.named_parameters(), m_auto.named_parameters(), strict=True):
        torch.testing.assert_close(p_jit, p_auto, atol=1e-6, rtol=1e-6, msg=f"Parameter mismatch on {name}")

    # 3. Single minibatch + single epoch skips proximal forward completely yet preserves lag_kl
    #    and leaves update_kl as None; KL early stop skips remaining proximal forwards.
    if ppo_epochs == 1:
        m_single = _tiny_model(seed=53)
        m_single.entities.set_owner_tag_perm(perm)
        opt_single = _tiny_optimizer(m_single, lr=0.02)
        single_snap = m_single.make_public_snapshot()
        monkeypatch.setattr(
            single_snap, "proximal_batch_log_probs",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected proximal forward")),
        )
        metrics_single = train_rloo(
            m_single, opt_single, groups,
            options=RLOOOptions(ppo_epochs=1, update_minibatches=1, target_kl=None),
            training_memory_budget_bytes=_LARGE_BUDGET,
            off_policy=True, shuffle_seed=77, proximal_snapshot=single_snap,
        )
        assert metrics_single.lag_kl is not None and metrics_single.lag_kl > 0.0
        assert metrics_single.update_kl is None

        m_stop = _tiny_model(seed=53)
        m_stop.entities.set_owner_tag_perm(perm)
        opt_stop = _tiny_optimizer(m_stop, lr=0.5)
        stop_snap = m_stop.make_public_snapshot()
        jit_calls = 0
        orig_prox = stop_snap.proximal_batch_log_probs

        def count_prox(*args, **kwargs):
            nonlocal jit_calls
            jit_calls += 1
            return orig_prox(*args, **kwargs)

        monkeypatch.setattr(stop_snap, "proximal_batch_log_probs", count_prox)
        metrics_stop = train_rloo(
            m_stop, opt_stop, groups,
            options=RLOOOptions(ppo_epochs=1, update_minibatches=4, target_kl=1e-6),
            training_memory_budget_bytes=_LARGE_BUDGET,
            off_policy=True, shuffle_seed=77, proximal_snapshot=stop_snap,
        )
        assert metrics_stop.kl_early_stop is True
        # MB0 runs at_proximal (0 calls), MB1 triggers early stop (1 call), MB2..3 must be skipped!
        assert jit_calls == 1


@pytest.mark.parametrize("at_proximal", [False, True])
def test_fork_ppo_surrogate_matches_manual_k_independent_sum_and_zero_duplicate_stats(
    at_proximal: bool,
) -> None:
    """K-way fork PPO surrogate matches manual independent sum and never duplicates KL/entropy/tail stats."""
    import torch

    from autospire.training.rloo_math import RLOOOptions, TrainingBatchLosses
    from autospire.training.rloo_update import (
        PolicyReportHost,
        PolicyStat,
        ProximalBatch,
        _batch_report,
        _Reports,
    )

    opts = RLOOOptions(
        ppo_clip_eps=0.2,
        proximal_weight_clip=1.8,
        combat_entropy_weight=0.01,
        between_combat_entropy_weight=0.02,
        tail_barrier_weight=0.05,
    )

    # 3 states, 4 legal actions each:
    # row 0: K=3 fork (ordinals 0, 2, 3), strategic (combat_mask=0)
    # row 1: K=2 fork (ordinals 1, 3, pad=-1), strategic (combat_mask=0)
    # row 2: non-fork (main action 2), combat (combat_mask=1)
    raw_logits = torch.tensor(
        [
            [0.4, -0.3, 0.9, -0.7],
            [-0.2, 0.8, -0.5, 0.1],
            [0.1, -0.4, 0.6, -0.2],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    prox_logits = torch.tensor(
        [
            [0.1, -0.1, 0.4, -0.2],
            [0.2, 0.3, -0.1, -0.3],
            [0.0, -0.2, 0.3, -0.1],
        ],
        dtype=torch.float32,
    )
    beh_logits = torch.tensor(
        [
            [-0.1, 0.0, 0.2, 0.1],
            [0.0, 0.1, 0.0, -0.1],
            [0.2, -0.1, 0.1, -0.2],
        ],
        dtype=torch.float32,
    )
    prox_all = torch.log_softmax(prox_logits, dim=-1)
    beh_all = torch.log_softmax(beh_logits, dim=-1)

    chosen_ord = torch.tensor([0, 1, 2], dtype=torch.long)
    fork_ord_np = np.array([[0, 2, 3], [1, 3, -1], [-1, -1, -1]], dtype=np.int32)
    fork_mask_np = fork_ord_np >= 0
    is_fork_np = fork_mask_np.any(axis=1)
    fork_adv_np = np.array(
        [
            [0.75, -0.45, -0.30],
            [-0.60, 0.60, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    fork_beh_np = np.zeros((3, 3), dtype=np.float32)
    for r in range(3):
        for c in range(3):
            if fork_ord_np[r, c] >= 0:
                fork_beh_np[r, c] = float(beh_all[r, fork_ord_np[r, c]].item())

    host = np.zeros((7, 3), dtype=np.float32)
    host[0] = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # combat_mask
    host[1] = np.array([0.75, -0.60, 0.40], dtype=np.float32)  # main adv
    host[2] = np.full(3, 1.0 / 3.0, dtype=np.float32)  # p_scale
    host[3] = np.array([0.02 / 3.0, 0.02 / 3.0, 0.01 / 3.0], dtype=np.float32)  # ent_scale
    host[4] = np.array([float(beh_all[i, chosen_ord[i]].item()) for i in range(3)], dtype=np.float32)
    host[5] = np.array([0.05 / 3.0, 0.05 / 3.0, 0.0], dtype=np.float32)  # tail_scale
    host[6] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    cur_all = torch.log_softmax(raw_logits, dim=-1)
    cur_probs = cur_all.exp()
    ent = -(cur_probs * cur_all).sum(dim=-1)
    tail_barrier = (raw_logits.square().mean(dim=-1) * 0.1)
    sel_lp = cur_all.gather(1, chosen_ord[:, None]).squeeze(1)
    safe_fo = torch.from_numpy(np.maximum(fork_ord_np, 0)).long()
    fork_lp = torch.where(torch.from_numpy(fork_mask_np), cur_all.gather(1, safe_fo), torch.zeros(3, 3))

    prox_batch = (
        None
        if at_proximal
        else ProximalBatch(
            selected_logps=prox_all.gather(1, chosen_ord[:, None]).squeeze(1),
            all_logps=prox_all,
        )
    )

    prepared_fork = PolicyReportHost(
        3, 3, True, host,
        fork_ordinals=fork_ord_np,
        fork_behavior_logps=fork_beh_np,
        fork_advantages=fork_adv_np,
        fork_mask=fork_mask_np,
        is_fork_step=is_fork_np,
    )
    losses_fork = TrainingBatchLosses(
        log_probs=sel_lp,
        entropies=ent,
        choice_counts=torch.full((3,), 4.0),
        tail_barrier=tail_barrier,
        all_log_probs=cur_all.detach(),
        fork_log_probs=fork_lp,
    )
    loss_fork, row_fork, _ = _batch_report(
        losses_fork,
        opts,
        reports=_Reports(),
        debug_validation=True,
        audit_behavior=False,
        off_policy=True,
        at_proximal=at_proximal,
        prepared=prepared_fork,
        uploaded=None,
        proximal_batch=prox_batch,
    )
    grad_fork, = torch.autograd.grad(loss_fork, (raw_logits,))

    # Compare against non-fork single-row report on identical states:
    # KL, entropy, tail_barrier, lag_kl, clip_fraction, and choice counts must be strictly identical (1x).
    prepared_plain = PolicyReportHost(3, 3, True, host)
    losses_plain = TrainingBatchLosses(
        log_probs=sel_lp.detach(),
        entropies=ent.detach(),
        choice_counts=torch.full((3,), 4.0),
        tail_barrier=tail_barrier.detach(),
        all_log_probs=cur_all.detach(),
    )
    _, row_plain, _ = _batch_report(
        losses_plain,
        opts,
        reports=_Reports(),
        debug_validation=True,
        audit_behavior=False,
        off_policy=True,
        at_proximal=at_proximal,
        prepared=prepared_plain,
        uploaded=None,
        proximal_batch=prox_batch,
    )
    for stat in (
        PolicyStat.COMBAT_ENTROPY_SUM,
        PolicyStat.BETWEEN_ENTROPY_SUM,
        PolicyStat.COMBAT_PROB_SUM,
        PolicyStat.BETWEEN_PROB_SUM,
        PolicyStat.COMBAT_CHOICE_COUNT,
        PolicyStat.BETWEEN_CHOICE_COUNT,
        PolicyStat.UPDATE_KL_SUM,
        PolicyStat.CLIPPED_COUNT,
        PolicyStat.PPO_CHOICE_COUNT,
        PolicyStat.LAG_KL_SUM,
        PolicyStat.LAG_CHOICE_COUNT,
        PolicyStat.TAIL_LOSS_SUM,
    ):
        assert row_fork[0, stat].item() == pytest.approx(row_plain[0, stat].item(), abs=1e-7), stat.name
    assert row_fork[0, PolicyStat.FORK_STEPS].item() == 2.0
    assert row_plain[0, PolicyStat.FORK_STEPS].item() == 0.0

    # Manual reference: independently compute each branch PPO surrogate and sum + 1x entropy + 1x tail barrier.
    ref_logits = raw_logits.detach().clone().requires_grad_(True)
    ref_all = torch.log_softmax(ref_logits, dim=-1)
    ref_ent = -(ref_all.exp() * ref_all).sum(dim=-1)
    ref_tail = ref_logits.square().mean(dim=-1) * 0.1
    surr_terms: list[torch.Tensor] = []
    for r in range(3):
        p_s = float(host[2, r])
        if is_fork_np[r]:
            for c in range(3):
                if not fork_mask_np[r, c]:
                    continue
                act = int(fork_ord_np[r, c])
                lp = ref_all[r, act]
                prox_lp = lp.detach() if at_proximal else prox_all[r, act]
                beh_lp = beh_all[r, act]
                w = (prox_lp - beh_lp).clamp(-20.0, 20.0).exp().clamp(0.0, opts.proximal_weight_clip).detach()
                ratio = (lp - prox_lp).clamp(-20.0, 20.0).exp()
                clipped = ratio.clamp(1.0 - opts.ppo_clip_eps, 1.0 + opts.ppo_clip_eps)
                adv_m = float(fork_adv_np[r, c])
                surr_terms.append(-p_s * w * torch.minimum(ratio * adv_m, clipped * adv_m))
        else:
            act = int(chosen_ord[r].item())
            lp = ref_all[r, act]
            prox_lp = lp.detach() if at_proximal else prox_all[r, act]
            beh_lp = beh_all[r, act]
            w = (prox_lp - beh_lp).clamp(-20.0, 20.0).exp().clamp(0.0, opts.proximal_weight_clip).detach()
            ratio = (lp - prox_lp).clamp(-20.0, 20.0).exp()
            clipped = ratio.clamp(1.0 - opts.ppo_clip_eps, 1.0 + opts.ppo_clip_eps)
            adv_r = float(host[1, r])
            surr_terms.append(-p_s * w * torch.minimum(ratio * adv_r, clipped * adv_r))
    ref_loss = (
        torch.stack(surr_terms).sum()
        - (ref_ent * torch.from_numpy(host[3])).sum()
        + (ref_tail * torch.from_numpy(host[5])).sum()
    )
    grad_ref, = torch.autograd.grad(ref_loss, (ref_logits,))

    assert loss_fork.item() == pytest.approx(ref_loss.item(), abs=1e-6)
    torch.testing.assert_close(grad_fork, grad_ref, atol=1e-5, rtol=1e-5)
