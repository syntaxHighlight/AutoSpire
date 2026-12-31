"""Behavioral verification tests for Pure V7 dual-timescale RL, action head softcap/tail barrier, and trunk grad scaling."""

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
        head.scorer_in.weight[0, 0] = 1.0
        head.scorer_in.weight[8, 0] = 5.0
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


def test_proximal_logps_skips_mb0_and_matches_full_prepass(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from test_rloo import _LARGE_BUDGET, _make_group, _tiny_model, _tiny_optimizer

    from autospire.training import rloo, rloo_update
    from autospire.training.rloo import RLOOOptions, train_rloo

    base = _tiny_model(seed=41)
    # Build 4 lagged groups whose behavior_logp differs from current model weights (nu != mu).
    groups = tuple(
        _make_group(base, (1.0 if i % 2 == 0 else 0.0,), actions=((0, 1),), bad_logp=-1.5)
        for i in range(4)
    )
    opts = RLOOOptions(ppo_epochs=1, update_minibatches=2, target_kl=None)

    # 1. Optimized path: start_minibatch=1 skips MB0, uses host_executor prefetch + at_proximal on MB0.
    m_opt = _tiny_model(seed=41)
    opt_opt = _tiny_optimizer(m_opt, lr=0.01)
    seen_starts: list[int] = []
    orig_compute = rloo._compute_proximal_logps

    def spy_compute(*args, **kwargs):
        seen_starts.append(int(kwargs.get("start_minibatch", 0)))
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(rloo, "_compute_proximal_logps", spy_compute)
    with ThreadPoolExecutor(max_workers=2) as pool:
        metrics_opt = train_rloo(
            m_opt, opt_opt, groups,
            options=opts, training_memory_budget_bytes=_LARGE_BUDGET,
            off_policy=True, host_executor=pool, shuffle_seed=123,
        )
    assert seen_starts == [1]
    assert metrics_opt.lag_kl is not None and metrics_opt.lag_kl > 0.0
    assert metrics_opt.update_kl is not None and metrics_opt.update_kl > 0.0

    # 2. Reference path: force full prepass (start_minibatch=0) and at_proximal=False on all batches.
    m_ref = _tiny_model(seed=41)
    opt_ref = _tiny_optimizer(m_ref, lr=0.01)
    orig_diff = rloo_update._differentiate_device_batch

    def force_full_prepass(*args, **kwargs):
        kwargs["start_minibatch"] = 0
        kwargs["host_executor"] = None
        return orig_compute(*args, **kwargs)

    def force_not_at_proximal(*args, **kwargs):
        kwargs["at_proximal"] = False
        return orig_diff(*args, **kwargs)

    monkeypatch.setattr(rloo, "_compute_proximal_logps", force_full_prepass)
    monkeypatch.setattr(rloo, "_differentiate_device_batch", force_not_at_proximal)
    metrics_ref = train_rloo(
        m_ref, opt_ref, groups,
        options=opts, training_memory_budget_bytes=_LARGE_BUDGET,
        off_policy=True, shuffle_seed=123,
    )

    assert metrics_opt.lag_kl == pytest.approx(metrics_ref.lag_kl, rel=1e-5, abs=1e-6)
    assert metrics_opt.update_kl == pytest.approx(metrics_ref.update_kl, rel=1e-5, abs=1e-6)
    assert metrics_opt.policy_loss == pytest.approx(metrics_ref.policy_loss, rel=1e-5, abs=1e-6)
    for (name, p_opt), (_, p_ref) in zip(m_opt.named_parameters(), m_ref.named_parameters(), strict=True):
        torch.testing.assert_close(p_opt, p_ref, atol=1e-5, rtol=1e-5, msg=f"Parameter mismatch on {name}")

    # 3. Single minibatch + single epoch skips _compute_proximal_logps completely yet preserves lag_kl.
    m_single = _tiny_model(seed=41)
    opt_single = _tiny_optimizer(m_single, lr=0.01)
    calls = 0

    def fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(rloo, "_compute_proximal_logps", fail_if_called)
    monkeypatch.setattr(rloo, "_differentiate_device_batch", orig_diff)
    metrics_single = train_rloo(
        m_single, opt_single, groups,
        options=RLOOOptions(ppo_epochs=1, update_minibatches=1, target_kl=None),
        training_memory_budget_bytes=_LARGE_BUDGET,
        off_policy=True, shuffle_seed=123,
    )
    assert calls == 0
    assert metrics_single.lag_kl is not None and metrics_single.lag_kl > 0.0
    assert metrics_single.update_kl == pytest.approx(0.0, abs=1e-7)
