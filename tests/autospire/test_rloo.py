from dataclasses import replace
from math import fsum, inf, nextafter
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_recipe_critic import _decode, _rows, _self_step

from autospire.config import CriticConfig, OptimizerConfig
from autospire.json_types import JSONObject
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training import rloo, rloo_credit
from autospire.training._support import memory_active
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    CriticCreditStep,
    extract_credit_step_arrays,
    policy_advantages_numpy,
)
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    group_advantages,
    train_rloo,
)
from autospire.training.rloo_math import explained_variance_from_moments
from autospire.training.rloo_update import _clip_gradient_groups

_LARGE_BUDGET = 128 << 20


def _tiny_model(seed: int = 17) -> RecipePolicy:
    torch.manual_seed(seed)
    return RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        critic=CriticConfig(layers=1),
    )


def _tiny_optimizer(model: RecipePolicy, *, lr: float = 0.005) -> MoonlightOptimizer:
    return make_optimizer(model, OptimizerConfig(learning_rate=lr))


def _make_group(
    model: RecipePolicy,
    rewards: tuple[float, ...],
    *,
    actions: tuple[tuple[int, ...], ...] = ((0, 1), (1, 0)),
    in_combat: tuple[bool, ...] = (True, False),
    bad_logp: float | None = None,
) -> tuple[Rollout, ...]:
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    )))
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    step_templates = tuple(_self_step(frame, i, prepared=prepared) for i in (0, 1))

    with torch.no_grad():
        requests = tuple(
            (tuple(step_templates[a] for a in ep_actions), tuple(range(len(ep_actions))), (True,) * len(ep_actions))
            for ep_actions in actions
        )
        all_logps = model.training_batch_losses(requests).log_probs.cpu().tolist()

    group: list[Rollout] = []
    offset = 0
    for ep_idx, (reward, ep_actions) in enumerate(zip(rewards, actions, strict=True)):
        steps = tuple(step_templates[a] for a in ep_actions)
        ep_logps = list(all_logps[offset:offset + len(ep_actions)])
        offset += len(ep_actions)
        if bad_logp is not None and ep_idx == len(rewards) - 1:
            ep_logps[-1] = bad_logp
        credit = tuple(
            CriticCreditStep(0.1 * i, combat, battle=1 if combat else 0)
            for i, combat in enumerate(in_combat[:len(ep_actions)])
        )
        group.append(Rollout(
            steps, reward, tuple(ep_logps),
            critic_inputs=(private,) * len(ep_actions),
            critic_credit=credit,
        ))
    return tuple(group)


def test_rloo_group_advantages_use_raw_leave_one_out_score_deltas() -> None:
    assert group_advantages((7.0, 7.0, 7.0)) == (0.0, 0.0, 0.0)
    assert group_advantages((1.0, 3.0)) == pytest.approx((-2.0, 2.0))
    assert group_advantages((0.0, 3.0, 9.0)) == pytest.approx((-6.0, -1.5, 7.5))
    with pytest.raises(RLOOError, match="at least two finite"):
        group_advantages((1.0,))
    with pytest.raises(RLOOError, match="at least two finite"):
        group_advantages((1.0, float("nan")))


def test_rloo_options_defaults_and_validation() -> None:
    defaults = RLOOOptions()
    assert defaults.critic_lambda == 0.985
    assert defaults.combat_lambda == 0.985
    assert defaults.combat_policy_share == 0.65
    assert defaults.ppo_epochs == 1
    assert defaults.max_grad_norm == 1.2

    from_cfg = RLOOOptions.from_config({})
    assert from_cfg == defaults

    for bad_field in (
        {"combatPolicyShare": 1.5},
        {"maxGradNorm": 0.0},
        {"criticMaxGradNorm": 0.0},
        {"ppoEpochs": 0},
    ):
        payload: JSONObject = {**bad_field}
        with pytest.raises(ValueError):
            RLOOOptions.from_config(payload)


def test_explained_variance_threshold_matches_credit_diagnostics() -> None:
    assert explained_variance_from_moments(0.0, 0.0, 4) is None
    assert explained_variance_from_moments(4e-25, 0.0, 4) is None
    assert explained_variance_from_moments(4.0, 1.0, 4) == pytest.approx(0.75)


def test_rloo_metrics_to_json_uses_single_snake_case_schema() -> None:
    payload = RLOOMetrics(
        1.5, 0.5, 1e-6, 1, 0, 4, 4, True,
        device_batch_count=1, multi_episode_batch_count=1, max_episode_batch_width=2,
        estimated_peak_active_bytes=1024,
        critic_value_loss=0.8, critic_explained_variance=0.5, critic_decisions=4,
        approx_kl=0.01, clip_fraction=0.1, optimizer_steps_performed=2,
    ).to_json()
    assert payload["did_update"] is True
    assert payload["policy_decision_count"] == 4
    assert payload["policy_objective_decision_count"] == 4
    assert payload["policy_active_decision_fraction"] == 1.0
    assert payload["tied_groups"] == 0
    assert "effective_difference_grad_cap" not in payload
    assert "effective_difference_weight" not in payload
    assert "history_adjoint_cohort_count" not in payload
    assert payload["approx_kl"] == 0.01
    assert payload["clip_fraction"] == 0.1
    assert payload["ppo_epochs_completed"] == 2
    assert "didUpdate" not in payload and "approxKL" not in payload


def test_joint_rloo_update_trains_actor_and_critic_with_balanced_phases() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.8, 0.2), actions=((0, 1), (1, 0)), in_combat=(True, False))
    options = RLOOOptions(combat_entropy_weight=0.01, between_combat_entropy_weight=0.01)

    metrics = train_rloo(
        model, optimizer, (group,), options=options,
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True,
    )
    assert metrics.did_update is True
    assert metrics.optimizer_steps_performed == 1
    assert metrics.group_count == 1 and metrics.tied_group_count == 0
    assert metrics.critic_decisions == 4
    assert metrics.critic_combat_decisions == 2 and metrics.critic_between_combat_decisions == 2
    assert metrics.policy_decision_count == 4 and metrics.policy_objective_decision_count == 4
    assert metrics.actor_gradient_norm is not None and metrics.actor_gradient_norm > 0
    assert metrics.critic_gradient_norm is not None and metrics.critic_gradient_norm > 0
    assert metrics.combat_entropy is not None and metrics.between_combat_entropy is not None
    assert optimizer.step_count == 1


def test_tied_group_still_trains_critic_and_gae_combat_credit() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.5, 0.5), actions=((0, 1), (1, 0)), in_combat=(True, False))
    metrics = train_rloo(
        model, optimizer, (group,), options=RLOOOptions(),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert metrics.did_update is True
    assert metrics.tied_group_count == 1
    assert metrics.critic_decisions == 4
    assert optimizer.step_count == 1

    # Pure noncombat with Bayes-optimal V(s) = Y produces zero policy advantage for all steps.
    steps = (CriticCreditStep(0.0, False, 0), CriticCreditStep(0.1, False, 0))
    arr = extract_credit_step_arrays(steps)
    assert policy_advantages_numpy(
        arr.score_before, arr.in_combat, arr.battle, np.array([0.5, 0.5], dtype=np.float64),
        terminal_y=0.5, rloo_advantage=0.0, combat_lambda=0.95,
    ).tolist() == pytest.approx((0.0, 0.0))

    # Semantic #4: tied group (terminal_y == mean_other_y == 0.5, rloo_advantage == 0.0) with
    # non-constant frozen values [0.5, 0.7] and beta=1.0 yields causal residual advantages [0.0, -0.2].
    assert policy_advantages_numpy(
        arr.score_before, arr.in_combat, arr.battle, np.array([0.5, 0.7], dtype=np.float64),
        terminal_y=0.5, rloo_advantage=0.0, combat_lambda=0.95, progress_betas=(1.0, 1.0, 1.0, 1.0),
    ).tolist() == pytest.approx((0.0, -0.2))


def test_rloo_audit_rejects_behavior_logp_mismatch_before_publication() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    group = _make_group(model, (0.8, 0.2), actions=((0, 1), (1, 0)), bad_logp=-5.0)
    with pytest.raises(RLOOBehaviorAuditError) as exc_info:
        train_rloo(
            model, optimizer, (group,), options=RLOOOptions(),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True,
        )
    assert exc_info.value.episode_index == 1
    assert exc_info.value.position == 1
    assert optimizer.step_count == 0
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])


def test_rloo_debug_validation_rolls_back_weights_and_optimizer_on_step_failure() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.8, 0.2))
    # Run one clean step so optimizer state tensors are populated.
    train_rloo(
        model, optimizer, (group,), options=RLOOOptions(),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert optimizer.step_count == 1
    saved_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    saved_step = optimizer.step_count

    real_step = optimizer.step

    def corrupt_step() -> None:
        real_step()
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))

    group2 = _make_group(model, (0.8, 0.2))
    with (
        patch.object(optimizer, "step", side_effect=corrupt_step),
        pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"),
    ):
        train_rloo(
            model, optimizer, (group2,), options=RLOOOptions(),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True,
        )
    assert optimizer.step_count == saved_step
    for name, p in model.named_parameters():
        assert torch.equal(p, saved_params[name])


def test_rloo_clips_large_finite_gradient_without_norm_overflow() -> None:
    large = nextafter(torch.finfo(torch.float32).max, 0.0) / 4.0
    grad = torch.tensor([large, large], dtype=torch.float32)
    norm, _ = _clip_gradient_groups((([grad], None),), True)[0]
    assert norm is not None and norm > 0 and norm < inf
    clipped_norm, scale = _clip_gradient_groups((([grad], 1.0),), True)[0]
    assert clipped_norm == pytest.approx(norm)
    assert scale is not None and scale < 1.0
    assert torch.isfinite(grad).all()
    assert float(grad.norm().item()) == pytest.approx(1.0, rel=1e-4)


def test_rloo_rejects_impossible_memory_budget_before_forward() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.8, 0.2))
    with pytest.raises(RLOOError, match="memory budget"):
        train_rloo(
            model, optimizer, (group,), options=RLOOOptions(),
            training_memory_budget_bytes=1,
        )
    assert optimizer.step_count == 0


def test_rloo_ppo_clip_multi_epoch_and_target_kl_early_stop() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (0.9, 0.1), actions=((0, 1), (1, 0)))

    # Multi-epoch PPO performs up to ppo_epochs steps and emits approx_kl & clip_fraction.
    metrics = train_rloo(
        model, optimizer, (group,),
        options=RLOOOptions(ppo_epochs=2, ppo_clip_eps=0.2),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert metrics.did_update is True
    assert metrics.optimizer_steps_performed == 2
    assert metrics.approx_kl is not None and metrics.clip_fraction is not None
    payload = metrics.to_json()
    assert "approx_kl" in payload and "clip_fraction" in payload and payload["ppo_epochs_completed"] == 2

    # Tiny target_kl stops after epoch 0 while preserving published gradient metrics.
    model2 = _tiny_model()
    optimizer2 = _tiny_optimizer(model2, lr=0.1)
    group2 = _make_group(model2, (0.9, 0.1), actions=((0, 1), (1, 0)))
    stopped = train_rloo(
        model2, optimizer2, (group2,),
        options=RLOOOptions(ppo_epochs=3, ppo_clip_eps=0.2, target_kl=1e-12),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert stopped.did_update is True
    assert stopped.optimizer_steps_performed == 1
    assert stopped.actor_gradient_norm is not None
    assert optimizer2.step_count == 1


def test_rloo_sparse_head_scales_ramp_down_rare_q4_and_preserve_balanced_heads() -> None:
    from autospire.training.rloo_credit import _compute_head_scales

    # A0-A8 (q4=0): exact 1/3 weight per active head.
    s_a8 = _compute_head_scales((50_000, 40_000, 30_000, 0), (35_000, 28_000, 21_000, 0))
    assert sum(sc * ch + sb * (tot - ch) for (sc, sb), tot, ch in zip(
        s_a8, (50_000, 40_000, 30_000, 0), (35_000, 28_000, 21_000, 0), strict=True,
    )) == pytest.approx(1.0)
    assert s_a8[3] == (0.0, 0.0)
    assert s_a8[0][0] * 35_000 + s_a8[0][1] * 15_000 == pytest.approx(1.0 / 3.0)

    # A9 with 10% A10 preview (q4=800 vs max=85_000): q4 gets ramped weight (~1.2%), not 25%.
    s_a9 = _compute_head_scales((50_000, 75_000, 85_000, 800), (35_000, 50_000, 60_000, 600))
    w_q4 = s_a9[3][0] * 600 + s_a9[3][1] * 200
    w_q1 = s_a9[0][0] * 35_000 + s_a9[0][1] * 15_000
    assert 0.0 < w_q4 < 0.02
    assert w_q1 > 0.32
    assert w_q1 * 3 + w_q4 == pytest.approx(1.0)

    # A10 full training (all heads >= 25% of max): exact 1/4 weight each.
    s_a10 = _compute_head_scales((40_000, 50_000, 60_000, 30_000), (28_000, 35_000, 42_000, 21_000))
    for (sc, sb), tot, ch in zip(
        s_a10, (40_000, 50_000, 60_000, 30_000), (28_000, 35_000, 42_000, 21_000), strict=True,
    ):
        assert sc * ch + sb * (tot - ch) == pytest.approx(0.25)


def test_rloo_update_minibatches_steps_per_stratified_minibatch_and_respects_target_kl() -> None:
    model = _tiny_model(seed=11)
    optimizer = _tiny_optimizer(model, lr=0.02)
    g1 = _make_group(model, (0.9, 0.1), actions=((0, 1), (1, 0)))
    g2 = _make_group(model, (0.8, 0.2), actions=((1, 0), (0, 1)))
    g3 = _make_group(model, (0.7, 0.3), actions=((0, 1), (1, 0)))
    g4 = _make_group(model, (0.6, 0.4), actions=((1, 0), (0, 1)))

    metrics = train_rloo(
        model, optimizer, (g1, g2, g3, g4),
        options=RLOOOptions(ppo_epochs=1, update_minibatches=2, ppo_clip_eps=0.2),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert metrics.did_update is True
    assert metrics.optimizer_steps_performed == 2
    assert optimizer.step_count == 2
    assert metrics.approx_kl is not None
    assert metrics.actor_gradient_norm is not None

    # Tiny target_kl stops after minibatch 0 (1 step instead of 2).
    model2 = _tiny_model(seed=11)
    optimizer2 = _tiny_optimizer(model2, lr=0.2)
    g1b = _make_group(model2, (0.9, 0.1), actions=((0, 1), (1, 0)))
    g2b = _make_group(model2, (0.8, 0.2), actions=((1, 0), (0, 1)))
    stopped = train_rloo(
        model2, optimizer2, (g1b, g2b),
        options=RLOOOptions(ppo_epochs=1, update_minibatches=2, ppo_clip_eps=0.2, target_kl=1e-12),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert stopped.did_update is True
    assert stopped.optimizer_steps_performed == 1
    assert optimizer2.step_count == 1
    # Early-stopped multi-minibatch rounds must report the offending minibatch KL
    # (so adaptive LR sees the overshoot) and exact subset Critic EV (matching minibatch 0 alone).
    assert stopped.approx_kl is not None
    assert stopped.approx_kl > 1e-12
    assert stopped.critic_explained_variance is not None
    assert stopped.critic_combat_value_loss is not None
    assert stopped.critic_combat_explained_variance is not None

    model_ref = _tiny_model(seed=11)
    opt_ref = _tiny_optimizer(model_ref, lr=0.2)
    g1_ref = _make_group(model_ref, (0.9, 0.1), actions=((0, 1), (1, 0)))
    ref = train_rloo(
        model_ref, opt_ref, (g1_ref,),
        options=RLOOOptions(ppo_epochs=1, update_minibatches=1, ppo_clip_eps=0.2),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert stopped.critic_explained_variance == pytest.approx(ref.critic_explained_variance, abs=1e-5)
    assert stopped.critic_combat_value_loss == pytest.approx(ref.critic_combat_value_loss, abs=1e-5)


def test_rloo_multi_epoch_preserves_epoch0_behavior_audit_error_without_reauditing_updated_policy() -> None:
    from autospire.training import rloo_update

    # Single-epoch baseline establishes the exact epoch-0 on-policy behavior error.
    model1 = _tiny_model(seed=17)
    opt1 = _tiny_optimizer(model1, lr=0.1)
    group1 = _make_group(model1, (0.9, 0.1), actions=((0, 1), (1, 0)))
    single = train_rloo(
        model1, opt1, (group1,),
        options=RLOOOptions(ppo_epochs=1, behavior_log_probability_tolerance=1e-5),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True, off_policy=False,
    )
    assert single.optimizer_steps_performed == 1
    assert single.max_behavior_log_probability_error is not None
    assert single.max_behavior_log_probability_error <= 1e-5

    # Multi-epoch with large lr moves weights far past 1e-5 after epoch 0:
    # epoch 0 audits on-policy and records error, epoch 1 runs off-policy without re-auditing,
    # and the returned report preserves epoch 0's error instead of None.
    model2 = _tiny_model(seed=17)
    opt2 = _tiny_optimizer(model2, lr=0.1)
    group2 = _make_group(model2, (0.9, 0.1), actions=((0, 1), (1, 0)))
    seen_off_policy: list[bool] = []
    real_batch_report = rloo_update._batch_report

    def spy_batch_report(*args, **kwargs):
        seen_off_policy.append(bool(kwargs.get("off_policy", False)))
        return real_batch_report(*args, **kwargs)

    with patch.object(rloo_update, "_batch_report", side_effect=spy_batch_report):
        multi = train_rloo(
            model2, opt2, (group2,),
            options=RLOOOptions(ppo_epochs=2, target_kl=None, behavior_log_probability_tolerance=1e-5),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True, off_policy=False,
        )
    assert multi.optimizer_steps_performed == 2
    assert seen_off_policy == [False, True]
    assert multi.max_behavior_log_probability_error == pytest.approx(
        single.max_behavior_log_probability_error, abs=1e-12,
    )
    assert multi.to_json()["max_behavior_log_probability_error"] == multi.max_behavior_log_probability_error

    # Target-KL early stop after epoch 0 also preserves epoch 0's behavior error.
    model3 = _tiny_model(seed=17)
    opt3 = _tiny_optimizer(model3, lr=0.1)
    group3 = _make_group(model3, (0.9, 0.1), actions=((0, 1), (1, 0)))
    early = train_rloo(
        model3, opt3, (group3,),
        options=RLOOOptions(ppo_epochs=3, target_kl=1e-12, behavior_log_probability_tolerance=1e-5),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True, off_policy=False,
    )
    assert early.optimizer_steps_performed == 1
    assert early.max_behavior_log_probability_error == pytest.approx(
        single.max_behavior_log_probability_error, abs=1e-12,
    )

    # An off-policy multi-epoch round never runs on-policy audit and keeps error as None.
    model4 = _tiny_model(seed=17)
    opt4 = _tiny_optimizer(model4, lr=0.1)
    group4 = _make_group(model4, (0.9, 0.1), actions=((0, 1), (1, 0)), bad_logp=-5.0)
    off = train_rloo(
        model4, opt4, (group4,),
        options=RLOOOptions(ppo_epochs=2, target_kl=None, behavior_log_probability_tolerance=1e-5),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        debug_validation=True, off_policy=True,
    )
    assert off.optimizer_steps_performed == 2
    assert off.max_behavior_log_probability_error is None


def test_ppo_multi_epoch_reuses_prepared_training_batches() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.9, 0.1))
    real_prepare = model.prepare_training_batch
    calls = 0

    def counting_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_prepare(*args, **kwargs)

    with patch.object(model, "prepare_training_batch", side_effect=counting_prepare):
        metrics = train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(ppo_epochs=2, target_kl=None),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )
    assert metrics.optimizer_steps_performed == 2
    assert calls == metrics.device_batch_count


def test_critic_mc_ev_is_in_act_and_invariant_to_bootstrap_lambda() -> None:
    routes = RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    ))
    frame_a = _decode(_rows(1, 2), routes)
    frame_b = _decode(_rows(3, 4), routes)
    private_a = CriticInputs(frame_a.revision, None, None, None, None, None)
    private_b = CriticInputs(frame_b.revision, None, None, None, None, None)

    def run_with_lambda(critic_lambda: float) -> RLOOMetrics:
        model = _tiny_model(seed=41)
        optimizer = _tiny_optimizer(model, lr=0.005)
        prep_a = model.prepare_decision(frame_a)
        prep_b = model.prepare_decision(frame_b)
        step_a = _self_step(frame_a, 0, prepared=prep_a)
        step_b = _self_step(frame_b, 1, prepared=prep_b)
        acts = (0, 0, 1, 1, 2, 2)
        credit = tuple(CriticCreditStep(0.1 * i, in_combat=False, battle=0, act=a) for i, a in enumerate(acts))
        steps_a = (step_a,) * 6
        steps_b = (step_b,) * 6
        with torch.no_grad():
            logps_a = tuple(model.training_batch_losses(((steps_a, tuple(range(6)), (True,) * 6),)).log_probs.cpu().tolist())
            logps_b = tuple(model.training_batch_losses(((steps_b, tuple(range(6)), (True,) * 6),)).log_probs.cpu().tolist())
        specs = (
            (1.0, (True, True, True), steps_a, logps_a, private_a),
            (0.6, (True, True, False), steps_b, logps_b, private_b),
            (0.3, (True, False, False), steps_b, logps_b, private_b),
            (0.1, (False, False, False), steps_b, logps_b, private_b),
        )
        group = tuple(
            Rollout(
                ep_steps, reward, ep_logps,
                critic_inputs=(ep_priv,) * 6,
                critic_credit=credit,
                boss_cleared=cleared,
            )
            for reward, cleared, ep_steps, ep_logps, ep_priv in specs
        )
        return train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(critic_lambda=critic_lambda, ppo_epochs=1),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )

    m_low = run_with_lambda(0.5)
    m_high = run_with_lambda(0.99)
    for attr in ("critic_q1_mc_ev", "critic_q2_mc_ev", "critic_q3_mc_ev"):
        v_low = getattr(m_low, attr)
        v_high = getattr(m_high, attr)
        assert v_low is not None and v_high is not None
        assert v_low == pytest.approx(v_high, abs=1e-6)
    # TD-lambda bootstrapped EV depends on critic_lambda whereas MC EV does not.
    assert m_low.critic_q3_ev != pytest.approx(m_high.critic_q3_ev, abs=1e-5)
    assert m_low.critic_q3_mc_ev != pytest.approx(m_low.critic_q3_ev, abs=1e-5)
    payload = m_high.to_json()
    assert payload["critic_q1_mc_ev"] == m_high.critic_q1_mc_ev
    assert payload["critic_q2_mc_ev"] == m_high.critic_q2_mc_ev
    assert payload["critic_q3_mc_ev"] == m_high.critic_q3_mc_ev


def test_critic_value_report_caches_host_metadata_across_ppo_epochs_and_matches_uncached() -> None:
    model_cached = _tiny_model(seed=29)
    opt_cached = _tiny_optimizer(model_cached, lr=0.01)
    group_cached = _make_group(model_cached, (0.9, 0.2), actions=((0, 1), (1, 0)), in_combat=(True, False))

    model_uncached = _tiny_model(seed=29)
    opt_uncached = _tiny_optimizer(model_uncached, lr=0.01)
    group_uncached = _make_group(model_uncached, (0.9, 0.2), actions=((0, 1), (1, 0)), in_combat=(True, False))

    options = RLOOOptions(ppo_epochs=2, target_kl=None)

    build_calls = 0
    real_build = rloo_credit._build_critic_report_host

    def counting_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return real_build(*args, **kwargs)

    with patch.object(rloo_credit, "_build_critic_report_host", side_effect=counting_build):
        metrics_cached = train_rloo(
            model_cached, opt_cached, (group_cached,), options=options,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )

    assert metrics_cached.optimizer_steps_performed == 2
    # Epoch 1 populates the cache once per device batch; Epoch 2 reuses it with zero rebuilds.
    assert build_calls == metrics_cached.device_batch_count

    # Compare against an uncached _critic_value_report path (no pre-staged slab report).
    real_report = rloo_credit._critic_value_report

    def uncached_report(*args, **kwargs):
        kwargs["batch_index"] = None
        kwargs["prepared_report"] = None
        kwargs["uploaded"] = None
        return real_report(*args, **kwargs)

    with patch.object(rloo_credit, "_critic_value_report", side_effect=uncached_report):
        metrics_uncached = train_rloo(
            model_uncached, opt_uncached, (group_uncached,), options=options,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )

    assert metrics_cached.loss == pytest.approx(metrics_uncached.loss, abs=1e-7)
    assert metrics_cached.critic_value_loss == pytest.approx(metrics_uncached.critic_value_loss, abs=1e-7)
    assert metrics_cached.critic_q1_ev == pytest.approx(metrics_uncached.critic_q1_ev, abs=1e-7)
    assert metrics_cached.between_causal_beta == pytest.approx(metrics_uncached.between_causal_beta, abs=1e-12)
    assert metrics_cached.mean_abs_advantage == pytest.approx(metrics_uncached.mean_abs_advantage, abs=1e-12)
    for (n1, p1), (n2, p2) in zip(model_cached.named_parameters(), model_uncached.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_round_credit_vectorized_stats_and_noncontiguous_report_host() -> None:
    model = _tiny_model(seed=53)
    routes = RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    ))
    frame = _decode(_rows(1, 2), routes)
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    step_choice = _self_step(frame, 0, prepared=prepared)
    credit_steps = (
        CriticCreditStep(0.02, False, battle=0, act=0, act_floor_fraction=0.1),
        CriticCreditStep(0.10, True, battle=1, act=0, act_floor_fraction=0.3),
        CriticCreditStep(0.30, False, battle=1, act=1, act_floor_fraction=0.5),
        CriticCreditStep(0.60, True, battle=2, act=2, act_floor_fraction=0.8),
    )
    steps = (step_choice,) * 4
    with torch.no_grad():
        logps = tuple(model.training_batch_losses(((steps, (0, 1, 2, 3), (True,) * 4),)).log_probs.cpu().tolist())
    group = (
        Rollout(steps, 0.9, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps, boss_cleared=(True, True, True)),
        Rollout(steps, 0.2, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps, boss_cleared=(True, False, False)),
    )
    options = RLOOOptions(progress_betas=(1.0, 0.75, 0.5, 0.25), critic_lambda=0.8, combat_lambda=0.9)
    episodes, _, _ = rloo._prepare((group,), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0), budget_bytes=memory_active() + _LARGE_BUDGET, optimizer_peak_bytes=0,
    )
    q_probs = torch.tensor(
        [
            [0.8, 0.7, 0.6, 0.5], [0.75, 0.65, 0.55, 0.45], [0.85, 0.72, 0.62, 0.52], [0.9, 0.8, 0.7, 0.6],
            [0.4, 0.3, 0.2, 0.1], [0.35, 0.25, 0.15, 0.1], [0.45, 0.32, 0.22, 0.15], [0.5, 0.4, 0.3, 0.2],
        ],
        dtype=torch.float32,
    )
    credit = rloo_credit._RoundCredit()
    credit.add(plan.episodes, q_probs, options)
    stats = credit.round_stats
    assert stats is not None

    # Compare vectorized round_stats EV moments against scalar reference.
    def _ref_ev(groups: tuple[list[float], ...], count: int, sq_err: float, res_sum: float) -> float | None:
        flat = [v for g in groups for v in g]
        mean = fsum(flat) / count
        target_csq = fsum((v - mean) ** 2 for v in flat)
        res_csq = max(0.0, sq_err - (res_sum * res_sum) / count)
        return explained_variance_from_moments(target_csq, res_csq, count)

    combat_y = [e.critic.terminal_y for e in episodes if e.critic is not None for s in e.critic.credit if s.in_combat]
    between_y = [e.critic.terminal_y for e in episodes if e.critic is not None for s in e.critic.credit if not s.in_combat]
    assert stats.combat_count == len(combat_y)
    assert stats.between_count == len(between_y)
    assert rloo_credit._ev_from_moments(stats.all_y_centered_sq, stats.critic_decisions, 0.4, 0.1) == pytest.approx(
        _ref_ev((combat_y, between_y), stats.critic_decisions, 0.4, 0.1), abs=1e-12,
    )
    assert rloo_credit._ev_from_moments(stats.combat_y_centered_sq, stats.combat_count, 0.2, 0.05) == pytest.approx(
        _ref_ev((combat_y,), stats.combat_count, 0.2, 0.05), abs=1e-12,
    )
    assert rloo_credit._ev_from_moments(stats.between_y_centered_sq, stats.between_count, 0.2, 0.05) == pytest.approx(
        _ref_ev((between_y,), stats.between_count, 0.2, 0.05), abs=1e-12,
    )

    ref_betas = [
        options.progress_betas[sum(e.critic.credit[i].score_before >= edge for edge in PROGRESS_BUCKET_EDGES)]
        for e in episodes if e.critic is not None
        for i, c in enumerate(e.choices) if c and not e.critic.credit[i].in_combat
    ]
    assert stats.between_causal_beta == pytest.approx(sum(ref_betas) / len(ref_betas), abs=1e-12)

    # Verify non-contiguous block.positions path in _build_critic_report_host.
    from dataclasses import replace as dc_replace

    noncontig_block = dc_replace(plan.episodes[0], positions=(3, 0, 2))
    rep_nc = rloo_credit._build_critic_report_host((noncontig_block,), credit)
    rep_full = rloo_credit._build_critic_report_host((plan.episodes[0],), credit)
    assert rep_nc.acts.tolist() == [rep_full.acts[3], rep_full.acts[0], rep_full.acts[2]]
    assert torch.equal(torch.from_numpy(rep_nc.step_mat), torch.from_numpy(rep_full.step_mat[[3, 0, 2]]))
    assert torch.equal(torch.from_numpy(rep_nc.ep_const), torch.from_numpy(rep_full.ep_const))


def test_four_head_round_credit_mixed_a9_a10_q4_stats_and_per_opening_lambdas() -> None:
    from autospire.training.adaptive_schedules import AdaptiveScheduleState
    from autospire.training.critic_credit import milestone_value_weights

    model = _tiny_model(seed=611)
    routes = RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    ))
    frame = _decode(_rows(1, 2), routes)
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    step_choice = _self_step(frame, 0, prepared=prepared)
    credit_steps = (
        CriticCreditStep(0.05, False, battle=0, act=0, act_floor_fraction=0.2),
        CriticCreditStep(0.20, True, battle=1, act=1, act_floor_fraction=0.5),
        CriticCreditStep(0.50, True, battle=1, act=2, act_floor_fraction=0.7),
        CriticCreditStep(0.80, False, battle=2, act=2, act_floor_fraction=1.0),
    )
    steps = (step_choice,) * 4
    with torch.no_grad():
        logps = tuple(model.training_batch_losses(((steps, (0, 1, 2, 3), (True,) * 4),)).log_probs.cpu().tolist())

    # Group 1: A9 single-boss episodes (q4 must stay masked out and zero-grad).
    w_a9 = milestone_value_weights(pure_victory=False, dual_boss=False)
    # Group 2: A10 dual-boss episodes (one wins, one clears Act 3 Boss 1 and loses Boss 2, one dies before Boss 1).
    w_a10 = milestone_value_weights(pure_victory=False, dual_boss=True)
    group_a9 = (
        Rollout(
            steps, 1.0, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps,
            boss_cleared=(True, True, True, True), value_weights=w_a9, character="Ironclad", ascension=9,
        ),
        Rollout(
            steps, 0.2, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps,
            boss_cleared=(True, False, False, False), value_weights=w_a9, character="Ironclad", ascension=9,
        ),
    )
    group_a10 = (
        Rollout(
            steps, 1.0, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps,
            boss_cleared=(True, True, True, True), value_weights=w_a10, character="Silent", ascension=10,
        ),
        Rollout(
            steps, 0.3, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps,
            boss_cleared=(True, True, True, False), value_weights=w_a10, character="Silent", ascension=10,
        ),
        Rollout(
            steps, 0.1, logps, critic_inputs=(private,) * 4, critic_credit=credit_steps,
            boss_cleared=(True, True, False, False), value_weights=w_a10, character="Silent", ascension=10,
        ),
    )

    options = RLOOOptions(critic_lambda=None, combat_lambda=None)
    episodes, _, _ = rloo._prepare((group_a9, group_a10), options, debug_validation=False)
    plan = rloo._plan_recipe_update(
        model, episodes, memory=model.training_memory(0, 0),
        budget_bytes=memory_active() + _LARGE_BUDGET, optimizer_peak_bytes=0,
    )

    schedules = AdaptiveScheduleState(
        act_macro_steps_ema=((("Ironclad", 9), 20.0), (("Silent", 10), 80.0)),
        battle_steps_ema=((("Ironclad", 9), 10.0), (("Silent", 10), 60.0)),
    )
    # 5 episodes * 4 steps = 20 rows, 4 heads.
    logits = torch.tensor(
        [
            # ep0 (A9 win)
            [1.0, 0.8, 0.6, -2.0], [1.1, 0.9, 0.7, 2.0], [1.2, 1.0, 0.8, -1.5], [1.3, 1.1, 0.9, 1.5],
            # ep1 (A9 boss1 only)
            [-0.2, -0.5, -0.8, 0.5], [-0.1, -0.4, -0.7, -0.5], [0.0, -0.3, -0.6, 0.2], [0.1, -0.2, -0.5, -0.2],
            # ep2 (A10 victory: high q4)
            [1.2, 1.0, 0.9, 1.4], [1.3, 1.1, 1.0, 1.5], [1.4, 1.2, 1.1, 1.6], [1.5, 1.3, 1.2, 1.7],
            # ep3 (A10 boss1 cleared, boss2 lost: low q4)
            [0.8, 0.6, 0.4, -1.2], [0.9, 0.7, 0.5, -1.1], [1.0, 0.8, 0.6, -1.0], [1.1, 0.9, 0.7, -0.9],
            # ep4 (A10 boss1 lost: q4 masked out)
            [0.4, 0.2, -0.5, 0.3], [0.5, 0.3, -0.4, 0.3], [0.6, 0.4, -0.3, 0.3], [0.7, 0.5, -0.2, 0.3],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    credit = rloo_credit._RoundCredit()
    credit.add(plan.episodes, torch.sigmoid(logits.detach()), options, adaptive_schedules=schedules)
    stats = credit.round_stats
    assert stats is not None
    assert stats.num_heads == 4
    assert len(stats.head_scales) == 4
    # A9 episodes (0, 1) and A10 boss1-failed episode (4) have all-False q4 masks;
    # A10 boss1-cleared episodes (2, 3) have all-True q4 masks (8 rows total).
    assert not bool(credit.macro_masks[0][:, 3].any())
    assert not bool(credit.macro_masks[1][:, 3].any())
    assert bool(credit.macro_masks[2][:, 3].all())
    assert bool(credit.macro_masks[3][:, 3].all())
    assert not bool(credit.macro_masks[4][:, 3].any())
    assert stats.q_counts[3] == 8
    assert stats.q_mc_counts[3] == 4  # act >= 2 rows in ep2 (2 rows) and ep3 (2 rows)

    # Per-opening lambdas actually flowed into stats and differed between Ironclad:9 and Silent:10.
    lam_ironclad = schedules.effective_critic_lambda_for("Ironclad", 9)
    lam_silent = schedules.effective_critic_lambda_for("Silent", 10)
    assert lam_ironclad != pytest.approx(lam_silent)
    assert stats.effective_critic_lambda == pytest.approx((8 * lam_ironclad + 12 * lam_silent) / 20)

    # Explicit options.critic_lambda/combat_lambda override adaptive_schedules.
    credit_override = rloo_credit._RoundCredit()
    credit_override.add(
        plan.episodes,
        torch.sigmoid(logits.detach()),
        replace(options, critic_lambda=0.5, combat_lambda=0.5),
        adaptive_schedules=schedules,
    )
    assert not np.allclose(credit_override.macro_targets[2], credit.macro_targets[2])
    assert not np.allclose(credit_override.advantages[2], credit.advantages[2])

    # _critic_value_report computes 4-head loss + 26-element stats row; A9 rows have zero q4 grad!
    loss, report_row = rloo_credit._critic_value_report(
        plan.episodes, logits, stats.head_scales, credit, batch_index=0,
    )
    assert report_row.shape == (1, 26)
    loss.backward()
    assert logits.grad is not None
    # Rows 0..7 (A9) and 16..19 (A10 boss1 failed) must have exact zero gradient on head 3 (q4).
    assert torch.all(logits.grad[:8, 3] == 0.0)
    assert torch.all(logits.grad[16:, 3] == 0.0)
    # Rows 8..15 (A10 boss1 cleared) must have nonzero gradient on head 3 (q4).
    assert torch.all(logits.grad[8:16, 3].abs() > 0.0)

    summary = rloo_credit.unpack_critic_report_stats(report_row[0].cpu().tolist(), stats)
    assert summary.q4_loss is not None and summary.q4_loss > 0.0
    assert summary.q4_ev is not None and summary.q4_ev > 0.5
    assert summary.q4_mc_ev is not None and summary.q4_mc_ev > 0.5
    assert summary.value_loss == pytest.approx(
        (summary.q1_loss or 0.0) + (summary.q2_loss or 0.0) + (summary.q3_loss or 0.0) + (summary.q4_loss or 0.0),
        abs=1e-6,
    )


def test_online_outcomes_stationary_weights_a10_act3_boss1_and_causal_step_scales(tmp_path) -> None:
    from types import SimpleNamespace

    from autospire.engine import EffectiveStart
    from autospire.rollouts.native_steps import RecipeEpisode
    from autospire.rollouts.qualification import GroupPlan, SlotReport
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.rollouts.trajectory import ArchiveOutcome, NativeMilestones
    from autospire.training.adaptive_schedules import AdaptiveScheduleState
    from autospire.training.critic_credit import milestone_value_weights, terminal_return
    from autospire.training.online_outcomes import _round_objectives, extract_round_step_scales

    start_a10 = EffectiveStart(seed="SEED-A10", character="Silent", ascension=10)
    plan_a10 = GroupPlan.create(start_a10, policy_id="sess:1", group_size=2, policy_seed=7)

    credit_b1 = (
        *(CriticCreditStep(0.05, False, battle=0, act=0) for _ in range(10)),
        *(CriticCreditStep(0.20, True, battle=1, act=0) for _ in range(12)),
        *(CriticCreditStep(0.60, False, battle=1, act=1) for _ in range(14)),
        *(CriticCreditStep(0.80, True, battle=2, act=2) for _ in range(18)),
    )
    # Strongly-typed ArchiveOutcome directly carries Rust's cleared_act3_first_boss flag (no getattr fallback).
    outcome_boss1_cleared = ArchiveOutcome(result="defeat", source="native", cleared_act3_first_boss=True)
    outcome_boss1_failed = ArchiveOutcome(result="defeat", source="native", cleared_act3_first_boss=False)
    progress_b1 = NativeMilestones(floors_by_act=(16, 16, 15), bosses_by_act=(1, 1, 1))
    dummy_steps = tuple(SimpleNamespace() for _ in range(len(credit_b1)))
    ep0 = RecipeEpisode(
        run_id="run-0", steps=dummy_steps, behavior_logps=(0.0,) * len(dummy_steps),  # type: ignore[arg-type]
        outcome=outcome_boss1_cleared, progress=progress_b1, ascension=10, policy_id="sess:1",
        critic_inputs=(None,) * len(dummy_steps), critic_credit=credit_b1,
    )
    ep1 = RecipeEpisode(
        run_id="run-1", steps=dummy_steps, behavior_logps=(0.0,) * len(dummy_steps),  # type: ignore[arg-type]
        outcome=outcome_boss1_failed, progress=progress_b1, ascension=10, policy_id="sess:1",
        critic_inputs=(None,) * len(dummy_steps), critic_credit=credit_b1,
    )
    assert ep0.boss_cleared == (True, True, True, False)
    assert ep1.boss_cleared == (True, True, False, False)
    reports = (
        SlotReport(slot=plan_a10.slots[0], stop="terminal", steps=len(dummy_steps), policy_decisions=len(dummy_steps), outcome=outcome_boss1_cleared, score=0.5),
        SlotReport(slot=plan_a10.slots[1], stop="terminal", steps=len(dummy_steps), policy_decisions=len(dummy_steps), outcome=outcome_boss1_failed, score=0.4),
    )
    collection = RecipeGroupResult(manifest={}, reports=reports, episodes=(ep0, ep1), scores=(0.5, 0.4))

    group_events: list[object] = []
    groups, _, summary, _ = _round_objectives(
        [collection], [plan_a10], evidence=tmp_path / "g0.json", round_index=1,
        emit=group_events.append, track_curriculum=False,
    )
    assert "mean_return" in summary and "mean_progress" not in summary
    assert all("mean_return" in e and "mean_progress" not in e for e in group_events if isinstance(e, dict))

    expected_w = milestone_value_weights(pure_victory=False, dual_boss=True)
    expected_r0 = terminal_return((True, True, True, False), (1.0, 1.0, 1.0), len(dummy_steps), 1500, expected_w)
    expected_r1 = terminal_return((True, True, False, False), (1.0, 1.0, 1.0), len(dummy_steps), 1500, expected_w)
    assert len(groups) == 1 and len(groups[0]) == 2
    assert groups[0][0].boss_cleared == (True, True, True, False)
    assert groups[0][1].boss_cleared == (True, True, False, False)
    assert groups[0][0].reward == pytest.approx(expected_r0)
    assert groups[0][1].reward == pytest.approx(expected_r1)
    assert groups[0][0].reward > groups[0][1].reward
    # Capture-side _round_objectives leaves lambdas unset so commit-time credit synthesis resolves them causally.
    assert groups[0][0].critic_lambda is None and groups[0][0].combat_lambda is None

    # pure_victory=True gives 0.0 reward for clearing only Act 3 Boss 1.
    groups_pure, _, _, _ = _round_objectives(
        [collection], [plan_a10], evidence=tmp_path / "g2.json", round_index=3,
        emit=lambda _: None, track_curriculum=False, pure_victory=True,
    )
    assert all(run.reward == pytest.approx(0.0) for run in groups_pure[0])
    assert groups_pure[0][0].value_weights == milestone_value_weights(pure_victory=True, dual_boss=True)

    # Causal step scale extraction feeds next round's AdaptiveScheduleState.
    sched = AdaptiveScheduleState(
        act_macro_steps_ema=((("Silent", 10), 40.0),),
        battle_steps_ema=((("Silent", 10), 25.0),),
    )
    step_obs = extract_round_step_scales(groups)
    assert len(step_obs) == 2
    assert step_obs[0].act_macro_steps == pytest.approx(12.0)  # mean of act 0 (10) and act 1 (14)
    assert step_obs[0].battle_steps == pytest.approx(15.0)  # mean of battle 1 (12) and battle 2 (18)
    next_sched = sched.update(1, step_scale_observations=step_obs, ema_decay=0.9)
    assert next_sched.effective_critic_lambda_for("Silent", 10) != pytest.approx(
        sched.effective_critic_lambda_for("Silent", 10)
    )


def test_rloo_four_head_critic_scene_experts_and_checkpoint_roundtrip(tmp_path) -> None:
    from autospire.config import CharacterExpertsConfig, SceneExpertsConfig
    from autospire.representation.scene_schema import SCENE_KINDS
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.critic_credit import milestone_value_weights
    from tests.autospire.conftest import native_decision

    torch.manual_seed(123)
    chars = ("Ironclad", "Silent")
    model = RecipePolicy(
        16, 16,
        operations=OPERATIONS, roles=ROLES,
        heads=2, schedule="AB",
        critic=CriticConfig(layers=2, readout_layers=1),
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=8, expert_width=8, characters=chars),
        scene_experts=SceneExpertsConfig(layers="AB", expert_width=8, scenes=SCENE_KINDS),
    )
    opt = _tiny_optimizer(model, lr=0.005)

    # Only Ironclad + combat & map are present in this round; Silent, card_select, and meta are absent!
    from autospire.recipes import RecipeOperand

    d_combat = native_decision(
        "c0", [[1], [2]],
        actions=(RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ())),
        sections=(("combat", 1), ("hand", 1)),
    )
    d_map = native_decision(
        "m0", [[3], [4]],
        actions=(
            RecipeAction("travel", 0, (
                RecipeOperand("map_node", "row", 0),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 0),
            )),
            RecipeAction("travel", 1, (
                RecipeOperand("map_node", "row", 1),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 1),
            )),
        ),
        sections=(("map_nodes", 2),),
    )
    p_c = model.prepare_decision(d_combat, character="Ironclad")
    p_m = model.prepare_decision(d_map, character="Ironclad")
    step_c0 = _self_step(d_combat, 0, prepared=p_c)
    step_c1 = _self_step(d_combat, 1, prepared=p_c)
    step_m0 = _self_step(d_map, 0, prepared=p_m)
    step_m1 = _self_step(d_map, 1, prepared=p_m)
    private = CriticInputs("rev", None, None, None, None, None)

    with torch.no_grad():
        ep0_steps = (step_c0, step_m0)
        ep1_steps = (step_c1, step_m1)
        lps = model.training_batch_losses((
            (ep0_steps, (0, 1), (True, True)),
            (ep1_steps, (0, 1), (True, True)),
        )).log_probs.cpu().tolist()

    w_a10 = milestone_value_weights(pure_victory=False, dual_boss=True)
    credit = (
        CriticCreditStep(0.65, True, battle=1, act=2),
        CriticCreditStep(0.90, False, battle=1, act=2),
    )
    group = (
        Rollout(
            ep0_steps, 1.0, tuple(lps[:2]),
            critic_inputs=(private, private), critic_credit=credit,
            boss_cleared=(True, True, True, True), value_weights=w_a10,
            character="Ironclad", ascension=10,
        ),
        Rollout(
            ep1_steps, 0.5, tuple(lps[2:]),
            critic_inputs=(private, private), critic_credit=credit,
            boss_cleared=(True, True, True, False), value_weights=w_a10,
            character="Ironclad", ascension=10,
        ),
    )

    actor_char = model.scene.blocks[0].character_experts
    actor_scene = model.scene.blocks[0].scene_experts
    critic_scene = model.critic.transformer.blocks[0].scene_experts
    assert actor_char is not None and actor_scene is not None and critic_scene is not None
    absent_char_idx = actor_char.name_to_index["Silent"]
    absent_scene_idx = actor_scene.name_to_index["meta"]
    critic_absent_scene_idx = critic_scene.name_to_index["card_select"]
    absent_char_before = actor_char.w_in[absent_char_idx].detach().clone()
    absent_scene_before = actor_scene.w_in[absent_scene_idx].detach().clone()
    critic_absent_scene_before = critic_scene.w_in[critic_absent_scene_idx].detach().clone()

    metrics = train_rloo(
        model, opt, (group,),
        options=RLOOOptions(),
        training_memory_budget_bytes=_LARGE_BUDGET,
        debug_validation=True,
    )
    assert metrics.did_update
    assert metrics.critic_q4_loss is not None and metrics.critic_q4_loss > 0.0
    assert metrics.critic_q4_ev is not None
    # Absent character and scene experts remain completely untouched (zero-grad skipped via 3D MoE Muon).
    torch.testing.assert_close(actor_char.w_in[absent_char_idx], absent_char_before)
    torch.testing.assert_close(actor_scene.w_in[absent_scene_idx], absent_scene_before)
    torch.testing.assert_close(
        critic_scene.w_in[critic_absent_scene_idx],
        critic_absent_scene_before,
    )
    assert opt.expert_steps[("actor", "character_experts", "Ironclad")] == 1
    assert opt.expert_steps[("actor", "character_experts", "Silent")] == 0
    assert opt.expert_steps[("actor", "scene_experts", "combat")] == 1
    assert opt.expert_steps[("actor", "scene_experts", "map")] == 1
    assert opt.expert_steps[("actor", "scene_experts", "card_select")] == 0
    assert opt.expert_steps[("actor", "scene_experts", "meta")] == 0
    assert opt.expert_steps[("critic", "scene_experts", "combat")] == 1
    assert opt.expert_steps[("critic", "scene_experts", "meta")] == 0

    # Durable checkpoint optimizer state round-trip (zero scene_encoder_ema.* entries, exact expert steps restored).
    saved_opt = _training_optimizer_state(model, opt)
    assert not any(k.startswith("scene_encoder_ema.") for k in saved_opt)
    restored_opt = _optimizer(model, OptimizerConfig(learning_rate=0.005).to_json(), saved_opt, expected_updates=1)
    assert restored_opt.expert_steps == opt.expert_steps
