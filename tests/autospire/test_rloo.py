from math import inf, nextafter
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _rows, _self_step

from autospire.config import CriticConfig, OptimizerConfig
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep, policy_advantages_v2
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    _clip_gradients,
    _gradient_norm,
    group_advantages,
    train_rloo,
)
from autospire.training.rloo_math import explained_variance_from_moments

_LARGE_BUDGET = 128 << 20


def _tiny_model(seed: int = 17) -> RecipePolicy:
    torch.manual_seed(seed)
    return RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2, critic=CriticConfig(layers=1),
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
    step_templates = tuple(_self_step(frame, i, pairs=((0, 0),), prepared=prepared) for i in (0, 1))

    with torch.no_grad():
        requests = tuple(
            (tuple(step_templates[a] for a in ep_actions), tuple(range(len(ep_actions))), (True,) * len(ep_actions), False)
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
    assert defaults.critic_value_weight == 1.0
    assert defaults.critic_lambda == 0.92
    assert defaults.critic_relative_loss_weight == 0.5
    assert defaults.max_grad_norm == 3.0

    from_cfg = RLOOOptions.from_config({"behaviorLogProbabilityTolerance": 1e-4})
    assert from_cfg == defaults

    for bad_field in (
        {"criticValueWeight": 0.0},
        {"maxGradNorm": 0.0},
        {"criticMaxGradNorm": 0.0},
        {"ppoEpochs": 0},
    ):
        payload: JSONObject = {"behaviorLogProbabilityTolerance": 1e-4, **bad_field}
        with pytest.raises(ValueError):
            RLOOOptions.from_config(payload)


def test_explained_variance_threshold_matches_credit_diagnostics() -> None:
    assert explained_variance_from_moments(0.0, 0.0, 4) is None
    assert explained_variance_from_moments(4e-25, 0.0, 4) is None
    assert explained_variance_from_moments(4.0, 1.0, 4) == pytest.approx(0.75)


def test_rloo_metrics_to_json_uses_single_snake_case_schema() -> None:
    payload = RLOOMetrics(
        1.5, 0.5, 0.2, 1e-6, 1, 0, 4, 4, 2, 0, True,
        device_batch_count=1, multi_episode_batch_count=1, max_episode_batch_width=2,
        history_adjoint_cohort_count=1, estimated_peak_active_bytes=1024,
        critic_value_loss=0.8, critic_explained_variance=0.5, critic_decisions=4,
        approx_kl=0.01, clip_fraction=0.1, optimizer_steps_performed=2,
    ).to_json()
    assert payload["did_update"] is True
    assert payload["policy_decision_count"] == 4
    assert payload["policy_objective_decision_count"] == 4
    assert payload["policy_active_decision_fraction"] == 1.0
    assert payload["tied_groups"] == 0
    assert payload["approx_kl"] == 0.01
    assert payload["clip_fraction"] == 0.1
    assert payload["ppo_epochs_completed"] == 2
    assert "didUpdate" not in payload and "approxKL" not in payload


def test_joint_rloo_update_trains_actor_critic_and_successor_with_balanced_phases() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (0.8, 0.2), actions=((0, 1), (1, 0)), in_combat=(True, False))
    options = RLOOOptions(difference_weight=0.5, combat_entropy_weight=0.01, between_combat_entropy_weight=0.01)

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
    assert metrics.difference_decision_count == 4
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
    assert policy_advantages_v2(
        steps, (0.5, 0.5), terminal_y=0.5, rloo_advantage=0.0, combat_lambda=0.95,
    ) == pytest.approx((0.0, 0.0))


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
    norm = _gradient_norm([grad])
    assert norm > 0 and norm < inf
    clipped_norm, scale = _clip_gradients([grad], limit=1.0, debug=True)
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
        step_a = _self_step(frame_a, 0, pairs=((0, 0),), prepared=prep_a)
        step_b = _self_step(frame_b, 1, pairs=((0, 0),), prepared=prep_b)
        acts = (0, 0, 1, 1, 2, 2)
        credit = tuple(CriticCreditStep(0.1 * i, in_combat=False, battle=0, act=a) for i, a in enumerate(acts))
        steps_a = (step_a,) * 6
        steps_b = (step_b,) * 6
        with torch.no_grad():
            logps_a = tuple(model.training_batch_losses(((steps_a, tuple(range(6)), (True,) * 6, False),)).log_probs.cpu().tolist())
            logps_b = tuple(model.training_batch_losses(((steps_b, tuple(range(6)), (True,) * 6, False),)).log_probs.cpu().tolist())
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
    assert m_low.critic_q3_ev != pytest.approx(m_high.critic_q3_ev, abs=1e-4)
    assert m_low.critic_q3_mc_ev != pytest.approx(m_low.critic_q3_ev, abs=1e-4)
    payload = m_high.to_json()
    assert payload["critic_q1_mc_ev"] == m_high.critic_q1_mc_ev
    assert payload["critic_q2_mc_ev"] == m_high.critic_q2_mc_ev
    assert payload["critic_q3_mc_ev"] == m_high.critic_q3_mc_ev
