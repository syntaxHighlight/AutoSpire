from math import inf, nextafter
from unittest.mock import patch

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
from autospire.training.critic_credit import CriticCreditStep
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
            CriticCreditStep(combat, battle=1 if combat else 0)
            for combat in in_combat[:len(ep_actions)]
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
    assert defaults.between_causal_beta == 0.25
    assert defaults.update_minibatches == 4 and defaults.target_kl == 0.02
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
    assert payload["optimizer_steps_performed"] == 2
    assert "didUpdate" not in payload and "approxKL" not in payload


def test_joint_rloo_update_trains_actor_and_critic_with_balanced_phases() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)), in_combat=(True, False))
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
    group = _make_group(model, (0.0, 0.0), actions=((0, 1), (1, 0)), in_combat=(True, False))
    metrics = train_rloo(
        model, optimizer, (group,), options=RLOOOptions(),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert metrics.did_update is True
    assert metrics.tied_group_count == 1
    assert metrics.critic_decisions == 4
    assert optimizer.step_count == 1


def test_rloo_audit_rejects_behavior_logp_mismatch_before_publication() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)), bad_logp=-5.0)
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
    group = _make_group(model, (1.0, 0.0))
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

    group2 = _make_group(model, (1.0, 0.0))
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
    group = _make_group(model, (1.0, 0.0))
    with pytest.raises(RLOOError, match="memory budget"):
        train_rloo(
            model, optimizer, (group,), options=RLOOOptions(),
            training_memory_budget_bytes=1,
        )
    assert optimizer.step_count == 0


def test_rloo_ppo_clip_multi_epoch_and_target_kl_early_stop() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)))

    # Multi-epoch PPO performs up to ppo_epochs steps and emits approx_kl & clip_fraction.
    metrics = train_rloo(
        model, optimizer, (group,),
        options=RLOOOptions(ppo_epochs=2, ppo_clip_eps=0.2, target_kl=None),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert metrics.did_update is True
    assert metrics.optimizer_steps_performed == 2
    assert metrics.approx_kl is not None and metrics.clip_fraction is not None
    payload = metrics.to_json()
    assert "approx_kl" in payload and "clip_fraction" in payload and payload["optimizer_steps_performed"] == 2

    # Tiny target_kl stops after epoch 0 while preserving published gradient metrics.
    model2 = _tiny_model()
    optimizer2 = _tiny_optimizer(model2, lr=0.1)
    group2 = _make_group(model2, (1.0, 0.0), actions=((0, 1), (1, 0)))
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


def test_rloo_update_minibatches_steps_per_stratified_minibatch_and_respects_target_kl() -> None:
    model = _tiny_model(seed=11)
    optimizer = _tiny_optimizer(model, lr=0.02)
    g1 = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)))
    g2 = _make_group(model, (1.0, 0.0), actions=((1, 0), (0, 1)))
    g3 = _make_group(model, (1.0, 0.0), actions=((0, 1), (1, 0)))
    g4 = _make_group(model, (1.0, 0.0), actions=((1, 0), (0, 1)))

    metrics = train_rloo(
        model, optimizer, (g1, g2, g3, g4),
        options=RLOOOptions(ppo_epochs=1, update_minibatches=2, ppo_clip_eps=0.2, target_kl=None),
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
    g1b = _make_group(model2, (1.0, 0.0), actions=((0, 1), (1, 0)))
    g2b = _make_group(model2, (1.0, 0.0), actions=((1, 0), (0, 1)))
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
    # and exact subset Critic EV (matching minibatch 0 alone).
    assert stopped.approx_kl is not None
    assert stopped.approx_kl > 1e-12
    assert stopped.critic_explained_variance is not None
    assert stopped.critic_combat_value_loss is not None
    assert stopped.critic_combat_explained_variance is not None

    model_ref = _tiny_model(seed=11)
    opt_ref = _tiny_optimizer(model_ref, lr=0.2)
    g1_ref = _make_group(model_ref, (1.0, 0.0), actions=((0, 1), (1, 0)))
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
    group1 = _make_group(model1, (1.0, 0.0), actions=((0, 1), (1, 0)))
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
    group2 = _make_group(model2, (1.0, 0.0), actions=((0, 1), (1, 0)))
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
    group3 = _make_group(model3, (1.0, 0.0), actions=((0, 1), (1, 0)))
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
    group4 = _make_group(model4, (1.0, 0.0), actions=((0, 1), (1, 0)), bad_logp=-5.0)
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
    group = _make_group(model, (1.0, 0.0))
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


def test_critic_mc_metrics_do_not_depend_on_actor_gae_lambda() -> None:
    routes = RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    ))
    frame_a = _decode(_rows(1, 2), routes)
    frame_b = _decode(_rows(3, 4), routes)
    private_a = CriticInputs(frame_a.revision, None, None, None, None, None)
    private_b = CriticInputs(frame_b.revision, None, None, None, None, None)

    def run_with_lambda(combat_lambda: float) -> RLOOMetrics:
        model = _tiny_model(seed=41)
        # Undo the 0.01 initialization scale so the two inputs give distinct predictions
        # and the EV comparison tests lambda dependence away from a constant predictor.
        with torch.no_grad():
            model.critic.readout.weight.mul_(100)
        optimizer = _tiny_optimizer(model, lr=0.005)
        prep_a = model.prepare_decision(frame_a)
        prep_b = model.prepare_decision(frame_b)
        step_a = _self_step(frame_a, 0, prepared=prep_a)
        step_b = _self_step(frame_b, 1, prepared=prep_b)
        credit = (CriticCreditStep(True, 1),) * 5 + (CriticCreditStep(False),)
        steps_a = (step_a,) * 6
        steps_b = (step_b,) * 6
        with torch.no_grad():
            logps_a = tuple(model.training_batch_losses(((steps_a, tuple(range(6)), (True,) * 6),)).log_probs.cpu().tolist())
            logps_b = tuple(model.training_batch_losses(((steps_b, tuple(range(6)), (True,) * 6),)).log_probs.cpu().tolist())
        group = (
            Rollout(steps_a, 1.0, logps_a, (private_a,) * 6, credit),
            Rollout(steps_b, 0.0, logps_b, (private_b,) * 6, credit),
        )
        return train_rloo(
            model, optimizer, (group,), options=RLOOOptions(combat_lambda=combat_lambda),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )

    low, high = run_with_lambda(0.5), run_with_lambda(0.99)
    for name in ("critic_value_loss", "critic_brier_score", "critic_explained_variance"):
        assert getattr(low, name) is not None
        assert getattr(low, name) == pytest.approx(getattr(high, name))
        assert high.to_json()[name] == getattr(high, name)
    assert low.critic_explained_variance != pytest.approx(0.0, abs=1e-6)


def test_noncontiguous_report_keeps_domain_and_terminal_label_in_request_order() -> None:
    from autospire.training.rloo_plan import Block

    model = _tiny_model()
    group = _make_group(model, (1.0, 0.0), actions=((1, 0, 1, 0), (0, 1)), in_combat=(True, False, True, False))
    episodes, _, _ = rloo._prepare((group,), RLOOOptions(), debug_validation=False)
    report = rloo_credit._build_critic_report_host((Block(episodes[0], (3, 0, 2)), Block(episodes[1], (1,))))
    assert report.metadata[0].tolist() == [1, 1, 1, 0]
    assert report.metadata[1].tolist() == [0, 1, 1, 0]
    assert report.metadata[2].tolist() == pytest.approx([0.5, 0.5, 0.5, 1.0 / (2.0 ** 0.5)])


def test_frozen_actor_calibration_advances_only_critic_clock() -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    group = _make_group(model, (1.0, 0.0))
    metrics = train_rloo(
        model, optimizer, (group, group), options=RLOOOptions(policy_update_enabled=False),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
    )
    assert metrics.did_update and metrics.policy_objective_decision_count == 0
    assert optimizer.critic_step_count == metrics.optimizer_steps_performed == 2
    assert optimizer.actor_step_count == metrics.actor_steps_performed == 0
    assert not torch.equal(model.critic.readout.weight, before["critic.readout.weight"])
    for name, param in model.named_parameters():
        if not name.startswith("critic."):
            assert torch.equal(param, before[name])


def test_rloo_actor_scene_experts_and_checkpoint_roundtrip() -> None:
    from autospire.config import CharacterExpertsConfig, SceneExpertsConfig
    from autospire.representation.scene_schema import SCENE_KINDS
    from autospire.training._support import _optimizer, _training_optimizer_state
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

    credit = (CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    group = (
        Rollout(
            ep0_steps, 1.0, tuple(lps[:2]),
            critic_inputs=(private, private), critic_credit=credit,
            character="Ironclad", ascension=10,
        ),
        Rollout(
            ep1_steps, 0.0, tuple(lps[2:]),
            critic_inputs=(private, private), critic_credit=credit,
            character="Ironclad", ascension=10,
        ),
    )

    actor_char = model.scene.blocks[0].character_experts
    actor_scene = model.scene.blocks[0].scene_experts
    assert actor_char is not None and actor_scene is not None
    absent_char_idx = actor_char.name_to_index["Silent"]
    absent_scene_idx = actor_scene.name_to_index["meta"]
    absent_char_before = actor_char.w_in[absent_char_idx].detach().clone()
    absent_scene_before = actor_scene.w_in[absent_scene_idx].detach().clone()

    metrics = train_rloo(
        model, opt, (group,),
        options=RLOOOptions(),
        training_memory_budget_bytes=_LARGE_BUDGET,
        debug_validation=True,
    )
    assert metrics.did_update
    assert metrics.critic_value_loss is not None and metrics.critic_value_loss > 0.0
    assert metrics.critic_explained_variance is not None
    # Absent character and scene experts remain completely untouched (zero-grad skipped via 3D MoE Muon).
    torch.testing.assert_close(actor_char.w_in[absent_char_idx], absent_char_before)
    torch.testing.assert_close(actor_scene.w_in[absent_scene_idx], absent_scene_before)
    assert opt.expert_steps[("actor", "character_experts", "Ironclad")] == 1
    assert opt.expert_steps[("actor", "character_experts", "Silent")] == 0
    assert opt.expert_steps[("actor", "scene_experts", "combat")] == 1
    assert opt.expert_steps[("actor", "scene_experts", "map")] == 1
    assert opt.expert_steps[("actor", "scene_experts", "card_select")] == 0
    assert opt.expert_steps[("actor", "scene_experts", "meta")] == 0

    # Durable checkpoint optimizer state round-trip (zero scene_encoder_ema.* entries, exact expert steps restored).
    saved_opt = _training_optimizer_state(model, opt)
    assert not any(k.startswith("scene_encoder_ema.") for k in saved_opt)
    restored_opt = _optimizer(model, OptimizerConfig(learning_rate=0.005).to_json(), saved_opt, expected_updates=1)
    assert restored_opt.expert_steps == opt.expert_steps


@pytest.mark.parametrize("minibatches", [1, 2])
def test_lag_one_overshoot_stops_before_first_step(minibatches: int) -> None:
    model = _tiny_model()
    optimizer = _tiny_optimizer(model)
    group = _make_group(model, (1.0, 0.0), bad_logp=-5.0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    metrics = train_rloo(
        model, optimizer, (group, group), options=RLOOOptions(target_kl=0.02, update_minibatches=minibatches),
        training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        off_policy=True,
    )
    assert not metrics.did_update
    assert metrics.kl_early_stop and metrics.approx_kl is not None and metrics.approx_kl > 0.02
    assert metrics.optimizer_steps_performed == metrics.actor_steps_performed == 0
    assert metrics.policy_objective_decision_count == 0
    for name, param in model.named_parameters():
        assert param.grad is None
        assert torch.equal(before[name], param)


def test_ppo_clips_only_favorable_changes_and_rewards_raw_joint_entropy() -> None:
    from autospire.training import rloo_update
    from autospire.training.rloo_math import TrainingBatchLosses, build_policy_advantage_arrays, compute_policy_scales
    from autospire.training.rloo_plan import Block

    model = _tiny_model()
    options = RLOOOptions()
    group = _make_group(model, (1.0, 0.0))
    episodes, _, _ = rloo._prepare((group,), options, debug_validation=False)
    blocks = tuple(Block(episode, (0, 1)) for episode in episodes)
    advantages = build_policy_advantage_arrays(episodes, {0: (1, 1), 1: (-1, -1)})
    prepared = rloo_update._build_policy_report_host(
        blocks, advantages_by_episode=advantages,
        policy_scales=compute_policy_scales(episodes, options), include_behavior=True,
    )
    old = torch.tensor([p for episode in episodes for p in episode.behavior_logs])
    current = (old + torch.tensor([1.4, 0.6, 0.6, 1.4]).log()).requires_grad_()
    entropies = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    losses = TrainingBatchLosses(current, entropies, choice_counts=torch.tensor([4, 8, 4, 8]))
    loss, _, _ = rloo_update._batch_report(
        losses, options, reports=rloo_update._Reports(), debug_validation=True, audit_behavior=False,
        off_policy=True, prepared=prepared, uploaded=None,
    )
    loss.backward()
    assert loss.item() == pytest.approx(
        -0.65 * (1.2 - 0.8) / 2 - 0.35 * (0.6 - 1.4) / 2 - 0.0025 * 0.2 - 0.006 * 0.3,
        abs=1e-7,
    )
    torch.testing.assert_close(current.grad, torch.tensor([0.0, -0.105, 0.0, 0.245]))
    torch.testing.assert_close(entropies.grad, torch.tensor([-0.00125, -0.003, -0.00125, -0.003]))


def test_critic_warmup_skips_actor_autograd_while_keeping_entropy_metrics() -> None:
    model = _tiny_model(seed=29)
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (1.0, 0.0))
    actor_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("critic.")
    }
    critic_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("critic.")
    }
    observed_flags: list[tuple[bool, bool]] = []
    real_losses = model.training_batch_losses

    def spy_losses(*args, **kwargs):
        result = real_losses(*args, **kwargs)
        assert result.critic_logits is not None
        observed_flags.append((result.log_probs.requires_grad, result.critic_logits.requires_grad))
        return result

    with patch.object(model, "training_batch_losses", side_effect=spy_losses):
        metrics = train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=False, update_minibatches=1),
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
        )
    assert observed_flags and all(flag == (False, True) for flag in observed_flags)
    assert metrics.did_update and metrics.optimizer_steps_performed == 1
    assert metrics.actor_steps_performed == 0
    assert metrics.combat_entropy is not None and metrics.between_combat_entropy is not None
    assert metrics.critic_value_loss is not None
    for name, before in actor_before.items():
        assert torch.equal(model.get_parameter(name), before)
    assert any(not torch.equal(model.get_parameter(name), before) for name, before in critic_before.items())


def test_critic_warmup_does_not_poison_joint_memory_calibrator() -> None:
    model = _tiny_model(seed=31)
    optimizer = _tiny_optimizer(model, lr=0.05)
    group = _make_group(model, (1.0, 0.0))
    plan_grad_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    calibrator = model.training_memory(0, plan_grad_bytes).make_calibrator()
    calibrator.model._min_signal_bytes = 1
    observed_update_flags: list[bool] = []
    real_observe = calibrator.observe

    def spy_observe(*args, **kwargs):
        observed_update_flags.append(bool(kwargs.get("update_weights", True)))
        return real_observe(*args, **kwargs)

    with (
        patch.object(calibrator, "observe", side_effect=spy_observe),
        patch.object(rloo, "_track_calibrator_memory", return_value=True),
        patch.object(rloo, "memory_device_total", return_value=1 << 36),
        patch.object(rloo, "sample_memory_peak", return_value=1 << 20),
        patch.object(rloo, "memory_active", return_value=0),
        patch.object(rloo, "memory_alloc_retries", return_value=0),
    ):
        train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=False, update_minibatches=1),
            training_memory_budget_bytes=_LARGE_BUDGET,
            calibrator=calibrator,
        )
    assert observed_update_flags and all(flag is False for flag in observed_update_flags)
    assert calibrator.model.observations == 0
    assert calibrator.model.summary()["theta"] == [1.0] * len(calibrator.model.summary()["theta"])

    observed_update_flags.clear()
    with (
        patch.object(calibrator, "observe", side_effect=spy_observe),
        patch.object(rloo, "_track_calibrator_memory", return_value=True),
        patch.object(rloo, "memory_device_total", return_value=1 << 36),
        patch.object(rloo, "sample_memory_peak", return_value=1 << 20),
        patch.object(rloo, "memory_active", return_value=0),
        patch.object(rloo, "memory_alloc_retries", return_value=0),
    ):
        train_rloo(
            model, optimizer, (group,),
            options=RLOOOptions(policy_update_enabled=True, update_minibatches=1),
            training_memory_budget_bytes=_LARGE_BUDGET,
            calibrator=calibrator,
        )
    assert observed_update_flags and all(flag is True for flag in observed_update_flags)
    assert calibrator.model.observations > 0
