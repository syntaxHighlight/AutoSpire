from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _rows, _self_step

from autospire.config import CharacterExpertsConfig, CriticConfig, OptimizerConfig
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep
from autospire.training import rloo
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import make_optimizer
from kernels.torch_device import default_device


def test_joint_backward_shares_one_scene_forward_and_keeps_actor_frozen_during_calibration() -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    torch.manual_seed(174)
    device = default_device()
    model = RecipePolicy(
        16, 32, operations=OPERATIONS, roles=ROLES, schedule="AB", heads=2,
        critic=CriticConfig(layers=3),
        compute_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    )))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    credit = (CriticCreditStep(False, 0), CriticCreditStep(True, 1), CriticCreditStep(True, 1))
    group = tuple(
        rloo.Rollout(
            tuple(_self_step(frame, i) for i in actions),
            reward, (-0.7,) * 3, critic_inputs=(private,) * 3, critic_credit=credit,
        ) for reward, actions in ((1.0, (0, 1, 1)), (0.0, (0, 0, 1)))
    )

    def run(update_actor: bool):
        # Zero learning rate keeps the same weights across trials. Capture all gradients before step.
        optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-12, weight_decay=0.0))
        gradients = {}

        def record() -> None:
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        with (
            patch.object(optimizer, "step", side_effect=record),
            patch.object(model, "_critic_from_prepared", wraps=model._critic_from_prepared) as forward,
            patch.object(model, "_forward_v8_backbone", wraps=model._forward_v8_backbone) as trunk,
        ):
            metrics = rloo.train_rloo(
                model, optimizer, (group,), training_memory_budget_bytes=memory_active() + (512 << 20),
                options=rloo.RLOOOptions(policy_update_enabled=update_actor),
            )
        # No Actor rows were supplied here. The first pass computes frozen values offline.
        # Actor-enabled updates flow shared trunk gradients into Critic (stop_gradient=False default);
        # Critic-only calibration detaches trunk cleanly.
        assert [call.args[0].packed_visible.requires_grad for call in forward.call_args_list] == [False, update_actor]
        assert len(trunk.call_args_list) == 2
        assert metrics.critic_device_batch_count == metrics.device_batch_count == 1
        assert metrics.critic_decisions == 6
        return metrics, gradients

    joint, gradients = run(True)
    calibration, critic_only = run(False)
    assert calibration.critic_value_loss == pytest.approx(joint.critic_value_loss)
    assert all(key.startswith("critic.") for key in critic_only)
    assert gradients["entities.scene_summary_embed.weight"].count_nonzero()
    assert gradients["critic.readout.weight"].count_nonzero()
    for key, grad in critic_only.items():
        torch.testing.assert_close(grad, gradients[key])


def test_adaptive_mixed_character_actor_groups_merge_and_split_by_budget() -> None:
    torch.manual_seed(498)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, schedule="AB", heads=2,
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig("B", 8, 8, ("Ironclad", "Silent")),
    )
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
    )))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    groups = []
    for index, (length, character) in enumerate(((4, "Silent"), (2, "Ironclad"), (4, "Ironclad"), (2, "Silent"))):
        step = _self_step(frame, index % 2, character=character)
        groups.append((rloo.Rollout(
            (step,) * length, float(index % 2), (-0.7,) * length, critic_inputs=(private,) * length,
            critic_credit=(CriticCreditStep(True, 1),) * length,
        ),))

    groups = [tuple(g[0] for g in groups[:2]), tuple(g[0] for g in groups[2:])]
    base_memory = model.training_memory(0, 4 * sum(p.numel() for p in model.parameters()))
    options = rloo.RLOOOptions(update_minibatches=1)

    def run(budget: int, *, memory=base_memory):
        optimizer = make_optimizer(model, OptimizerConfig(learning_rate=1e-12, weight_decay=0.0))
        gradients = {}

        def record() -> None:
            gradients.update({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})

        with (
            patch.object(optimizer, "step", side_effect=record),
            patch.object(model, "training_memory", return_value=memory),
            patch.object(model, "prepare_training_batch", wraps=model.prepare_training_batch) as actors,
        ):
            result = rloo.train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=budget)
        assert result.critic_decisions == 12
        assert actors.call_count == result.device_batch_count
        return result, gradients, actors.call_args_list

    # Generous budget: different characters with the same private flag merge into a single device batch.
    merged, expected, merged_calls = run(64 << 20)
    assert merged.device_batch_count == 1
    assert {steps[0].character for steps, *_ in merged_calls[0].args[0]} == {"Ironclad", "Silent"}

    # Tight budget: still splits safely across multiple device batches with identical loss & gradients.
    tight_memory = replace(base_memory, scene_hidden=65536)
    split, actual, _ = run(24 << 20, memory=tight_memory)
    assert split.device_batch_count > 1
    assert split.loss == pytest.approx(merged.loss, abs=1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-4)


def test_same_learner_refreshes_frozen_behavior_across_updates() -> None:
    torch.manual_seed(497)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2, critic=CriticConfig(layers=1),
    )
    optimizer = make_optimizer(model, OptimizerConfig(learning_rate=0.0005))
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
    )))
    prepared = model.prepare_decision(frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    steps = tuple(_self_step(frame, i, prepared=prepared) for i in (0, 1))

    @torch.no_grad()
    def sample(action: int, score: float) -> rloo.Rollout[RecipeStep]:
        decision, = model.decisions((prepared,))
        logp = decision.root_log_probs[action].item()
        return rloo.Rollout(
            (steps[action],), score, (logp,), critic_inputs=(private,), critic_credit=(CriticCreditStep(True, 1),),
        )

    for index in range(1, 5):
        groups = ((sample(0, 1.0), sample(1, 0.0)),)
        result = rloo.train_rloo(
            model, optimizer, groups, options=rloo.RLOOOptions(), debug_validation=True,
            training_memory_budget_bytes=memory_active() + (128 << 20),
        )
        assert result.did_update and result.group_count == 1
        assert result.max_behavior_log_probability_error == pytest.approx(0.0, abs=1e-5)
        assert result.policy_objective_decision_count == result.critic_decisions == 2
        assert optimizer.step_count == index


def test_training_batch_keeps_actor_and_critic_rows_and_gradients_in_order() -> None:
    torch.manual_seed(184)
    model = RecipePolicy(
        16, 16, operations=OPERATIONS, roles=ROLES, schedule="AB", heads=2, critic=CriticConfig(layers=3),
    )
    frames = [
        _decode(_rows(*range(length)), RecipeRoutes((
            RecipeAction("end", 0, ()), RecipeAction("leave", 1, ()),
        )))
        for length in (3, 1, 4, 2, 5, 3)
    ]
    steps = tuple(
        _self_step(frame, i % 2)
        for i, frame in enumerate(frames)
    )
    inputs = tuple(CriticInputs(frame.revision, None, None, None, None, None) for frame in frames)
    weights = torch.arange(1.0, 7.0)

    def run_batched():
        actor = model.training_batch_losses(
            ((steps, tuple(range(6)), (True,) * 6),), critic_inputs=inputs,
        )
        out = actor.critic_output
        assert out is not None
        loss = (actor.log_probs + out.win_logit) @ weights
        grads = torch.autograd.grad(
            loss, (model.entities.scene_summary_embed.weight, model.critic.query, model.critic.win_head.weight),
        )
        return out.win_logit, actor.log_probs, actor.entropies, grads

    def run_single_items():
        logits_parts, lp_parts, ent_parts = [], [], []
        grad_sums = [
            torch.zeros_like(p)
            for p in (model.entities.scene_summary_embed.weight, model.critic.query, model.critic.win_head.weight)
        ]
        for i in range(6):
            actor = model.training_batch_losses(((steps, (i,), (True,)),), critic_inputs=(inputs[i],))
            out = actor.critic_output
            assert out is not None
            logits_parts.append(out.win_logit)
            lp_parts.append(actor.log_probs)
            ent_parts.append(actor.entropies)
            loss = (actor.log_probs + out.win_logit) * weights[i]
            grads = torch.autograd.grad(
                loss.sum(), (model.entities.scene_summary_embed.weight, model.critic.query, model.critic.win_head.weight),
            )
            for acc, grad in zip(grad_sums, grads, strict=True):
                acc.add_(grad)
        return (
            torch.cat(logits_parts, dim=0),
            torch.cat(lp_parts, dim=0),
            torch.cat(ent_parts, dim=0),
            tuple(grad_sums),
        )

    actual = run_batched()
    expected = run_single_items()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-4)
