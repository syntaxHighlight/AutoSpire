"""Unit tests for Wave 1 Slice C learner optimizations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_recipe_critic import _decode, _draw, _encounters, _moves, _rooms, _rows, _self_step

from autospire.config import (
    CharacterExpertsConfig,
    CriticConfig,
    OptimizerConfig,
    SceneExpertsConfig,
)
from autospire.critic_inputs import CriticInputs
from autospire.recipes import RecipeAction, RecipeOperand, RecipeRoutes
from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
from autospire.torch_model import critic as critic_mod
from autospire.torch_model import layers as layers_mod
from autospire.torch_model.layers import (
    PackedReadout,
    TransformerStack,
    apply_qk_norm,
    refresh_training_weights,
)
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.training import rloo, rloo_credit, rloo_update
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import make_optimizer
from autospire.training.rloo import RLOOError, RLOOOptions, Rollout, train_rloo
from autospire.training.rloo_update import _clip_gradient_groups, _clip_gradients, commit_gradient_step
from kernels.torch_device import ColumnTransfer

_LARGE_BUDGET = 128 << 20


def _attend(
    qkv: torch.Tensor,
    q_norm: torch.nn.RMSNorm | None = None,
    k_norm: torch.nn.RMSNorm | None = None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    if q_norm is not None and k_norm is not None:
        qkv = apply_qk_norm(qkv, q_norm, k_norm, inplace=inplace)
    return qkv.mean(1)


def _v3_model(seed: int = 31, *, schedule: str = "AB") -> RecipePolicy:
    torch.manual_seed(seed)
    return RecipePolicy(
        8,
        16,
        operations=OPERATIONS,
        roles=ROLES,
        heads=2,
        schedule=schedule,
        critic=CriticConfig(layers=1, act_boss_heads=4, domain_readouts=True),
        character_experts=CharacterExpertsConfig(
            layers="AB", shared_width=16, expert_width=8, characters=("ironclad", "silent"),
        ),
        scene_experts=SceneExpertsConfig(
            layers="AB", expert_width=8, scenes=SCENE_KINDS,
        ),
        scene_action_heads=True,
    )


def _make_v3_group(
    model: RecipePolicy,
    rewards: tuple[float, ...],
    *,
    actions: tuple[tuple[int, ...], ...] = ((0, 1), (1, 0)),
    in_combat: tuple[bool, ...] = (True, False),
) -> tuple[Rollout, ...]:
    frame = _decode(
        _rows(1, 2),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
    )
    prepared = model.prepare_decision(frame, character="ironclad")
    private = CriticInputs(frame.revision, None, None, None, None, None)
    step_templates = tuple(_self_step(frame, i, pairs=((0, 0),), prepared=prepared) for i in (0, 1))

    with torch.no_grad():
        requests = tuple(
            (
                tuple(step_templates[a] for a in ep_actions),
                tuple(range(len(ep_actions))),
                (True,) * len(ep_actions),
                False,
            )
            for ep_actions in actions
        )
        all_logps = model.training_batch_losses(requests).log_probs.cpu().tolist()

    group: list[Rollout] = []
    offset = 0
    for reward, ep_actions in zip(rewards, actions, strict=True):
        steps = tuple(step_templates[a] for a in ep_actions)
        ep_logps = tuple(all_logps[offset:offset + len(ep_actions)])
        offset += len(ep_actions)
        credit = tuple(
            CriticCreditStep(0.1 * i, combat, battle=1 if combat else 0)
            for i, combat in enumerate(in_combat[:len(ep_actions)])
        )
        group.append(
            Rollout(
                steps,
                reward,
                ep_logps,
                critic_inputs=(private,) * len(ep_actions),
                critic_credit=credit,
                character="ironclad",
                boss_cleared=(True, False, False, False),
            )
        )
    return tuple(group)


@pytest.mark.parametrize("use_training", [True, False])
@pytest.mark.parametrize("with_readout", [False, True])
def test_transformer_stack_packed_uses_residual_norm_add2_between_layers_and_preserves_final_fp32(
    use_training: bool, with_readout: bool,
) -> None:
    torch.manual_seed(703)
    chars = ("A", "B")
    scenes = ("combat", "map")
    stack = TransformerStack(
        16, 2, 3, 32,
        expert_layers=(0, 1, 2), shared_hidden=16, expert_hidden=8, characters=chars,
        scene_expert_layers=(0, 1, 2), scene_expert_hidden=8, scenes=scenes,
    )
    with torch.no_grad():
        for block in stack.blocks:
            for exp in block.character_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.1)
            for exp in block.scene_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.1)
    reference = deepcopy(stack)
    if use_training:
        refresh_training_weights(stack)
        refresh_training_weights(reference)

    char_slices = (("A", 0, 5), ("B", 5, 10))
    scene_slices = (("combat", 0, 4), ("map", 4, 10))
    readout = (
        PackedReadout(torch.tensor([0, 6]), lambda q, k, v: q + k.mean(0) + v.mean(0))
        if with_readout else None
    )
    r_char_slices = (("A", 0, 1), ("B", 1, 2)) if with_readout else None
    r_scene_slices = (("combat", 0, 1), ("map", 1, 2)) if with_readout else None

    add2_calls = 0
    real_add2 = layers_mod._residual_norm_add2

    def spy_add2(*args, **kwargs):
        nonlocal add2_calls
        add2_calls += 1
        return real_add2(*args, **kwargs)

    x = torch.randn(10, 16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    with patch.object(layers_mod, "_residual_norm_add2", side_effect=spy_add2):
        actual = stack.packed(
            x, _attend, compute_dtype=torch.bfloat16,
            character_slices=char_slices, scene_slices=scene_slices,
            readout=readout, readout_character_slices=r_char_slices, readout_scene_slices=r_scene_slices,
        )
    # 3 body layers -> 2 inter-layer transitions; with readout (2 body layers) -> 1 inter-layer transition.
    assert add2_calls == (1 if with_readout else 2)
    assert actual.dtype == torch.float32

    # Build unfused reference output manually using training_residual / projection_residual.
    tokens_ref = x_ref.float()
    body = (0, 1) if with_readout else (0, 1, 2)
    norm_ref = layers_mod._projection_norm(reference.blocks[0].self_norm, tokens_ref, torch.bfloat16, fused=False)
    for pos, idx in enumerate(body):
        blk = reference.blocks[idx]
        if use_training:
            tokens_ref, delta_ref = blk.training_residual(
                tokens_ref, _attend, norm_ref, None, char_slices, fused_norm=False, scene_slices=scene_slices,
            )
        else:
            tokens_ref, delta_ref = blk.projection_residual(
                tokens_ref, _attend, norm_ref, cached_ffn=None, grouped_slice_meta=None, fused_norm=False,
                character_slices=char_slices, scene_slices=scene_slices,
            )
        if pos + 1 < len(body):
            tokens_ref, norm_ref = layers_mod._residual_norm(
                tokens_ref, delta_ref, reference.blocks[body[pos + 1]].self_norm, fused=False,
            )
        else:
            tokens_ref = (tokens_ref.float() if readout is None else tokens_ref) + delta_ref
    if readout is not None:
        tokens_ref = reference.blocks[2].forward_packed(
            tokens_ref, readout, compute_dtype=torch.float32,
            character_slices=r_char_slices, scene_slices=r_scene_slices, output_fp32=True,
        )
    expected = layers_mod.policy_norm(reference.final_norm, tokens_ref.float())

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cot = torch.randn_like(actual)
    actual.backward(cot)
    expected.backward(cot)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    for (name, p), ref_p in zip(stack.named_parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=0, atol=0, msg=name)


def test_ppo_multi_epoch_reuses_advantages_scales_reports_and_cleans_up_caches() -> None:
    model_cached = _v3_model(seed=43)
    opt_cached = make_optimizer(model_cached, OptimizerConfig(learning_rate=0.05))
    group_cached = _make_v3_group(model_cached, (0.9, 0.1), actions=((0, 1), (1, 0)), in_combat=(True, False))

    model_uncached = _v3_model(seed=43)
    opt_uncached = make_optimizer(model_uncached, OptimizerConfig(learning_rate=0.05))
    group_uncached = _make_v3_group(model_uncached, (0.9, 0.1), actions=((0, 1), (1, 0)), in_combat=(True, False))

    options = RLOOOptions(
        ppo_epochs=2, ppo_clip_eps=0.2, target_kl=None,
        difference_grad_cap=0.0, behavior_log_probability_tolerance=1e-5,
    )

    counts = {
        "build_adv": 0,
        "compute_scales": 0,
        "build_policy_report": 0,
        "build_critic_report": 0,
        "policy_to_device": 0,
        "critic_to_device": 0,
        "zero_grads": 0,
    }
    captured_credits: list[rloo_credit._RoundCredit] = []

    real_build_adv = rloo.build_policy_advantages
    real_compute_scales = rloo.compute_policy_scales
    real_build_pol = rloo_update._build_policy_report_cache
    real_build_crit = rloo_credit._build_critic_report_host
    real_pol_to_dev = rloo_update.to_device
    real_crit_to_dev = rloo_credit.to_device
    real_zero = rloo._zero_all_grads
    real_frozen_credit = rloo._frozen_credit

    def count_adv(*a, **kw):
        counts["build_adv"] += 1
        return real_build_adv(*a, **kw)

    def count_scales(*a, **kw):
        counts["compute_scales"] += 1
        return real_compute_scales(*a, **kw)

    def count_pol(*a, **kw):
        counts["build_policy_report"] += 1
        return real_build_pol(*a, **kw)

    def count_crit(*a, **kw):
        counts["build_critic_report"] += 1
        return real_build_crit(*a, **kw)

    def count_pol_dev(*a, **kw):
        counts["policy_to_device"] += 1
        return real_pol_to_dev(*a, **kw)

    def count_crit_dev(*a, **kw):
        counts["critic_to_device"] += 1
        return real_crit_to_dev(*a, **kw)

    def count_zero(*a, **kw):
        counts["zero_grads"] += 1
        return real_zero(*a, **kw)

    def spy_frozen(*a, **kw):
        credit = real_frozen_credit(*a, **kw)
        captured_credits.append(credit)
        return credit

    with (
        patch.object(rloo, "build_policy_advantages", side_effect=count_adv),
        patch.object(rloo, "compute_policy_scales", side_effect=count_scales),
        patch.object(rloo_update, "_build_policy_report_cache", side_effect=count_pol),
        patch.object(rloo_credit, "_build_critic_report_host", side_effect=count_crit),
        patch.object(rloo_update, "to_device", side_effect=count_pol_dev),
        patch.object(rloo_credit, "to_device", side_effect=count_crit_dev),
        patch.object(rloo, "_zero_all_grads", side_effect=count_zero),
        patch.object(rloo, "_frozen_credit", side_effect=spy_frozen),
    ):
        metrics_cached = train_rloo(
            model_cached, opt_cached, (group_cached,), options=options,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True, off_policy=False,
        )

    assert metrics_cached.optimizer_steps_performed == 2
    n_batches = metrics_cached.device_batch_count
    assert n_batches >= 1
    assert counts["build_adv"] == 1
    assert counts["compute_scales"] == 1
    assert counts["build_policy_report"] == n_batches
    assert counts["build_critic_report"] == n_batches
    assert counts["policy_to_device"] == n_batches
    assert counts["critic_to_device"] == 2 * n_batches
    # 1 initial zero_grad before epoch 0 + 1 finally zero_grad per epoch (not 2 per epoch).
    assert counts["zero_grads"] == 1 + options.ppo_epochs
    # All device report caches on _RoundCredit are cleared in train_rloo's finally block.
    assert len(captured_credits) == 2 and captured_credits[0] is captured_credits[1]
    assert len(captured_credits[0].batch_report_cache) == 0
    assert len(captured_credits[0].policy_report_cache) == 0

    # Uncached baseline: disable policy & critic report caches and re-run advantages/scales each epoch.
    real_batch_report = rloo_update._batch_report
    real_critic_report = rloo_credit._critic_value_report

    def uncached_batch_report(*a, **kw):
        kw["batch_index"] = None
        return real_batch_report(*a, **kw)

    def uncached_critic_report(*a, **kw):
        kw["batch_index"] = None
        return real_critic_report(*a, **kw)

    with (
        patch.object(rloo_update, "_batch_report", side_effect=uncached_batch_report),
        patch.object(rloo_credit, "_critic_value_report", side_effect=uncached_critic_report),
    ):
        metrics_uncached = train_rloo(
            model_uncached, opt_uncached, (group_uncached,), options=options,
            training_memory_budget_bytes=memory_active() + _LARGE_BUDGET,
            debug_validation=True, off_policy=False,
        )

    assert metrics_cached.optimizer_steps_performed == metrics_uncached.optimizer_steps_performed == 2
    assert metrics_cached.loss == pytest.approx(metrics_uncached.loss, abs=1e-7)
    assert metrics_cached.policy_loss == pytest.approx(metrics_uncached.policy_loss, abs=1e-7)
    assert metrics_cached.critic_value_loss == pytest.approx(metrics_uncached.critic_value_loss, abs=1e-7)
    assert metrics_cached.approx_kl == pytest.approx(metrics_uncached.approx_kl, abs=1e-7)
    assert metrics_cached.clip_fraction == pytest.approx(metrics_uncached.clip_fraction, abs=1e-7)
    assert metrics_cached.max_behavior_log_probability_error == pytest.approx(
        metrics_uncached.max_behavior_log_probability_error, abs=1e-12,
    )
    assert metrics_cached.actor_gradient_norm == pytest.approx(metrics_uncached.actor_gradient_norm, abs=1e-7)
    assert metrics_cached.critic_gradient_norm == pytest.approx(metrics_uncached.critic_gradient_norm, abs=1e-7)
    for (n1, p1), (n2, p2) in zip(model_cached.named_parameters(), model_uncached.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_prepared_training_batch_bind_device_reuses_uploaded_slabs() -> None:
    model = _v3_model(seed=59)
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("context", 1), ("combat", 1), ("enemies", 2)),
    )
    prepared_dec = model.prepare_decision(frame, character="ironclad")
    step = _self_step(frame, 0, pairs=((0, 0),), prepared=prepared_dec)
    private = (CriticInputs(frame.revision, _draw((2, 5), (0, 1)), _encounters(6), None, None, None),)
    requests = (((step,), (0,), (True,), False),)

    batch = model.prepare_training_batch(requests, critic_inputs=private)
    assert batch.scene is not None and batch.plan is not None and batch.entities is not None
    assert batch.actions is not None and batch.root_indices is not None and batch.critic is not None

    # Construct CPU-backed ColumnTransfer slabs to verify bind_device + reuse without requiring CUDA.
    def _cpu_transfer(integers, floats) -> ColumnTransfer:
        raw = ColumnTransfer(integers, floats)
        slab = torch.from_numpy(raw._buffer.copy())
        return ColumnTransfer(integers, floats, slab=slab)

    actor_transfer = _cpu_transfer(
        (
            batch.scene.indices,
            batch.plan.gather,
            batch.actions.output_starts,
            batch.actions.root_owners,
            batch.actions.root_starts,
            batch.actions.routes.packed,
            batch.root_indices,
            *batch.actions.scene_bucket_columns(),
            batch.entities.indices,
            batch.entities.offsets,
        ),
        (batch.scene.weights, batch.entities.coefficients),
    )
    anchors = batch.critic.anchors
    critic_transfer = _cpu_transfer(
        (
            *batch.critic.layout.integers,
            anchors.visible_gather,
            anchors.enemy_indices,
            anchors.room_visible_src,
            anchors.room_order,
            anchors.hidden_gather,
        ),
        (batch.critic.layout.packed.availability,),
    )
    batch_with_transfers = replace(
        batch,
        transfer=actor_transfer,
        critic=replace(batch.critic, transfer=critic_transfer),
    )

    bind_calls = 0
    real_bind = ColumnTransfer.bind

    def counting_bind(self: ColumnTransfer, device: torch.device):
        nonlocal bind_calls
        bind_calls += 1
        return real_bind(self, device)

    with patch.object(ColumnTransfer, "bind", autospec=True, side_effect=counting_bind):
        bound = batch_with_transfers.bind_device(model.device)
        assert isinstance(bound, PreparedTrainingBatch)
        assert bound.uploaded is not None and bound.critic is not None and bound.critic.uploaded is not None
        assert bind_calls == 2

        # Calling bind_device again is a no-op, and two training_batch_losses calls reuse uploaded slabs.
        assert bound.bind_device(model.device) is bound
        out1 = model.training_batch_losses(requests, critic_inputs=private, prepared=bound)
        out2 = model.training_batch_losses(requests, critic_inputs=private, prepared=bound)
        assert bind_calls == 2

    # Matches unbound fresh path bit-for-bit.
    ref = model.training_batch_losses(requests, critic_inputs=private, prepared=batch)
    torch.testing.assert_close(out1.log_probs, ref.log_probs, rtol=0, atol=0)
    torch.testing.assert_close(out2.log_probs, ref.log_probs, rtol=0, atol=0)
    assert out1.critic_logits is not None and out2.critic_logits is not None and ref.critic_logits is not None
    torch.testing.assert_close(out1.critic_logits, ref.critic_logits, rtol=0, atol=0)
    torch.testing.assert_close(out2.critic_logits, ref.critic_logits, rtol=0, atol=0)


def test_joint_final_norm_dedup_preserves_exact_trunk_and_final_norm_gradients() -> None:
    torch.manual_seed(61)
    model = _v3_model(seed=61, schedule="AB")
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("context", 1), ("combat", 1), ("enemies", 2)),
    )
    prepared_dec = model.prepare_decision(frame, character="ironclad")
    step = _self_step(frame, 0, pairs=((0, 0),), prepared=prepared_dec)
    private = (CriticInputs(frame.revision, _draw((2, 5), (0, 1)), _encounters(6), None, None, None),)
    target = torch.tensor([[1.0, 0.5, 0.25, 0.0]])

    def run_grads(include_policy: bool, include_critic: bool, scale: float) -> tuple[dict[str, torch.Tensor], int]:
        model.zero_grad()
        final_norm_calls = 0
        real_action_norm = layers_mod.policy_norm

        def counting_norm(layer: torch.nn.RMSNorm, inputs: torch.Tensor) -> torch.Tensor:
            nonlocal final_norm_calls
            if layer is model.scene.final_norm:
                final_norm_calls += 1
            return real_action_norm(layer, inputs)

        with (
            patch("autospire.torch_model.action_head.policy_norm", side_effect=counting_norm),
            patch("autospire.torch_model.critic.policy_norm", side_effect=counting_norm),
        ):
            req = (((step,), (0,), (include_policy,), False),)
            losses = model.training_batch_losses(
                req, critic_inputs=private if include_critic else None, critic_trunk_grad_scale=scale,
            )
            total = torch.tensor(0.0)
            if include_policy:
                total = total - losses.log_probs.sum()
            if include_critic:
                assert losses.critic_logits is not None
                total = total + torch.nn.functional.binary_cross_entropy_with_logits(losses.critic_logits, target)
            total.backward()
        return (
            {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None},
            final_norm_calls,
        )

    actor_only, actor_norm_calls = run_grads(True, False, 1.0)
    critic_only, critic_norm_calls = run_grads(False, True, 1.0)
    assert actor_norm_calls == 1 and critic_norm_calls == 1
    assert actor_only["scene.final_norm.weight"].count_nonzero()
    assert critic_only["scene.final_norm.weight"].count_nonzero()

    for scale in (1.0, 0.5, 0.0):
        joint, joint_norm_calls = run_grads(True, True, scale)
        # Joint V3 forward deduplicates scene.final_norm to a single call!
        assert joint_norm_calls == 1
        for key, c_ref in critic_only.items():
            if key.startswith("critic."):
                torch.testing.assert_close(joint[key], c_ref, rtol=1e-5, atol=1e-7, msg=key)
            else:
                a_ref = actor_only.get(key, torch.zeros_like(c_ref))
                torch.testing.assert_close(joint[key], a_ref + c_ref * scale, rtol=1e-5, atol=1e-7, msg=key)

    # When successor + pcgrad_cap is active (_PCGradSplit), critic must NOT reuse policy's normalized output.
    model_succ = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2, schedule="AB | C",
        critic=CriticConfig(layers=1, act_boss_heads=4),
    )
    frame_s = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
    )
    step_s = _self_step(frame_s, 0, pairs=((0, 0),))
    priv_s = (CriticInputs(frame_s.revision, None, None, None, None, None),)
    req_s = (((step_s,), (0,), (True,), True),)
    norm_calls_pcgrad = 0
    real_norm = layers_mod.policy_norm

    def spy_pcgrad_norm(layer: torch.nn.RMSNorm, inputs: torch.Tensor) -> torch.Tensor:
        nonlocal norm_calls_pcgrad
        if layer is model_succ.scene.final_norm:
            norm_calls_pcgrad += 1
        return real_norm(layer, inputs)

    with (
        patch("autospire.torch_model.action_head.policy_norm", side_effect=spy_pcgrad_norm),
        patch("autospire.torch_model.critic.policy_norm", side_effect=spy_pcgrad_norm),
    ):
        stats: list[torch.Tensor] = []
        losses_s = model_succ.training_batch_losses(
            req_s, critic_inputs=priv_s, critic_trunk_grad_scale=0.5, pcgrad_cap=0.2, pcgrad_stats_sink=stats,
        )
        assert losses_s.critic_logits is not None
        loss_s = -losses_s.log_probs.sum() + losses_s.differences.sum() + losses_s.critic_logits.sum()
        loss_s.backward()
    assert norm_calls_pcgrad == 2
    assert len(stats) == 1


def test_critic_hidden_dtype_path_skips_redundant_cast() -> None:
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1, act_boss_heads=4), critic_move_count=3,
    )
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5),
        RecipeRoutes((RecipeAction("use", 0, (RecipeOperand("target", "row", 4),)),)),
        sections=(("combat", 1), ("enemies", 2), ("map_nodes", 3)),
        critic=[(3, 1, 1), (3, 0, 2), (4, 2, 1), (4, 1, 3), (4, 0, 4)],
    )
    step = _self_step(frame, 0)
    private = CriticInputs(
        frame.revision, None, None, None, _moves((1, 0), (1, 2)), _rooms((2, 1, 0), (1, 3, 4)),
    )
    # CPU path converts hidden entities to float32 (matching CPU _project dtype).
    packed_cpu = model._prepare_critic_inputs((step,), (private,))
    assert packed_cpu.room_hidden is not None
    assert packed_cpu.room_hidden.dtype == torch.float32

    # CriticHead._project passes input directly when dtype already matches target dtype.
    x_fp32 = torch.randn(4, 16, dtype=torch.float32)
    seen_inputs: list[torch.Tensor] = []
    real_policy_linear = critic_mod.policy_linear

    def spy_linear(layer: torch.nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
        seen_inputs.append(inputs)
        return real_policy_linear(layer, inputs)

    with patch.object(critic_mod, "policy_linear", side_effect=spy_linear):
        model.critic._project(model.critic.entity_projection, x_fp32)
    assert len(seen_inputs) == 1 and seen_inputs[0] is x_fp32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 critic hidden path")
def test_cuda_critic_hidden_entities_stay_bf16_without_fp32_roundtrip() -> None:
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1, act_boss_heads=4), critic_move_count=3,
    ).cuda()
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5),
        RecipeRoutes((RecipeAction("use", 0, (RecipeOperand("target", "row", 4),)),)),
        sections=(("combat", 1), ("enemies", 2), ("map_nodes", 3)),
        critic=[(3, 1, 1), (3, 0, 2), (4, 2, 1), (4, 1, 3), (4, 0, 4)],
    )
    step = _self_step(frame, 0)
    private = CriticInputs(
        frame.revision, None, None, None, _moves((1, 0), (1, 2)), _rooms((2, 1, 0), (1, 3, 4)),
    )
    packed = model._prepare_critic_inputs((step,), (private,))
    assert packed.room_hidden is not None
    assert packed.room_hidden.dtype == torch.bfloat16


def test_coalesced_actor_critic_grad_norm_sync_and_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Exact match between coalesced _clip_gradient_groups and sequential _clip_gradients.
    torch.manual_seed(71)
    actor_a = [torch.randn(8, 8) * 3.0, torch.randn(8) * 2.0]
    critic_a = [torch.randn(8, 4) * 5.0, torch.randn(4) * 4.0]
    actor_b = [g.clone() for g in actor_a]
    critic_b = [g.clone() for g in critic_a]

    cpu_sync_calls = 0
    orig_cpu = torch.Tensor.cpu

    def counting_cpu(self: torch.Tensor, *args, **kwargs):
        nonlocal cpu_sync_calls
        cpu_sync_calls += 1
        return orig_cpu(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", counting_cpu)
        (a_norm, a_scale), (c_norm, c_scale) = _clip_gradient_groups(
            ((actor_a, 1.5), (critic_a, 2.0)), False,
        )
    # Single coalesced .cpu() transfer for both Actor and Critic!
    assert cpu_sync_calls == 1

    ref_a_norm, ref_a_scale = _clip_gradients(actor_b, 1.5, False)
    ref_c_norm, ref_c_scale = _clip_gradients(critic_b, 2.0, False)
    assert a_norm == pytest.approx(ref_a_norm, rel=0, abs=0)
    assert a_scale == pytest.approx(ref_a_scale, rel=0, abs=0)
    assert c_norm == pytest.approx(ref_c_norm, rel=0, abs=0)
    assert c_scale == pytest.approx(ref_c_scale, rel=0, abs=0)
    for ga, gb in zip((*actor_a, *critic_a), (*actor_b, *critic_b), strict=True):
        torch.testing.assert_close(ga, gb, rtol=0, atol=0)

    # 2) Non-finite Critic gradient raises RLOOError without clipping Actor in place.
    actor_clean = [torch.tensor([3.0, 4.0])]
    actor_snap = actor_clean[0].clone()
    critic_bad = [torch.tensor([float("nan"), 1.0])]
    with pytest.raises(RLOOError, match="Nonfinite RLOO gradient"):
        _clip_gradient_groups(((actor_clean, 1.0), (critic_bad, 1.0)), False)
    assert torch.equal(actor_clean[0], actor_snap)

    # 3) limit=None and debug=False still coalesces finiteness check in one .cpu() call.
    cpu_sync_calls = 0
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", counting_cpu)
        res_none = _clip_gradient_groups(
            (([torch.tensor([1.0])], None), ([torch.tensor([2.0])], None)), False,
        )
    assert cpu_sync_calls == 1
    assert res_none == [(None, None), (None, None)]

    # 4) Extreme overflow-prone and subnormal gradients retain exact norm and clip scale.
    large = [torch.tensor([3e37, 4e37])]
    tiny = [torch.tensor([3e-40, 4e-40])]
    (lnorm, lscale), (tnorm, tscale) = _clip_gradient_groups(((large, 5.0), (tiny, 2.5e-40)), False)
    assert lnorm == pytest.approx(5e37)
    assert lscale == pytest.approx(5.0 / 5e37)
    assert tnorm == pytest.approx(5e-40, rel=1e-5, abs=0)
    assert tscale == pytest.approx(0.5, rel=1e-5)

    # 5) End-to-end commit_gradient_step syncs actor+critic norm once before optimizer step.
    model = _v3_model(seed=73)
    opt = make_optimizer(model, OptimizerConfig(learning_rate=0.01))
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.5)
    stats = commit_gradient_step(
        model, opt, max_grad_norm=1.0, critic_max_grad_norm=1.0, include_successor=False, debug_validation=False,
    )
    assert stats.actor_gradient_norm is not None and stats.actor_gradient_clip_scale is not None
    assert stats.critic_gradient_norm is not None and stats.critic_gradient_clip_scale is not None
    assert stats.actor_gradient_clip_scale < 1.0 and stats.critic_gradient_clip_scale < 1.0
    assert opt.step_count == 1
