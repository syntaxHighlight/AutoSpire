"""Unit tests for learner performance and coalescing optimizations."""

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
from autospire.recipes import RecipeAction, RecipeOperand, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
from autospire.torch_model import critic as critic_mod
from autospire.torch_model import layers as layers_mod
from autospire.torch_model.layers import (
    PackedReadout,
    StaticMoEBranch,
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
from autospire.training.rloo_update import _clip_gradient_groups, commit_gradient_step
from kernels import v4_ops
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


def _learner_model(seed: int = 31, *, schedule: str = "AB") -> RecipePolicy:
    torch.manual_seed(seed)
    return RecipePolicy(
        8,
        16,
        operations=OPERATIONS,
        roles=ROLES,
        heads=2,
        schedule=schedule,
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig(
            layers="AB", shared_width=16, expert_width=8, characters=("ironclad", "silent"),
        ),
        scene_experts=SceneExpertsConfig(
            layers="AB", expert_width=8, scenes=SCENE_KINDS,
        ),
    )


def _make_learner_group(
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
    step_templates = tuple(_self_step(frame, i, prepared=prepared) for i in (0, 1))

    with torch.no_grad():
        requests = tuple(
            (
                tuple(step_templates[a] for a in ep_actions),
                tuple(range(len(ep_actions))),
                (True,) * len(ep_actions),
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
            assert block.character_experts is not None and block.scene_experts is not None
            block.character_experts.w_out.normal_(std=0.1)
            block.scene_experts.w_out.normal_(std=0.1)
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
    real_add2 = layers_mod.fused_residual_norm_add2

    def spy_add2(*args, **kwargs):
        nonlocal add2_calls
        add2_calls += 1
        return real_add2(*args, **kwargs)

    x = torch.randn(10, 16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    with patch.object(layers_mod, "fused_residual_norm_add2", side_effect=spy_add2):
        actual = stack.packed(
            x, _attend, compute_dtype=torch.bfloat16,
            character_slices=char_slices, scene_slices=scene_slices,
            readout=readout, readout_character_slices=r_char_slices, readout_scene_slices=r_scene_slices,
        )
    # V4 fuses body[-1] -> readout as well, so 3 layers always perform 2 inter-layer add2 transitions.
    assert add2_calls == 2
    assert actual.dtype == torch.float32

    # Build unfused reference output manually using forward_branches.
    tokens_ref = x_ref.float()
    body = (0, 1) if with_readout else (0, 1, 2)
    norm_ref = layers_mod.policy_norm(reference.blocks[0].self_norm, tokens_ref, out_dtype=torch.bfloat16)
    for pos, idx in enumerate(body):
        blk = reference.blocks[idx]
        tokens_ref, base_ref, scene_ref = blk.forward_branches(
            tokens_ref, _attend, norm_ref,
            character_slices=char_slices, scene_slices=scene_slices,
        )
        assert scene_ref is not None
        next_idx = body[pos + 1] if pos + 1 < len(body) else (2 if with_readout else None)
        if next_idx is not None:
            tokens_ref = tokens_ref + (base_ref + scene_ref)
            norm_ref = layers_mod.policy_norm(reference.blocks[next_idx].self_norm, tokens_ref, out_dtype=torch.bfloat16)
        else:
            tokens_ref = tokens_ref.float() + (base_ref + scene_ref)
    if readout is not None:
        tokens_ref, base_ref, scene_ref = reference.blocks[2].forward_branches(
            tokens_ref, readout, norm_ref,
            character_slices=r_char_slices, scene_slices=r_scene_slices,
        )
        assert scene_ref is not None
        tokens_ref = tokens_ref.float() + (base_ref + scene_ref)
    expected = layers_mod.policy_norm(reference.final_norm, tokens_ref.float())

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cot = torch.randn_like(actual)
    actual.backward(cot)
    expected.backward(cot)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    for (name, p), ref_p in zip(stack.named_parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=0, atol=0, msg=name)


def test_ppo_multi_epoch_reuses_advantages_scales_reports_and_cleans_up_caches() -> None:
    model_cached = _learner_model(seed=43)
    opt_cached = make_optimizer(model_cached, OptimizerConfig(learning_rate=0.05))
    group_cached = _make_learner_group(model_cached, (0.9, 0.1), actions=((0, 1), (1, 0)), in_combat=(True, False))

    model_uncached = _learner_model(seed=43)
    opt_uncached = make_optimizer(model_uncached, OptimizerConfig(learning_rate=0.05))
    group_uncached = _make_learner_group(model_uncached, (0.9, 0.1), actions=((0, 1), (1, 0)), in_combat=(True, False))

    options = RLOOOptions(
        ppo_epochs=2, ppo_clip_eps=0.2, target_kl=None,
        behavior_log_probability_tolerance=1e-5,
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

    real_build_adv = rloo.build_policy_advantage_arrays
    real_compute_scales = rloo.compute_policy_scales
    real_build_pol = rloo_update._build_policy_report_host
    real_build_crit = rloo_credit._build_critic_report_host
    real_pol_to_dev = rloo_update.to_device
    real_crit_to_dev = rloo_credit.to_device
    real_zero = opt_cached.zero_grad
    real_compute_credit = rloo._compute_round_credit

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

    def spy_credit(*a, **kw):
        credit = real_compute_credit(*a, **kw)
        captured_credits.append(credit)
        return credit

    with (
        patch.object(rloo, "build_policy_advantage_arrays", side_effect=count_adv),
        patch.object(rloo, "compute_policy_scales", side_effect=count_scales),
        patch.object(rloo_update, "_build_policy_report_host", side_effect=count_pol),
        patch.object(rloo_credit, "_build_critic_report_host", side_effect=count_crit),
        patch.object(rloo_update, "to_device", side_effect=count_pol_dev),
        patch.object(rloo_credit, "to_device", side_effect=count_crit_dev),
        patch.object(opt_cached, "zero_grad", side_effect=count_zero),
        patch.object(rloo, "_compute_round_credit", side_effect=spy_credit),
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
    # Single-slab joint microbatch merges policy and critic reports into pack_slab: zero separate to_device calls!
    assert counts["policy_to_device"] == 0
    assert counts["critic_to_device"] == 0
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
        kw["prepared_policy_report"] = None
        kw["uploaded"] = None
        return real_batch_report(*a, **kw)

    def uncached_critic_report(*a, **kw):
        kw["batch_index"] = None
        kw["prepared_report"] = None
        kw["uploaded"] = None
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
    model = _learner_model(seed=59)
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("context", 1), ("combat", 1), ("enemies", 2)),
    )
    prepared_dec = model.prepare_decision(frame, character="ironclad")
    step = _self_step(frame, 0, prepared=prepared_dec)
    private = (CriticInputs(frame.revision, _draw((2, 5), (0, 1)), _encounters(6), None, None, None),)
    requests = (((step,), (0,), (True,)),)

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
            batch.actions.action_scene_kinds,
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
    model = _learner_model(seed=61, schedule="AB")
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("context", 1), ("combat", 1), ("enemies", 2)),
    )
    prepared_dec = model.prepare_decision(frame, character="ironclad")
    step = _self_step(frame, 0, prepared=prepared_dec)
    private = (CriticInputs(frame.revision, _draw((2, 5), (0, 1)), _encounters(6), None, None, None),)
    target = torch.tensor([[1.0, 0.5, 0.25, 0.0]])

    def run_grads(include_policy: bool, include_critic: bool, scale: float) -> tuple[dict[str, torch.Tensor], int]:
        model.zero_grad()
        final_norm_calls = 0
        real_action_norm = layers_mod.policy_norm

        def counting_norm(
            layer: torch.nn.RMSNorm, inputs: torch.Tensor, *, out_dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            nonlocal final_norm_calls
            if layer is model.scene.final_norm:
                final_norm_calls += 1
            return real_action_norm(layer, inputs, out_dtype=out_dtype)

        with (
            patch("autospire.torch_model.action_head.policy_norm", side_effect=counting_norm),
            patch("autospire.torch_model.critic.policy_norm", side_effect=counting_norm),
        ):
            req = (((step,), (0,), (include_policy,)),)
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
        # Joint forward deduplicates scene.final_norm to a single call!
        assert joint_norm_calls == 1
        for key, c_ref in critic_only.items():
            if key.startswith("critic."):
                torch.testing.assert_close(joint[key], c_ref, rtol=1e-5, atol=1e-7, msg=key)
            else:
                a_ref = actor_only.get(key, torch.zeros_like(c_ref))
                torch.testing.assert_close(joint[key], a_ref + c_ref * scale, rtol=1e-5, atol=1e-7, msg=key)


def test_critic_hidden_dtype_path_skips_redundant_cast() -> None:
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1), critic_move_count=3,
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
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1), critic_move_count=3,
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
    # 1) Exact match between coalesced _clip_gradient_groups and sequential per-group calls.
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

    ref_a_norm, ref_a_scale = _clip_gradient_groups(((actor_b, 1.5),), False)[0]
    ref_c_norm, ref_c_scale = _clip_gradient_groups(((critic_b, 2.0),), False)[0]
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
    model = _learner_model(seed=73)
    opt = make_optimizer(model, OptimizerConfig(learning_rate=0.01))
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.5)
    stats = commit_gradient_step(
        model, opt, max_grad_norm=1.0, critic_max_grad_norm=1.0, debug_validation=False,
    )
    assert stats.actor_gradient_norm is not None and stats.actor_gradient_clip_scale is not None
    assert stats.critic_gradient_norm is not None and stats.critic_gradient_clip_scale is not None
    assert stats.actor_gradient_clip_scale < 1.0 and stats.critic_gradient_clip_scale < 1.0
    assert opt.step_count == 1


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_8layer_layout(
    *,
    include_absent: bool = False,
    tail_pad: int = 0,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[str, int, int], ...],
    tuple[tuple[str, int, int], ...],
    int,
]:
    chars = ("ironclad", "silent", "defect", "watcher", "char4", "char5")
    scenes = ("combat", "map", "shop", "event")
    active_chars = chars[:-1] if include_absent else chars
    active_scenes = scenes[:-1] if include_absent else scenes
    char_slices: list[tuple[str, int, int]] = []
    scene_slices: list[tuple[str, int, int]] = []
    pos = 0
    for ci, cname in enumerate(active_chars):
        c_start = pos
        for si, sname in enumerate(active_scenes):
            seg_len = 2 + ((ci * 3 + si) % 4)
            scene_slices.append((sname, pos, pos + seg_len))
            pos += seg_len
        char_slices.append((cname, c_start, pos))
    return chars, scenes, tuple(char_slices), tuple(scene_slices), pos + tail_pad


@pytest.mark.parametrize("tail_pad", [0, 5])
def test_static_moe_branch_grouped_fwd_bwd_parity_tail_padding_and_absent_experts(
    tail_pad: int,
) -> None:
    torch.manual_seed(20261231)
    width, hidden = 16, 12
    names = ("e0", "e1", "e2", "e3", "e4")
    branch = StaticMoEBranch(len(names), width, hidden, names=names)
    with torch.no_grad():
        branch.w_out.normal_(std=0.1)
    ref_branch = deepcopy(branch)

    active_end = 17
    total_rows = active_end + tail_pad
    # e1 has 0 rows (empty middle segment), e4 is absent at tail.
    slices = (("e0", 0, 5), ("e2", 5, 11), ("e3", 11, 17))
    starts = branch.canonical_starts(slices, total_rows)
    assert starts == (0, 5, 5, 11, 17, 17)

    x = torch.randn((total_rows, width), dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    out = branch.forward_grouped(x, starts)

    parts: list[torch.Tensor] = []
    w_in_ref, w_out_ref = ref_branch.compute_weights(torch.bfloat16)
    for i in range(len(names)):
        s, e = starts[i], starts[i + 1]
        if e > s:
            pre = torch.nn.functional.linear(x_ref[s:e], w_in_ref[i])
            act = v4_ops.liger_swiglu(pre)
            parts.append(torch.nn.functional.linear(act, w_out_ref[i]))
    if tail_pad:
        parts.append(torch.zeros((tail_pad, width), dtype=torch.bfloat16))
    out_ref = torch.cat(parts, dim=0)

    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    if tail_pad:
        assert torch.count_nonzero(out[active_end:]) == 0

    cot = torch.randn_like(out)
    out.backward(cot)
    out_ref.backward(cot)

    assert x.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    if tail_pad:
        assert torch.count_nonzero(x.grad[active_end:]) == 0
    assert branch.w_in.grad is not None and ref_branch.w_in.grad is not None
    assert branch.w_out.grad is not None and ref_branch.w_out.grad is not None
    torch.testing.assert_close(branch.w_in.grad, ref_branch.w_in.grad, rtol=0, atol=0)
    torch.testing.assert_close(branch.w_out.grad, ref_branch.w_out.grad, rtol=0, atol=0)
    # Empty/absent experts (e1, e4) receive exact zero gradient.
    assert torch.count_nonzero(branch.w_in.grad[1]) == 0
    assert torch.count_nonzero(branch.w_out.grad[1]) == 0
    assert torch.count_nonzero(branch.w_in.grad[4]) == 0
    assert torch.count_nonzero(branch.w_out.grad[4]) == 0

    # Non-canonical or non-contiguous routing must Fail-Fast!
    with pytest.raises(ValueError, match="canonical expert order"):
        branch.canonical_starts((("e2", 0, 5), ("e0", 5, 10)), 10)
    with pytest.raises(ValueError, match="contiguous prefix"):
        branch.canonical_starts((("e0", 1, 5), ("e2", 5, 10)), 10)
    with pytest.raises(ValueError, match="Unknown expert"):
        branch.canonical_starts((("unknown", 0, 5),), 5)


@_CUDA
@pytest.mark.parametrize("tail_pad", [0, 17])
def test_cuda_static_moe_branch_grouped_matches_eager_fwd_and_bwd(tail_pad: int) -> None:
    torch.manual_seed(20261231)
    width, hidden = 128, 192
    names = ("e0", "e1", "e2", "e3", "e4")
    branch = StaticMoEBranch(len(names), width, hidden, names=names).cuda()
    with torch.no_grad():
        branch.w_out.normal_(std=0.05)
    ref_branch = deepcopy(branch)

    starts = (0, 61, 137, 259, 403, 403)
    active_end = starts[-1]
    total_rows = active_end + tail_pad

    x = torch.randn((total_rows, width), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    out = branch.forward_grouped(x, starts)
    w_in_ref, w_out_ref = ref_branch.compute_weights(torch.bfloat16)
    parts = [
        torch.nn.functional.linear(
            v4_ops.liger_swiglu(torch.nn.functional.linear(x_ref[starts[i]:starts[i + 1]], w_in_ref[i])),
            w_out_ref[i],
        )
        for i in range(4)
    ]
    if tail_pad:
        parts.append(torch.zeros((tail_pad, width), device="cuda", dtype=torch.bfloat16))
    out_ref = torch.cat(parts, dim=0)

    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    if tail_pad:
        assert torch.count_nonzero(out[active_end:]) == 0

    cot = torch.randn_like(out)
    out.backward(cot)
    out_ref.backward(cot)
    assert x.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    assert branch.w_in.grad is not None and ref_branch.w_in.grad is not None
    assert branch.w_out.grad is not None and ref_branch.w_out.grad is not None
    torch.testing.assert_close(branch.w_in.grad, ref_branch.w_in.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(branch.w_out.grad, ref_branch.w_out.grad, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(branch.w_in.grad[4]) == 0
    assert torch.count_nonzero(branch.w_out.grad[4]) == 0


@pytest.mark.parametrize("use_training", [True, False])
@pytest.mark.parametrize("with_readout", [False, True])
@pytest.mark.parametrize("tail_pad", [0, 4])
@pytest.mark.parametrize("include_absent", [False, True])
def test_scene_perm_plan_and_v4_8layer_transformer_stack_packed_parity(
    use_training: bool,
    with_readout: bool,
    tail_pad: int,
    include_absent: bool,
) -> None:
    chars, scenes, char_slices, scene_slices, total_rows = _make_8layer_layout(
        include_absent=include_absent, tail_pad=tail_pad,
    )
    scene_to_idx = {name: i for i, name in enumerate(scenes)}

    # 1) Verify _ScenePermPlan directly on contiguous-unique and 24-segment layouts.
    uniq_plan = layers_mod._build_scene_perm_plan(
        (("combat", 0, 5), ("map", 5, 11)), 13, torch.device("cpu"),
        expert_names=scenes, name_to_index=scene_to_idx,
    )
    assert uniq_plan.perm is None and uniq_plan.inv is None and uniq_plan.inv_active is None
    assert uniq_plan.canonical_starts == (0, 5, 11, 11, 11) and uniq_plan.active_rows == 11

    active_rows = total_rows - tail_pad
    if not include_absent:
        assert len(char_slices) == 6 and len(scene_slices) == 24
    multi_plan = layers_mod._build_scene_perm_plan(
        scene_slices, total_rows, torch.device("cpu"),
        expert_names=scenes, name_to_index=scene_to_idx,
    )
    assert multi_plan.perm is not None and multi_plan.inv is not None and multi_plan.inv_active is not None
    assert multi_plan.perm.dtype == torch.int64 and multi_plan.perm.shape == (active_rows,)
    assert multi_plan.inv.dtype == torch.int32 and multi_plan.inv.shape == (total_rows,)
    assert multi_plan.inv_active.dtype == torch.int64 and multi_plan.inv_active.shape == (active_rows,)
    # Bijection on 0..active_rows-1 and -1 sentinel on tail padding.
    assert torch.equal(multi_plan.perm[multi_plan.inv_active], torch.arange(active_rows))
    if tail_pad:
        assert torch.all(multi_plan.inv[active_rows:] == -1)

    # 2) End-to-end 8-layer V4 TransformerStack.packed parity (6 char experts + 4 scene experts + 24 segments).
    torch.manual_seed(20261231)
    stack = TransformerStack(
        16, 2, 8, 32,
        expert_layers=tuple(range(8)), shared_hidden=12, expert_hidden=6, characters=chars,
        scene_expert_layers=tuple(range(8)), scene_expert_hidden=8, scenes=scenes,
    )
    with torch.no_grad():
        for block in stack.blocks:
            assert block.character_experts is not None and block.scene_experts is not None
            block.character_experts.w_out.normal_(std=0.1)
            block.scene_experts.w_out.normal_(std=0.1)
    reference = deepcopy(stack)
    if use_training:
        refresh_training_weights(stack)
        refresh_training_weights(reference)

    readout = (
        PackedReadout(torch.tensor([0, 3, active_rows - 1]), lambda q, k, v: q + k.mean(0) + v.mean(0))
        if with_readout else None
    )
    r_char_slices = ((char_slices[0][0], 0, 2), (char_slices[-1][0], 2, 3)) if with_readout else None
    r_scene_slices = ((scene_slices[0][0], 0, 1), (scene_slices[-1][0], 1, 3)) if with_readout else None

    x = torch.randn((total_rows, 16), requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Manual unpermuted layer-by-layer reference using forward_branches.
    tokens_ref = x_ref.float()
    body = tuple(range(7)) if with_readout else tuple(range(8))
    norm_ref = layers_mod.policy_norm(reference.blocks[0].self_norm, tokens_ref, out_dtype=torch.bfloat16)
    ref_scene_plan = layers_mod._build_scene_perm_plan(
        scene_slices, total_rows, x_ref.device,
        expert_names=scenes, name_to_index=scene_to_idx,
    )
    for pos, idx in enumerate(body):
        blk = reference.blocks[idx]
        tokens_ref, base_ref, scene_ref = blk.forward_branches(
            tokens_ref, _attend, norm_ref,
            character_slices=char_slices, scene_slices=scene_slices,
            scene_perm_plan=ref_scene_plan, keep_scene_permuted=False,
        )
        assert scene_ref is not None
        next_idx = body[pos + 1] if pos + 1 < len(body) else (7 if with_readout else None)
        if next_idx is not None:
            tokens_ref = tokens_ref + (base_ref + scene_ref)
            norm_ref = layers_mod.policy_norm(reference.blocks[next_idx].self_norm, tokens_ref, out_dtype=torch.bfloat16)
        else:
            tokens_ref = tokens_ref.float() + (base_ref + scene_ref)
    if readout is not None:
        tokens_ref, base_ref, scene_ref = reference.blocks[7].forward_branches(
            tokens_ref, readout, norm_ref,
            character_slices=r_char_slices, scene_slices=r_scene_slices,
        )
        assert scene_ref is not None
        tokens_ref = tokens_ref.float() + (base_ref + scene_ref)
    expected = layers_mod.policy_norm(reference.final_norm, tokens_ref.float())

    plan_calls = 0
    moe_calls = 0
    add2_invs: list[torch.Tensor | None] = []
    real_build_plan = layers_mod._build_scene_perm_plan
    real_moe = layers_mod.grouped_moe_ffn
    real_add2 = layers_mod.fused_residual_norm_add2

    def spy_plan(*args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        return real_build_plan(*args, **kwargs)

    def spy_moe(*args, **kwargs):
        nonlocal moe_calls
        moe_calls += 1
        return real_moe(*args, **kwargs)

    def spy_add2(*args, **kwargs):
        add2_invs.append(kwargs.get("branch2_inv"))
        return real_add2(*args, **kwargs)

    with (
        patch.object(layers_mod, "_build_scene_perm_plan", side_effect=spy_plan),
        patch.object(layers_mod, "grouped_moe_ffn", side_effect=spy_moe),
        patch.object(layers_mod, "fused_residual_norm_add2", side_effect=spy_add2),
    ):
        actual = stack.packed(
            x, _attend, compute_dtype=torch.bfloat16,
            character_slices=char_slices, scene_slices=scene_slices,
            readout=readout, readout_character_slices=r_char_slices, readout_scene_slices=r_scene_slices,
        )

    # 1 plan for body + 1 plan for readout when with_readout=True.
    assert plan_calls == (2 if with_readout else 1)
    # All 8 layers (including readout!) route both char & scene through grouped_moe_ffn.
    assert moe_calls == 16
    # All 7 inter-layer transitions (including body[-1] -> readout) use fused_residual_norm_add2 with inv!
    assert len(add2_invs) == 7
    assert all(inv is not None and inv.dtype == torch.int32 and inv.shape == (total_rows,) for inv in add2_invs)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    cot = torch.randn_like(actual)
    actual.backward(cot)
    expected.backward(cot)
    assert x.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    for (name, p), ref_p in zip(stack.named_parameters(), reference.parameters(), strict=True):
        assert p.grad is not None and ref_p.grad is not None
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=1e-4, atol=1e-4, msg=name)
    if include_absent:
        assert stack.blocks[0].character_experts is not None
        assert stack.blocks[0].scene_experts is not None
        assert stack.blocks[0].character_experts.w_in.grad is not None
        assert stack.blocks[0].scene_experts.w_in.grad is not None
        assert torch.count_nonzero(stack.blocks[0].character_experts.w_in.grad[5]) == 0
        assert torch.count_nonzero(stack.blocks[0].scene_experts.w_in.grad[3]) == 0


@_CUDA
@pytest.mark.parametrize("use_training", [True, False])
@pytest.mark.parametrize("tail_pad", [0, 11])
def test_cuda_v4_8layer_transformer_stack_packed_fwd_and_bwd_parity(
    use_training: bool, tail_pad: int,
) -> None:
    torch.manual_seed(20261231)
    chars, scenes, char_slices, scene_slices, total_rows = _make_8layer_layout(
        include_absent=False, tail_pad=tail_pad,
    )
    assert len(char_slices) == 6 and len(scene_slices) == 24

    stack = TransformerStack(
        64, 4, 8, 128,
        expert_layers=tuple(range(8)), shared_hidden=64, expert_hidden=32, characters=chars,
        scene_expert_layers=tuple(range(8)), scene_expert_hidden=32, scenes=scenes,
    ).cuda()
    with torch.no_grad():
        for block in stack.blocks:
            assert block.character_experts is not None and block.scene_experts is not None
            block.character_experts.w_out.normal_(std=0.05)
            block.scene_experts.w_out.normal_(std=0.05)
    reference = deepcopy(stack)
    if use_training:
        refresh_training_weights(stack)
        refresh_training_weights(reference)

    x = torch.randn((total_rows, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Reference uses eager per-expert torch.mm loop to compare F.grouped_mm vs eager loop parity.
    def _eager_moe_ffn(
        x_in: torch.Tensor,
        w_in_t: torch.Tensor,
        w_out_t: torch.Tensor,
        starts: tuple[int, ...],
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del offs
        active = starts[-1]
        if active == 0:
            return torch.zeros_like(x_in)
        chunks = [
            torch.mm(layers_mod.liger_swiglu(torch.mm(x_in[s:e], w_in_t[i])), w_out_t[i])
            for i, (s, e) in enumerate(zip(starts[:-1], starts[1:], strict=True))
            if s != e
        ]
        y_act = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        return y_act if active == x_in.shape[0] else torch.nn.functional.pad(y_act, (0, 0, 0, x_in.shape[0] - active))

    with patch.object(layers_mod, "grouped_moe_ffn", side_effect=_eager_moe_ffn):
        expected = reference.packed(
            x_ref, _attend, compute_dtype=torch.bfloat16,
            character_slices=char_slices, scene_slices=scene_slices,
        )

    plan_calls = 0
    add2_invs: list[torch.Tensor | None] = []
    real_build_plan = layers_mod._build_scene_perm_plan
    real_add2 = layers_mod.fused_residual_norm_add2

    def spy_plan(*args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        return real_build_plan(*args, **kwargs)

    def spy_add2(*args, **kwargs):
        add2_invs.append(kwargs.get("branch2_inv"))
        return real_add2(*args, **kwargs)

    with (
        patch.object(layers_mod, "_build_scene_perm_plan", side_effect=spy_plan),
        patch.object(layers_mod, "fused_residual_norm_add2", side_effect=spy_add2),
    ):
        actual = stack.packed(
            x, _attend, compute_dtype=torch.bfloat16,
            character_slices=char_slices, scene_slices=scene_slices,
        )

    assert plan_calls == 1
    assert len(add2_invs) == 7
    assert all(inv is not None and inv.is_cuda and inv.dtype == torch.int32 for inv in add2_invs)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    cot = torch.randn_like(actual)
    actual.backward(cot)
    expected.backward(cot)
    assert x.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    for (name, p), ref_p in zip(stack.named_parameters(), reference.parameters(), strict=True):
        assert p.grad is not None and ref_p.grad is not None
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=2e-2, atol=2e-2, msg=name)


def test_v4_refresh_training_weights_covers_all_peripheral_frozen_linears_and_embedding_fp32_direct() -> None:
    from autospire.torch_model.frozen_weights import FrozenLinear
    from autospire.torch_model.layers import clear_training_weights

    model = RecipePolicy(
        8,
        16,
        operations=OPERATIONS,
        roles=ROLES,
        heads=2,
        schedule="AB",
        compute_dtype=torch.bfloat16,
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig(
            layers="AB", shared_width=16, expert_width=8, characters=("ironclad", "silent"),
        ),
        scene_experts=SceneExpertsConfig(
            layers="AB", expert_width=8, scenes=SCENE_KINDS,
        ),
    )
    # 1) refresh_training_weights caches EVERY FrozenLinear (including peripheral encoders/heads) & StaticMoEBranch.
    refresh_training_weights(model)
    frozen_linears = [m for m in model.modules() if isinstance(m, FrozenLinear)]
    moe_branches = [m for m in model.modules() if isinstance(m, StaticMoEBranch)]
    assert len(frozen_linears) > 0 and len(moe_branches) > 0
    assert all(m.training_cached and m.frozen_weight is not None and m.frozen_weight.dtype == torch.bfloat16 for m in frozen_linears)
    assert all(m.training_cached and m.frozen_w_in is not None and m.frozen_w_in.dtype == torch.bfloat16 for m in moe_branches)
    # Specifically verify peripheral modules: entities, scene_encoder, action_head, critic.
    assert model.entities.entity_ffn_in.training_cached
    assert model.scene_encoder.cold_pool_kv.training_cached
    assert model.action_head.scorer_in.training_cached
    assert model.action_head.scene_film.training_cached
    assert model.critic.entity_projection.training_cached

    # clear_training_weights clears all of them cleanly.
    clear_training_weights(model, release=False)
    assert all(not m.training_cached for m in frozen_linears)
    assert all(not m.training_cached for m in moe_branches)

    # 2) EntityRecipeEncoder._cuda_embedding_weight returns FP32 master directly during grad or non-frozen no_grad,
    #    and only returns BF16 buffer when frozen cache is active under no_grad.
    enc = model.entities
    assert enc._cuda_embedding_weight() is enc.embedding.weight
    with torch.no_grad():
        assert enc._cuda_embedding_weight() is enc.embedding.weight
    enc.publish_compute_weights()
    assert enc._cuda_embedding_weight() is enc.embedding.weight  # grad enabled -> direct FP32!
    with torch.no_grad():
        buf = enc._cuda_embedding_weight()
        assert buf is enc._embedding_buf.tensor and buf.dtype == enc.compute_dtype
    enc.clear_compute_weights(release=True)


def test_v4_cuda_training_fail_fast_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model import critic as critic_mod_inner
    from autospire.torch_model import recipe_policy as rp_mod

    # 1) TransformerStack.packed rejects non-BF16 or disabled Triton kernels during CUDA training.
    stack = TransformerStack(16, 2, 1, 32)
    x = torch.randn(4, 16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    with pytest.raises(RuntimeError, match="bfloat16"):
        stack.packed(x, _attend, compute_dtype=torch.float32)
    with patch.object(layers_mod, "use_scene_kernels", return_value=False), pytest.raises(RuntimeError, match="Triton"):
        stack.packed(x, _attend, compute_dtype=torch.bfloat16)

    # 2) RecipePolicy.training_batch_losses rejects missing Pinned Slab / non-BF16 / disabled Triton on CUDA.
    monkeypatch.undo()
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        compute_dtype=torch.float32, critic=CriticConfig(layers=1),
    )
    frame = _decode(
        _rows(1, 2),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
    )
    step = _self_step(frame, 0)
    requests = (((step,), (0,), (True,)),)
    prepared = replace(model.prepare_training_batch(requests), transfer=None)

    with (
        patch.object(RecipePolicy, "device", new_callable=lambda: property(lambda self: torch.device("cuda", 0))),
        pytest.raises(RuntimeError, match="bfloat16"),
    ):
        model.training_batch_losses(requests, prepared=prepared)

    model_bf16 = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1),
    )
    prepared_bf16 = replace(model_bf16.prepare_training_batch(requests), transfer=None)
    with (
        patch.object(RecipePolicy, "device", new_callable=lambda: property(lambda self: torch.device("cuda", 0))),
        patch.object(rp_mod, "use_scene_kernels", return_value=False),
        pytest.raises(RuntimeError, match="Triton"),
    ):
        model_bf16.training_batch_losses(requests, prepared=prepared_bf16)
    with (
        patch.object(RecipePolicy, "device", new_callable=lambda: property(lambda self: torch.device("cuda", 0))),
        patch.object(rp_mod, "use_scene_kernels", return_value=True),
        pytest.raises(RuntimeError, match="Pinned Slab"),
    ):
        model_bf16.training_batch_losses(requests, prepared=prepared_bf16)

    # 3) bind_critic_inputs rejects missing Pinned Slab during CUDA training.
    private = (CriticInputs(frame.revision, None, None, None, None, None),)
    prepared_with_critic = model_bf16.prepare_training_batch(requests, critic_inputs=private)
    assert prepared_with_critic.critic is not None
    critic_plan_unbound = replace(prepared_with_critic.critic, transfer=None)
    with pytest.raises(RuntimeError, match="Pinned Slab"):
        critic_mod_inner.bind_critic_inputs(
            critic_plan_unbound,
            torch.zeros(4, 16),
            device=torch.device("cuda", 0),
            final_norm=model_bf16.scene.final_norm,
            entities=model_bf16.entities,
        )
