"""Precision boundaries across online history, replay, the EMA teacher and the value head."""

from copy import deepcopy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from autospire.config import CriticConfig
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRelation, RecipeRoutes, RecipeRows
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.critic import hl_gauss_cross_entropy
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from kernels.torch_affine_scan import affine_scan_with_carry
from kernels.torch_device import ColumnTransfer, cuda_graph_capture

pytestmark = pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])


@pytest.mark.parametrize("final_only", [False, True])
def test_bf16_scan_keeps_unrounded_carry_and_adjoint(device: str, final_only: bool) -> None:
    torch.manual_seed(84)
    # Interleaved gate and candidate with a partial final tile. The first lane
    # loses almost all its signal if a step rounds the carry back to BF16.
    pairs = torch.randn((2, 17, 2 * 137), device=device, dtype=torch.bfloat16)
    pairs[:, :, 0] = -10
    pairs[:, :, 137] = 0.5
    initial = torch.randn((2, 137), device=device)
    initial[:, 0] = 1.001
    pairs.requires_grad_()
    initial.requires_grad_()
    actual, carry = affine_scan_with_carry(*pairs.chunk(2, dim=-1), initial)

    gate, candidate = pairs.float().chunk(2, dim=-1)
    state = initial
    trajectory = []
    for g, c in zip(gate.unbind(1), candidate.unbind(1), strict=True):
        positive = torch.where(c >= 0, c + 0.5, c.sigmoid())
        state = (-g).sigmoid() * state + g.sigmoid() * positive
        trajectory.append(state)
    expected = torch.stack(trajectory, dim=1).bfloat16()
    assert actual.dtype == torch.bfloat16 and carry.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(carry, state, atol=1e-5, rtol=1e-5)
    assert (carry[:, 0] > 1.0009).all()
    probe = torch.randn_like(actual)
    last = torch.randn_like(carry)

    def gradients(sequence: torch.Tensor, final: torch.Tensor) -> tuple[torch.Tensor, ...]:
        loss = (final * last).sum()
        if not final_only:
            loss = loss + (sequence.float() * probe.float()).sum()
        return torch.autograd.grad(loss, (pairs, initial))

    projected_grad, state_grad = gradients(actual, carry)
    expected_projected, expected_state = gradients(expected, state)
    assert projected_grad.dtype == torch.bfloat16 and state_grad.dtype == torch.float32
    torch.testing.assert_close(projected_grad, expected_projected, atol=1e-5, rtol=0.008)
    torch.testing.assert_close(state_grad, expected_state, atol=1e-5, rtol=1e-5)


def test_gate_gradient_uses_fp32_carry_when_bf16_hidden_equals_next_candidate(device: str) -> None:
    gate = torch.zeros(1, 2, 1, device=device, dtype=torch.bfloat16, requires_grad=True)
    values = torch.tensor([[[1.5078125], [0.5]]], device=device, dtype=torch.bfloat16)
    sequence, _ = affine_scan_with_carry(gate, values, torch.zeros(1, 1, device=device))
    assert sequence[0, 0, 0] == 1.
    gradient, = torch.autograd.grad(sequence[0, 1, 0], gate)
    assert gradient[0, 1, 0] == -0.0009765625


def test_projected_heads_match_online_and_keep_fp32_outputs_and_gradients(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(942)
    model = RecipePolicy(
        32, 32, operations=("wait", "play"), roles=("source",), relation_kinds=("linked",),
        heads=4, schedule="AB | C", embedding_width=24, embedding_precision="float32",
        compute_dtype=torch.bfloat16, history_width=16, history_slots=2, history_layers=2,
        critic=CriticConfig(layers=2, readout_layers=2, readout_hidden_width=48, bins=11),
    ).to(device)
    routes = RecipeRoutes((RecipeAction("wait", 0, ()), RecipeAction("play", 1, (RecipeOperand("source", "row", 1),))))

    def frame(i: int) -> DecisionRecipes:
        rows = RecipeRows(3, np.arange(4, dtype=np.uint32), np.array([0, i + 1, 7], np.uint32), None)
        return DecisionRecipes(str(i), rows, (), (RecipeRelation(0, 1, "linked", 1),), routes)

    frames = [frame(i) for i in range(4)]
    steps = tuple(
        RecipeStep(before, 1, RecipeTargets((1,), after.entities, (1,)), after=after)
        for before, after in zip(frames[:-1], frames[1:], strict=True)
    )
    private = tuple(
        CriticInputs(f.revision, CriticDrawOrder(np.array([2], np.uint32), np.array([1], np.uint32)), None, None, None, None)
        for f in frames[:-1]
    )
    model.scene_ema_parameters()
    recorded = []
    cache = None
    with model.frozen_weights():
        for step, current in zip(steps, frames[:-1], strict=True):
            decision, = model.decisions((model.prepare_decision(current),), (cache,))
            recorded.append(decision.root_log_probs[1])
            cache, = model.advance_histories((cache,), ((step,),))
            assert cache is not None and all(s.dtype == torch.float32 for s in cache.recurrent)

    # Inspect actual matmul inputs. All linear calls except the two final logit
    # projections should use BF16 on CUDA, including detached teacher calls.
    calls = []
    linear = F.linear

    def observe(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        calls.append((weight.shape[0], weight.dtype, inputs.dtype, torch.is_grad_enabled()))
        return linear(inputs, weight, bias)

    monkeypatch.setattr(F, "linear", observe)
    history, = model.training_history_readouts(((steps, 2),))
    assert history.dtype == (torch.bfloat16 if device == "cuda" else torch.float32)
    outputs = model.training_batch_losses(
        ((steps, (0, 1, 2), (True, True, True), True),), readout_rows=[history], critic_inputs=private,
    )
    assert outputs.critic_logits is not None
    assert all(column.dtype == torch.float32 for column in outputs)
    assert (outputs.log_probs - torch.stack(recorded)).abs().max() < 0.005
    if device == "cuda":
        assert any(not grad for _, _, _, grad in calls)
        for rows, weight_dtype, input_dtype, _ in calls:
            expected = torch.float32 if rows in (1, model.critic.bins) else torch.bfloat16
            assert weight_dtype == input_dtype == expected

    value_loss = hl_gauss_cross_entropy(outputs.critic_logits, torch.tensor([0.1, 0.5, 0.9], device=device))
    assert value_loss.dtype == torch.float32
    (value_loss.sum() + outputs.differences.sum() - outputs.log_probs.sum()).backward()
    weights = dict(model.named_parameters())
    assert all(p.dtype == torch.float32 for p in weights.values())
    for name in (
        "entities.projection", "scene_encoder.relation_source", "critic.entity_projection", "critic.definition_projection",
        "critic.readout_hidden.2", "critic.readout", "history.mingru.layers.0", "history.pooling_attention.key_proj",
        "history.readout", "action_scorer_in", "action_scorer_out", "successor_out",
    ):
        grad = weights[f"{name}.weight"].grad
        assert grad is not None and grad.dtype == torch.float32 and torch.isfinite(grad).all() and grad.any(), name


@torch.no_grad()
def test_scene_snapshot_refresh_preserves_graph_addresses_and_training_gradients(device: str) -> None:
    torch.manual_seed(268)
    learner = RecipePolicy(
        8, 32, operations=("wait",), roles=(), relation_kinds=("linked",), heads=4, compute_dtype=torch.bfloat16,
    ).to(device)
    actor = deepcopy(learner)
    actor.enable_frozen_cache()
    original = learner.scene_ema_parameters()
    teacher = learner._scene_teacher
    assert teacher is not None
    layout = SceneEncoding(
        4, None, None, ((RecipeRelation(0, 3, "intent", 1),),), (RecipeRelation(0, 1, "linked", 1),),
        map_edges=((1, 2),), map_hops=2,
    )
    plan = actor.scene_encoder.prepare([layout])
    columns = ColumnTransfer((plan.indices,), (plan.weights,)).bind(actor.device) if device == "cuda" else None
    inputs = torch.randn(4, 32, device=device, dtype=torch.bfloat16)

    def snapshot_pointers() -> list[int]:
        copies = []
        for layer in (
            *actor.scene_encoder.projections, *teacher.scene_encoder.projections, *actor.critic.projections, actor.history_before,
            actor.history_after, actor.action_scorer_in, *actor.history.mingru.layers, actor.history.readout,
        ):
            assert layer.weight.dtype == torch.float32
            if device == "cuda":
                assert layer.frozen_weight is not None and layer.frozen_weight.dtype == torch.bfloat16
                assert torch.equal(layer.frozen_weight, layer.weight.bfloat16())
                copies.append(layer.frozen_weight.data_ptr())
        torch.testing.assert_close(actor.projected_removed(), learner.projected_removed())
        if device == "cuda":
            copies.append(actor.projected_removed().data_ptr())
        return copies

    pointers = snapshot_pointers()
    initial = actor.scene_encoder.encode_prepared(plan, inputs, columns)[0]
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actor.scene_encoder.encode_prepared(plan, inputs, columns)
        torch.cuda.current_stream().wait_stream(stream)
        with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
            actual = actor.scene_encoder.encode_prepared(plan, inputs, columns)[0]

    for layer in learner.scene_encoder.projections:
        layer.weight.neg_()
    learner.removed.neg_()
    learner.refresh_training_weights()
    install_actor_weights(actor, learner)
    learner.advance_scene_ema(0.)
    assert snapshot_pointers() == pointers
    if device == "cuda":
        graph.replay()
    else:
        actual = actor.scene_encoder.encode_prepared(plan, inputs, columns)[0]
    expected = learner.scene_encoder.encode_prepared(plan, inputs, columns)[0]
    assert not torch.equal(expected, initial)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(teacher.scene_encoder.encode_prepared(plan, inputs, columns)[0], expected)
    learner.load_scene_ema_parameters(original)
    assert snapshot_pointers() == pointers
    torch.testing.assert_close(teacher.scene_encoder.encode_prepared(plan, inputs, columns)[0], initial)

    with torch.enable_grad():
        encoded = actor.scene_encoder.encode_prepared(plan, inputs, columns)[0]
        encoded.backward(torch.randn_like(encoded))
    for layer in actor.scene_encoder.projections:
        grad = layer.weight.grad
        assert grad is not None and grad.dtype == torch.float32 and grad.any()
