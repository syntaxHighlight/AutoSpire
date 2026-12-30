"""Precision boundaries across replay and the value head."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from autospire.config import CriticConfig
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRelation
from autospire.representation.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from kernels.torch_device import ColumnTransfer, cuda_graph_capture

pytestmark = pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])


def test_projected_heads_match_online_and_keep_fp32_outputs_and_gradients(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from tests.autospire.conftest import native_decision, native_step

    torch.manual_seed(942)
    model = RecipePolicy(
        32, 32, operations=OPERATIONS, roles=ROLES,
        heads=4, schedule="AB",
        compute_dtype=torch.bfloat16,
        critic=CriticConfig(layers=2, readout_layers=2),
    ).to(device)
    actions = (
        RecipeAction("end_turn", 0, ()),
        RecipeAction("play_card", 1, (RecipeOperand("source", "row", 1),)),
        RecipeAction("play_card", 2, (RecipeOperand("source", "row", 0),)),
    )

    frames: list[DecisionRecipes] = []
    for i in range(4):
        frames.append(native_decision(
            str(i), [[0], [i + 1], [7]],
            sections=(("hand", 3),),
            relations=(RecipeRelation(1, 2, "parameter", 1),),
            actions=actions, in_combat=1,
        ))
    steps = tuple(
        native_step(before, after, 1)
        for before, after in zip(frames[:-1], frames[1:], strict=True)
    )
    private = tuple(
        CriticInputs(f.revision, CriticDrawOrder(np.array([2], np.uint32), np.array([1], np.uint32)), None, None, None, None)
        for f in frames[:-1]
    )
    recorded = []
    with model.frozen_weights():
        for current in frames[:-1]:
            decision, = model.decisions((model.prepare_decision(current),))
            recorded.append(decision.root_log_probs[1])

    # All linear calls except the final win logit projection use BF16 on CUDA.
    calls = []
    linear = F.linear

    def observe(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        calls.append((weight.shape[0], weight.dtype, inputs.dtype, torch.is_grad_enabled()))
        return linear(inputs, weight, bias)

    monkeypatch.setattr(F, "linear", observe)
    outputs = model.training_batch_losses(
        ((steps, (0, 1, 2), (True, True, True)),), critic_inputs=private,
    )
    assert outputs.critic_output is not None and outputs.critic_output.win_logit.shape == (3,)
    assert outputs.critic_output.value_logits.shape == (3, model.critic.hl_gauss_bins)
    assert all(
        column.dtype == torch.float32
        for column in (
            outputs.log_probs, outputs.entropies,
            outputs.critic_output.value_logits, outputs.critic_output.win_logit,
        )
        if column is not None
    )
    assert (outputs.log_probs - torch.stack(recorded)).abs().max() < 0.005
    if device == "cuda":
        for rows, weight_dtype, input_dtype, _ in calls:
            expected = torch.float32 if rows in (1, model.critic.hl_gauss_bins) else torch.bfloat16
            assert weight_dtype == input_dtype == expected

    value_loss = (
        model.critic.hl_gauss_loss(outputs.critic_output.value_logits, torch.tensor([0.0, 0.5, 4.0], device=device)).mean()
        + F.binary_cross_entropy_with_logits(
            outputs.critic_output.win_logit,
            torch.tensor([0.0, 0.0, 1.0], device=device),
        )
    )
    assert value_loss.dtype == torch.float32
    (value_loss.sum() - outputs.log_probs.sum()).backward()
    weights = dict(model.named_parameters())
    assert all(p.dtype == torch.float32 for p in weights.values())
    for name in (
        "entities.embedding.weight", "entities.entity_ffn_out.weight",
        "scene_encoder.output_norm.weight", "scene_encoder.fold_projection.weight",
        "critic.entity_projection.weight",
        "critic.readout_blocks.1.weight", "critic.readout.weight",
        "action_head.scorer_in.weight", "action_head.scorer_out_w", "action_head.group_scorer_out_w",
    ):
        grad = weights[name].grad
        assert grad is not None and grad.dtype == torch.float32 and torch.isfinite(grad).all() and grad.any(), name


@torch.no_grad()
def test_scene_snapshot_refresh_preserves_graph_addresses_and_training_gradients(device: str) -> None:
    from autospire.torch_model.sampling_policy import SamplingPolicy

    torch.manual_seed(268)
    learner = RecipePolicy(
        8, 32, operations=("wait",), roles=(), heads=4, compute_dtype=torch.bfloat16,
    ).to(device)
    actor = SamplingPolicy(
        8, 32, operations=("wait",), roles=(), heads=4, compute_dtype=torch.bfloat16,
    ).to(device)
    actor.load_weights(learner.state_dict())
    actor.enable_frozen_cache()
    layout = SceneEncoding(4, None, None, (RecipeRelation(0, 3, "intent", 1),))
    plan = actor.scene_encoder.prepare([layout])
    columns = ColumnTransfer((plan.indices,), (plan.weights,)).bind(actor.device) if device == "cuda" else None
    inputs = torch.randn(4, 32, device=device, dtype=torch.bfloat16)

    def snapshot_pointers() -> list[int]:
        copies = []
        for layer in (
            actor.scene_encoder.fold_projection,
            actor.action_head.scorer_in,
            actor.action_head.scene_film,
            actor.action_head.group_attn.qkv,
        ):
            assert layer.weight.dtype == torch.float32
            if device == "cuda":
                assert layer.frozen_weight is not None and layer.frozen_weight.dtype == torch.bfloat16
                assert torch.equal(layer.frozen_weight, layer.weight.bfloat16())
                copies.append(layer.frozen_weight.data_ptr())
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

    learner.scene_encoder.fold_projection.weight.neg_()
    learner.refresh_training_weights()
    install_actor_weights(actor, learner)
    assert snapshot_pointers() == pointers
    if device == "cuda":
        graph.replay()
    else:
        actual = actor.scene_encoder.encode_prepared(plan, inputs, columns)[0]
    expected = learner.scene_encoder.encode_prepared(plan, inputs, columns)[0]
    assert not torch.equal(expected, initial)
    torch.testing.assert_close(actual, expected)

    with torch.enable_grad():
        encoded, _ = actor.scene_encoder.encode_prepared(plan, inputs, columns)
        loss = (encoded * torch.randn_like(encoded)).sum()
        loss.backward()
    grad = actor.scene_encoder.fold_projection.weight.grad
    assert grad is not None and grad.dtype == torch.float32 and grad.any()
