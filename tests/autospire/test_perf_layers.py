"""Scene projection boundaries for tiled training and frozen Actor replay."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from autospire.config import CharacterExpertsConfig
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.layers import PackedReadout, TransformerLayer, TransformerStack, refresh_training_weights
from autospire.torch_model.recipe_policy import RecipePolicy


def _attend(qkv: torch.Tensor) -> torch.Tensor:
    return qkv.mean(1)


@pytest.mark.parametrize("critic", [False, True])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_tiled_projection_gradients_accumulate_in_fp32_once_per_layer_use(
    critic: bool, device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate the projection VJPs from fused vs separate skip-gradient rounding.
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    torch.manual_seed(548)
    stack = TransformerStack(
        16, 2, 2, 32, expert_layers=(0,), shared_hidden=16, expert_hidden=8, characters=("A", "B"),
    ).to(device)
    with torch.no_grad():
        stack.blocks[0].character_experts["A"].feed_forward_out.weight.normal_(std=0.1)
    reference = deepcopy(stack)
    refresh_training_weights(stack)
    # Reuse an expert block twice, each time with several independent tiles.
    order = (0, 0, 1)
    sizes = (5, 9, 6)
    def read(q, k, v):
        assert q.dtype == k.dtype == v.dtype == (torch.bfloat16 if device == "cuda" else torch.float32)
        return q + k.mean(0) + v.mean(0)

    readout = PackedReadout(torch.tensor([0], device=device), read) if critic else None
    tiles = tuple((size, _attend, readout) for size in sizes)
    for _ in range(2):
        x = torch.randn(sum(sizes), 16, device=device, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected = torch.cat([
            reference.packed(part, _attend, compute_dtype=torch.bfloat16, layer_order=order, character="A", readout=readout)
            for part in y.split(sizes)
        ])
        upstream = torch.randn_like(expected)
        expected.backward(upstream)
        actual = stack.packed_tiles(x, tiles, compute_dtype=torch.bfloat16, layer_order=order, character="A")
        with patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as convert:
            actual.backward(upstream)
        assert convert.call_count == 2 * (len(order) - int(critic and device == "cpu"))
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
        for (name, p), ref in zip(stack.named_parameters(), reference.parameters(), strict=True):
            if ".character_experts.B." in name:
                assert p.grad is None
            torch.testing.assert_close(p.grad, ref.grad, atol=1e-6, rtol=1e-6, msg=name)


@torch.no_grad()
def test_install_uses_current_packed_weights_without_repacking_or_moving_graph_buffers() -> None:
    torch.manual_seed(519)
    names = tuple("ABCDEF")
    learner = RecipePolicy(
        16, 16, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16, heads=2, schedule="AB | C",
        character_experts=CharacterExpertsConfig(layers="B", shared_width=16, expert_width=8, characters=names),
    )
    actor = deepcopy(learner).eval()
    actor.enable_frozen_cache()
    qkv_weights = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    cw1 = actor.scene.blocks[1].compute_weights
    assert all(w is not None for w in qkv_weights) and cw1 is not None and cw1.frozen_ffn is not None
    table = cw1.frozen_ffn
    pointers = [t.data_ptr() for t in (*[w for w in qkv_weights if w is not None], *table.inputs, *table.outputs)]
    for p in learner.parameters():
        p.add_(torch.randn_like(p) * 0.03)
    block = learner.scene.blocks[1]
    block.feed_forward_out.bias.fill_(1.003)
    block.character_experts["D"].feed_forward_out.bias.fill_(-1)
    refresh_training_weights(learner)
    version = actor.scene.blocks[0].self_attention.qkv_proj.weight._version
    with patch.object(TransformerLayer, "fused_ffn_parameters", side_effect=AssertionError("repacked expert FFN")):
        install_actor_weights(actor, learner)
    assert actor.scene.blocks[0].self_attention.qkv_proj.weight._version == version
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [t.data_ptr() for t in (*[w for w in cur_qkvs if w is not None], *table.inputs, *table.outputs)]
    assert torch.equal(actor.scene_summary, learner.scene_summary)
    assert actor.entities._embedding_buf.tensor is not None
    assert torch.equal(actor.entities._embedding_buf.tensor, learner.entities.embedding.weight.bfloat16())
    for name in names:
        inputs, outputs = table.for_character(name)
        wi, wo = block.fused_ffn_parameters(name)
        for actual, expected in zip((*inputs, *outputs), (*wi, *wo), strict=True):
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
    x = torch.randn(12, 16)
    for name in names:
        actual = actor.scene.packed(
            x, _attend, compute_dtype=torch.bfloat16, character=name,
        )
        expected = learner.scene.packed(x, _attend, compute_dtype=torch.bfloat16, character=name)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A new master version without a BF16 publication must never reuse stale weights.
    block.self_attention.qkv_proj.weight.add_(0.5)
    block.character_experts["D"].feed_forward_out.bias.add_(1)
    install_actor_weights(actor, learner)
    qkv1 = actor.scene.blocks[1].self_attention.qkv_proj.frozen_weight
    assert qkv1 is not None and torch.equal(qkv1, block.self_attention.qkv_proj.weight.bfloat16())
    assert torch.equal(table.for_character("D")[1][1], block.fused_ffn_parameters("D")[1][1].bfloat16())
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [t.data_ptr() for t in (*[w for w in cur_qkvs if w is not None], *table.inputs, *table.outputs)]
