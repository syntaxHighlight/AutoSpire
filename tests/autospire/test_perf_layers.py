"""Scene projection boundaries for tiled training and frozen Actor replay."""

import sys
from copy import deepcopy
from types import SimpleNamespace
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
    assert actor._frozen_qkv is not None and actor._frozen_ffn is not None
    table = actor._frozen_ffn[1]
    assert table is not None
    pointers = [t.data_ptr() for t in (*actor._frozen_qkv, *table.inputs, *table.outputs)]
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
    assert pointers == [t.data_ptr() for t in (*actor._frozen_qkv, *table.inputs, *table.outputs)]
    assert torch.equal(actor.scene_summary, learner.scene_summary)
    assert actor.entities._frozen_embedding is not None
    assert torch.equal(actor.entities._frozen_embedding, learner.entities.embedding.weight.bfloat16())
    for name in names:
        inputs, outputs = table.for_character(name)
        wi, wo = block.fused_ffn_parameters(name)
        for actual, expected in zip((*inputs, *outputs), (*wi, *wo), strict=True):
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
    x = torch.randn(12, 16)
    for name in names:
        actual = actor.scene.packed(
            x, _attend, compute_dtype=torch.bfloat16, character=name, cached_qkv=actor._frozen_qkv, cached_ffn=actor._frozen_ffn,
        )
        expected = learner.scene.packed(x, _attend, compute_dtype=torch.bfloat16, character=name)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A new master version without a BF16 publication must never reuse stale weights.
    block.self_attention.qkv_proj.weight.add_(0.5)
    block.character_experts["D"].feed_forward_out.bias.add_(1)
    install_actor_weights(actor, learner)
    assert torch.equal(actor._frozen_qkv[1], block.self_attention.qkv_proj.weight.bfloat16())
    assert torch.equal(table.for_character("D")[1][1], block.fused_ffn_parameters("D")[1][1].bfloat16())
    assert pointers == [t.data_ptr() for t in (*actor._frozen_qkv, *table.inputs, *table.outputs)]


@torch.no_grad()
def test_static_stack_stores_bf16_residual_and_fuses_last_fp32_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the static stack's dispatch on CPU with reference kernel arithmetic."""
    torch.manual_seed(507)
    stack = TransformerStack(16, 2, 3, 32)
    order = (0, 2, 1) * 4
    x = torch.randn(11, 16)
    qkv = tuple(b.self_attention.fused_qkv_weight(torch.bfloat16) for b in stack.blocks)
    boundaries: list[torch.nn.RMSNorm] = []

    def residual_norm(x, branch, layer):
        assert x.dtype == branch.dtype == torch.bfloat16
        boundaries.append(layer)
        residual = x + branch
        return residual, layer(residual.float()).bfloat16()

    def norm(x, residual, layer, dtype):
        if layer is stack.final_norm:
            assert residual is not None and dtype == torch.float32
        return layer(x.float() if residual is None else x.float() + residual).to(dtype)

    monkeypatch.setitem(sys.modules, "kernels._triton_actor", SimpleNamespace(norm=norm))
    monkeypatch.setitem(sys.modules, "kernels._triton_learner", SimpleNamespace(residual_norm=residual_norm))
    monkeypatch.setitem(sys.modules, "kernels._triton_cuda", SimpleNamespace(triton_scene_attention_static=lambda *_: _attend))
    expected = x.bfloat16()
    for pos, i in enumerate(order):
        block = stack.blocks[i]
        skip, delta = block.projection_residual(
            expected, _attend, block.self_norm(expected.float()).bfloat16(), qkv[i],
            cached_ffn=None, grouped_slice_meta=None, fused_norm=False,
        )
        expected = (skip.float() if pos == len(order) - 1 else skip) + delta
    expected = stack.final_norm(expected)
    actual = stack.packed_static(
        x, (torch.zeros(1),) * 3, compute_dtype=torch.bfloat16, normalize=True, layer_order=order,
        cached_qkv=qkv, cached_ffn=None,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert boundaries[1::2] == [stack.blocks[i].self_norm for i in order[1:]]
