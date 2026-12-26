"""Scene projection boundaries for training weights and frozen Actor replay."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.torch_model import layers as layers_mod
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.layers import (
    PackedReadout,
    TransformerLayer,
    TransformerStack,
    _cuda_grouped_mm_enabled,
    apply_qk_norm,
    pad_tokens,
    refresh_training_weights,
)
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.sampling_policy import SamplingPolicy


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


@pytest.mark.parametrize("critic", [False, True])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_packed_training_weights_accumulate_fp32_gradients_across_repeated_layers(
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
    order = (0, 0, 1)

    def read(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        assert q.dtype == k.dtype == v.dtype == (torch.bfloat16 if device == "cuda" else torch.float32)
        return q + k.mean(0) + v.mean(0)

    readout = PackedReadout(torch.tensor([0], device=device), read) if critic else None
    for _ in range(2):
        x = torch.randn(20, 16, device=device, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected = reference.packed(
            y, _attend, compute_dtype=torch.bfloat16, layer_order=order, character="A", readout=readout,
        )
        upstream = torch.randn_like(expected)
        expected.backward(upstream)
        actual = stack.packed(
            x, _attend, compute_dtype=torch.bfloat16, layer_order=order, character="A", readout=readout,
        )
        actual.backward(upstream)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
        for (name, p), ref in zip(stack.named_parameters(), reference.parameters(), strict=True):
            if ".character_experts.B." in name:
                assert p.grad is None
            else:
                assert p.grad is not None and p.grad.dtype == torch.float32, name
            torch.testing.assert_close(p.grad, ref.grad, atol=1e-6, rtol=1e-6, msg=name)


@torch.no_grad()
def test_install_uses_current_packed_weights_without_repacking_or_moving_graph_buffers() -> None:
    torch.manual_seed(519)
    names = tuple("ABCDEF")
    experts = CharacterExpertsConfig(layers="B", shared_width=16, expert_width=8, characters=names)
    learner = RecipePolicy(
        16, 16, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16, heads=2, schedule="AB | C",
        character_experts=experts,
    )
    actor = SamplingPolicy(
        16, 16, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16, heads=2, schedule="AB | C",
        character_experts=experts,
    ).eval()
    actor.load_weights(learner.state_dict())
    actor.enable_frozen_cache()
    qkv_weights = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    cw1 = actor.scene.blocks[1].compute_weights
    assert all(w is not None for w in qkv_weights) and cw1 is not None and cw1.frozen_ffn is not None
    table = cw1.frozen_ffn
    pointers = [t.data_ptr() for t in (*[w for w in qkv_weights if w is not None], table.inputs, table.outputs)]
    perm_ptr = actor.scene_encoder.owner_tag_perm.data_ptr()
    for p in learner.parameters():
        p.add_(torch.randn_like(p) * 0.03)
    block = learner.scene.blocks[1]
    block.feed_forward_out.weight.fill_(1.003)
    block.character_experts["D"].feed_forward_out.weight.fill_(-1)
    learner.scene_encoder.shuffle_owner_tag_perm(torch.Generator(device="cpu").manual_seed(77))
    refresh_training_weights(learner)
    version = actor.scene.blocks[0].self_attention.qkv_proj.weight._version
    with patch.object(TransformerLayer, "fused_ffn_parameters", side_effect=AssertionError("repacked expert FFN")):
        install_actor_weights(actor, learner)
    assert actor.scene.blocks[0].self_attention.qkv_proj.weight._version == version
    assert actor.scene_encoder.owner_tag_perm.data_ptr() == perm_ptr
    assert torch.equal(actor.scene_encoder.owner_tag_perm, learner.scene_encoder.owner_tag_perm)
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [t.data_ptr() for t in (*[w for w in cur_qkvs if w is not None], table.inputs, table.outputs)]
    assert torch.equal(actor.scene_summary, learner.scene_summary)
    assert actor.entities._embedding_buf.tensor is not None
    assert torch.equal(actor.entities._embedding_buf.tensor, learner.entities.embedding.weight.bfloat16())
    for name in names:
        actual_wi, actual_wo = table.for_character(name)
        wi, wo = block.fused_ffn_parameters(name)
        torch.testing.assert_close(actual_wi, wi.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(actual_wo, wo.bfloat16(), rtol=0, atol=0)
    x = torch.randn(12, 16)
    for name in names:
        actual = actor.scene.packed(
            x, _attend, compute_dtype=torch.bfloat16, character=name,
        )
        expected = learner.scene.packed(x, _attend, compute_dtype=torch.bfloat16, character=name)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A new master version without a BF16 publication must never reuse stale weights.
    block.self_attention.qkv_proj.weight.add_(0.5)
    block.character_experts["D"].feed_forward_out.weight.add_(1)
    install_actor_weights(actor, learner)
    qkv1 = actor.scene.blocks[1].self_attention.qkv_proj.frozen_weight
    assert qkv1 is not None and torch.equal(qkv1, block.self_attention.qkv_proj.weight.bfloat16())
    assert torch.equal(table.for_character("D")[1], block.fused_ffn_parameters("D")[1].bfloat16())
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [t.data_ptr() for t in (*[w for w in cur_qkvs if w is not None], table.inputs, table.outputs)]


@pytest.mark.parametrize("early_exit", ["fp32", "unpublished_compute_weights"])
@torch.no_grad()
def test_install_actor_weights_syncs_owner_tag_perm_on_early_exit_paths(early_exit: str) -> None:
    dtype = torch.float32 if early_exit == "fp32" else torch.bfloat16
    learner = RecipePolicy(
        16, 16, operations=("play", "end"), roles=("source",),
        compute_dtype=dtype, heads=2, schedule="AB | C", critic=CriticConfig(layers=2),
    )
    actor = SamplingPolicy(
        16, 16, operations=("play", "end"), roles=("source",),
        compute_dtype=dtype, heads=2, schedule="AB | C",
    ).eval()
    actor.load_weights(learner.state_dict())
    actor.enable_frozen_cache()
    if early_exit == "unpublished_compute_weights":
        assert all(block.compute_weights is None for block in learner.scene.blocks)

    perm_ptr = actor.scene_encoder.owner_tag_perm.data_ptr()
    gen = torch.Generator(device="cpu").manual_seed(101)
    shuffled = learner.scene_encoder.shuffle_owner_tag_perm(gen)
    assert not torch.equal(actor.scene_encoder.owner_tag_perm, shuffled)

    install_actor_weights(actor, learner)
    assert actor.scene_encoder.owner_tag_perm.data_ptr() == perm_ptr
    assert torch.equal(actor.scene_encoder.owner_tag_perm, learner.scene_encoder.owner_tag_perm)

    explicit_perm = torch.randperm(
        actor.scene_encoder.owner_tag_perm.numel(),
        generator=torch.Generator(device="cpu").manual_seed(202),
        dtype=torch.long,
    )
    assert not torch.equal(explicit_perm, learner.scene_encoder.owner_tag_perm)
    install_actor_weights(actor, learner, owner_tag_perm=explicit_perm)
    assert actor.scene_encoder.owner_tag_perm.data_ptr() == perm_ptr
    assert torch.equal(actor.scene_encoder.owner_tag_perm, explicit_perm)


def test_cuda_grouped_mm_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_CUDA_GROUPED_MM", raising=False)
    assert _cuda_grouped_mm_enabled()

    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "0")
    assert not _cuda_grouped_mm_enabled()

    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "1")
    assert _cuda_grouped_mm_enabled()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("total_rows", [16, 20])
def test_mixed_character_ffn_splits_once_including_padding(dtype: torch.dtype, total_rows: int) -> None:
    layer = TransformerLayer(16, 2, 16, expert_hidden=8, characters=("A", "B", "C", "D"))
    if dtype == torch.bfloat16:
        refresh_training_weights(layer)
    tokens = torch.randn(total_rows, 16, dtype=dtype, requires_grad=True)
    slices = (("B", 0, 5), ("A", 5, 11), ("C", 11, 16))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as trace:
        output = layer.forward_packed(tokens, _attend, compute_dtype=dtype, character_slices=slices)
        output.sum().backward()

    splits = [
        event for event in trace.events()
        if event.name == "aten::split_with_sizes" and event.input_shapes[0] == list(tokens.shape)
    ]
    assert len(splits) == 1
    assert not any(
        event.name == "aten::slice_backward" and event.concrete_inputs[1] == list(tokens.shape) for event in trace.events()
    )
    assert all(p.grad is None for p in layer.character_experts["D"].parameters())


@pytest.mark.parametrize("total_rows", [16, 20])
def test_training_residual_mixed_character_parity(total_rows: int) -> None:
    torch.manual_seed(701)
    chars = ("A", "B", "C", "D")
    stack = TransformerStack(
        16, 2, 2, 32, expert_layers=(0, 1), shared_hidden=16, expert_hidden=8, characters=chars,
    )
    with torch.no_grad():
        for block in stack.blocks:
            for name in chars:
                expert = block.character_experts[name]
                expert.feed_forward_out.weight.normal_(std=0.1)

    slices = (("B", 0, 5), ("A", 5, 11), ("C", 11, 16))

    layer_actual = deepcopy(stack.blocks[0])
    layer_ref = deepcopy(stack.blocks[0])
    refresh_training_weights(layer_actual)
    refresh_training_weights(layer_ref)

    tokens = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    normalized = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    out_tok, out_delta = layer_actual.training_residual(
        tokens, _attend, normalized, None, slices, fused_norm=False,
    )

    ref_tokens = tokens.detach().clone().requires_grad_()
    ref_norm = normalized.detach().clone().requires_grad_()
    ref_weights = layer_ref.compute_weights
    assert ref_weights is not None
    ref_qkv, ref_out = ref_weights.attention.bind()
    ref_attn_delta = F.linear(layer_ref._attention(ref_norm, _attend, ref_qkv), ref_out)
    ref_tok, ref_in = layers_mod._residual_norm(ref_tokens, ref_attn_delta, layer_ref.feed_forward_norm, fused=False)
    ref_parts = [
        layers_mod._training_ffn(ref_in[start:stop], ref_weights.ffns[name].bind())
        for name, start, stop in slices
    ]
    ref_delta = pad_tokens(torch.cat(ref_parts), len(ref_tok))

    torch.testing.assert_close(out_tok, ref_tok, rtol=0, atol=0)
    torch.testing.assert_close(out_delta, ref_delta, rtol=0, atol=0)

    upstream_tok = torch.randn_like(out_tok)
    upstream_delta = torch.randn_like(out_delta)
    ((out_tok * upstream_tok).sum() + (out_delta * upstream_delta).sum()).backward()
    ((ref_tok * upstream_tok).sum() + (ref_delta * upstream_delta).sum()).backward()
    torch.testing.assert_close(tokens.grad, ref_tokens.grad, rtol=0, atol=0)
    torch.testing.assert_close(normalized.grad, ref_norm.grad, rtol=0, atol=0)
    for (name, p), ref_p in zip(layer_actual.named_parameters(), layer_ref.parameters(), strict=True):
        if name == "self_norm.weight" or name.startswith("character_experts.D."):
            assert p.grad is None and ref_p.grad is None
            continue
        assert p.grad is not None and p.grad.dtype == torch.float32, name
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=0, atol=0, msg=name)
