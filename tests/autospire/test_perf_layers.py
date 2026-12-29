"""Scene projection boundaries for training weights and frozen Actor replay."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.layers import (
    PackedReadout,
    TransformerStack,
    _cuda_grouped_mm_enabled,
    apply_qk_norm,
    pad_tokens,
    refresh_training_weights,
)
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.sampling_policy import SamplingPolicy, _gather_training_scene
from kernels.v4_ops import fused_residual_norm, liger_swiglu


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_training_scene_summary_reduces_in_fp32_and_preserves_duplicate_entities(device: str) -> None:
    count, width = 1071, 16
    summary = torch.randn((1, width), device=device, requires_grad=True)
    entities = torch.randn((4, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([0, 4, 3, 0, 4, 1] + [0] * (count - 2), device=device, dtype=torch.int32)
    tokens = _gather_training_scene(summary, entities, indices, count)
    expected = torch.cat((summary.bfloat16(), entities)).index_select(0, indices)
    assert torch.equal(tokens, expected)
    assert tokens.dtype == entities.dtype
    tokens.sum().backward()
    assert summary.grad is not None and torch.equal(summary.grad, torch.full_like(summary, count))
    expected_rows = entities.new_tensor([1, 0, 1, 2])[:, None].expand_as(entities)
    assert entities.grad is not None and torch.equal(entities.grad, expected_rows)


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
    critic: bool, device: str,
) -> None:
    torch.manual_seed(548)
    stack = TransformerStack(
        16, 2, 2, 32, expert_layers=(0,), shared_hidden=16, expert_hidden=8, characters=("A", "B"),
    ).to(device)
    with torch.no_grad():
        assert stack.blocks[0].character_experts is not None
        stack.blocks[0].character_experts.w_out[0].normal_(std=0.1)
    reference = deepcopy(stack)
    refresh_training_weights(stack)
    order = (0, 0, 1)

    def read(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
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
            assert p.grad is not None and p.grad.dtype == torch.float32, name
            if ".character_experts." in name:
                assert torch.count_nonzero(p.grad[1]) == 0
            torch.testing.assert_close(p.grad, ref.grad, atol=1e-6, rtol=1e-6, msg=name)


@torch.no_grad()
def test_install_uses_current_packed_weights_without_repacking_or_moving_graph_buffers() -> None:
    torch.manual_seed(519)
    names = tuple("ABCDEF")
    experts = CharacterExpertsConfig(layers="B", shared_width=16, expert_width=8, characters=names)
    learner = RecipePolicy(
        16, 16, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        character_experts=experts,
    )
    actor = SamplingPolicy(
        16, 16, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        character_experts=experts,
    ).eval()
    actor.load_weights(learner.state_dict())
    actor.enable_frozen_cache()
    qkv_weights = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    actor_ce = actor.scene.blocks[1].character_experts
    assert all(w is not None for w in qkv_weights) and actor_ce is not None
    assert actor_ce.frozen_w_in is not None and actor_ce.frozen_w_out is not None
    pointers = [
        t.data_ptr()
        for t in (*[w for w in qkv_weights if w is not None], actor_ce.frozen_w_in, actor_ce.frozen_w_out)
    ]
    perm_ptr = actor.scene_encoder.owner_tag_perm.data_ptr()
    for p in learner.parameters():
        p.add_(torch.randn_like(p) * 0.03)
    block = learner.scene.blocks[1]
    assert block.character_experts is not None
    block.feed_forward_out.weight.fill_(1.003)
    block.character_experts.w_out[block.character_experts.name_to_index["D"]].fill_(-1)
    learner.scene_encoder.shuffle_owner_tag_perm(torch.Generator(device="cpu").manual_seed(77))
    refresh_training_weights(learner)
    version = actor.scene.blocks[0].self_attention.qkv_proj.weight._version
    install_actor_weights(actor, learner)
    assert actor.scene.blocks[0].self_attention.qkv_proj.weight._version == version
    assert actor.scene_encoder.owner_tag_perm.data_ptr() == perm_ptr
    assert torch.equal(actor.scene_encoder.owner_tag_perm, learner.scene_encoder.owner_tag_perm)
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [
        t.data_ptr()
        for t in (*[w for w in cur_qkvs if w is not None], actor_ce.frozen_w_in, actor_ce.frozen_w_out)
    ]
    assert torch.equal(actor.scene_summary, learner.scene_summary)
    assert actor.entities._embedding_buf.tensor is not None
    assert torch.equal(actor.entities._embedding_buf.tensor, learner.entities.embedding.weight.bfloat16())
    torch.testing.assert_close(actor_ce.frozen_w_in, block.character_experts.w_in.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actor_ce.frozen_w_out, block.character_experts.w_out.bfloat16(), rtol=0, atol=0)
    x = torch.randn(12, 16)
    for name in names:
        actual = actor.scene.packed(
            x, _attend, compute_dtype=torch.bfloat16, character=name,
        )
        expected = learner.scene.packed(x, _attend, compute_dtype=torch.bfloat16, character=name)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A new master version without a BF16 publication must never reuse stale weights.
    block.self_attention.qkv_proj.weight.add_(0.5)
    block.character_experts.w_out[block.character_experts.name_to_index["D"]].add_(1)
    install_actor_weights(actor, learner)
    qkv1 = actor.scene.blocks[1].self_attention.qkv_proj.frozen_weight
    assert qkv1 is not None and torch.equal(qkv1, block.self_attention.qkv_proj.weight.bfloat16())
    assert torch.equal(actor_ce.frozen_w_out, block.character_experts.w_out.bfloat16())
    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in actor.scene.blocks]
    assert pointers == [
        t.data_ptr()
        for t in (*[w for w in cur_qkvs if w is not None], actor_ce.frozen_w_in, actor_ce.frozen_w_out)
    ]


@pytest.mark.parametrize("early_exit", ["fp32", "unpublished_compute_weights"])
@torch.no_grad()
def test_install_actor_weights_syncs_owner_tag_perm_on_early_exit_paths(early_exit: str) -> None:
    dtype = torch.float32 if early_exit == "fp32" else torch.bfloat16
    learner = RecipePolicy(
        16, 16, operations=("play", "end"), roles=("source",),
        compute_dtype=dtype, heads=2, schedule="AB", critic=CriticConfig(layers=2),
    )
    actor = SamplingPolicy(
        16, 16, operations=("play", "end"), roles=("source",),
        compute_dtype=dtype, heads=2, schedule="AB",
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
def test_static_moe_canonical_slices_zero_absent_grads_and_fail_fast_on_unsorted(
    dtype: torch.dtype, total_rows: int,
) -> None:
    stack = TransformerStack(
        16, 2, 1, 16, expert_layers=(0,), shared_hidden=16, expert_hidden=8, characters=("A", "B", "C", "D"),
    )
    layer = stack.blocks[0]
    assert layer.character_experts is not None
    with torch.no_grad():
        layer.character_experts.w_out.normal_(std=0.1)
    if dtype == torch.bfloat16:
        refresh_training_weights(stack)
    tokens = torch.randn(total_rows, 16, dtype=dtype, requires_grad=True)

    # Non-canonical ordering fails fast instead of silently degrading to _mixed_character_ffn.
    with pytest.raises(ValueError, match="canonical expert order"):
        stack.packed(
            tokens, _attend, compute_dtype=dtype, normalize=False,
            character_slices=(("B", 0, 5), ("A", 5, 11), ("C", 11, 16)),
        )

    canonical = (("A", 0, 6), ("B", 6, 11), ("C", 11, 16))
    output = stack.packed(tokens, _attend, compute_dtype=dtype, normalize=False, character_slices=canonical)
    output.sum().backward()
    assert layer.character_experts.w_in.grad is not None and layer.character_experts.w_out.grad is not None
    assert torch.count_nonzero(layer.character_experts.w_in.grad[3]) == 0
    assert torch.count_nonzero(layer.character_experts.w_out.grad[3]) == 0
    assert torch.count_nonzero(layer.character_experts.w_out.grad[0]) > 0


@pytest.mark.parametrize("total_rows", [16, 20])
def test_forward_branches_mixed_character_parity(total_rows: int) -> None:
    torch.manual_seed(701)
    chars = ("A", "B", "C", "D")
    stack = TransformerStack(
        16, 2, 2, 32, expert_layers=(0, 1), shared_hidden=16, expert_hidden=8, characters=chars,
    )
    with torch.no_grad():
        for block in stack.blocks:
            assert block.character_experts is not None
            block.character_experts.w_out.normal_(std=0.1)

    slices = (("A", 0, 5), ("B", 5, 11), ("C", 11, 16))

    layer_actual = deepcopy(stack.blocks[0])
    layer_ref = deepcopy(stack.blocks[0])
    refresh_training_weights(layer_actual)
    refresh_training_weights(layer_ref)

    tokens = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    normalized = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    out_tok, out_delta, out_scene = layer_actual.forward_branches(
        tokens, _attend, normalized, character_slices=slices,
    )
    assert out_scene is None

    ref_tokens = tokens.detach().clone().requires_grad_()
    ref_norm = normalized.detach().clone().requires_grad_()
    ref_qkv = layer_ref.self_attention.qkv_proj.compute_weight(torch.bfloat16)
    ref_out = layer_ref.self_attention.out_proj.compute_weight(torch.bfloat16)
    ref_attn_delta = F.linear(layer_ref._attention(ref_norm, _attend, ref_qkv), ref_out)
    ref_tok, ref_in = fused_residual_norm(ref_tokens, ref_attn_delta, layer_ref.feed_forward_norm)
    ref_shared = F.linear(
        liger_swiglu(F.linear(ref_in, layer_ref.feed_forward_in.compute_weight(torch.bfloat16))),
        layer_ref.feed_forward_out.compute_weight(torch.bfloat16),
    )
    assert layer_ref.character_experts is not None
    ref_wi, ref_wo = layer_ref.character_experts.compute_weights(torch.bfloat16)
    ref_parts = [
        F.linear(liger_swiglu(F.linear(ref_in[start:stop], ref_wi[chars.index(name)])), ref_wo[chars.index(name)])
        for name, start, stop in slices
    ]
    ref_delta = ref_shared + pad_tokens(torch.cat(ref_parts), len(ref_tok))

    torch.testing.assert_close(out_tok, ref_tok, rtol=0, atol=0)
    torch.testing.assert_close(out_delta, ref_delta, rtol=0, atol=0)

    upstream_tok = torch.randn_like(out_tok)
    upstream_delta = torch.randn_like(out_delta)
    ((out_tok * upstream_tok).sum() + (out_delta * upstream_delta).sum()).backward()
    ((ref_tok * upstream_tok).sum() + (ref_delta * upstream_delta).sum()).backward()
    torch.testing.assert_close(tokens.grad, ref_tokens.grad, rtol=0, atol=0)
    torch.testing.assert_close(normalized.grad, ref_norm.grad, rtol=0, atol=0)
    for (name, p), ref_p in zip(layer_actual.named_parameters(), layer_ref.parameters(), strict=True):
        if name == "self_norm.weight":
            assert p.grad is None and ref_p.grad is None
            continue
        assert p.grad is not None and p.grad.dtype == torch.float32, name
        if name.startswith("character_experts."):
            assert torch.count_nonzero(p.grad[3]) == 0
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=0, atol=0, msg=name)
