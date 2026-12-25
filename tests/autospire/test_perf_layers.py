"""Scene projection boundaries for tiled training and frozen Actor replay."""

import sys
import types
from collections.abc import Callable
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from autospire.config import CharacterExpertsConfig
from autospire.torch_model import layers as layers_mod
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.layers import (
    _TRITON_LINEAR_SWIGLU_MAX_ROWS,
    PackedReadout,
    TransformerLayer,
    TransformerStack,
    _can_use_grouped_mm,
    _cuda_grouped_mm_enabled,
    _learner_grouped_mm_enabled,
    pad_tokens,
    policy_linear,
    refresh_training_weights,
)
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


def test_learner_grouped_mm_flag_decoupled_from_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_LEARNER_GROUPED_MM", raising=False)
    monkeypatch.delenv("AUTOSPIRE_CUDA_GROUPED_MM", raising=False)
    assert not _learner_grouped_mm_enabled()
    assert _cuda_grouped_mm_enabled()

    monkeypatch.setenv("AUTOSPIRE_LEARNER_GROUPED_MM", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "0")
    assert _learner_grouped_mm_enabled()
    assert not _cuda_grouped_mm_enabled()

    # _can_use_grouped_mm checks device/dtype/capability independently of Actor's flag.
    monkeypatch.setattr(layers_mod, "_cuda_device_capability", lambda _device: (12, 0))
    assert _can_use_grouped_mm(torch.device("cuda", 0), torch.bfloat16) == hasattr(F, "grouped_mm")
    assert not _can_use_grouped_mm(torch.device("cuda", 0), torch.float32)
    assert not _can_use_grouped_mm(torch.device("cpu"), torch.bfloat16)

    monkeypatch.setattr(layers_mod, "_cuda_device_capability", lambda _device: (8, 9))
    assert not _can_use_grouped_mm(torch.device("cuda", 0), torch.bfloat16)

    monkeypatch.setenv("AUTOSPIRE_LEARNER_GROUPED_MM", "0")
    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "1")
    assert not _learner_grouped_mm_enabled()
    assert _cuda_grouped_mm_enabled()


def test_training_residual_mixed_character_dispatch_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(701)
    chars = ("A", "B", "C")
    stack = TransformerStack(
        16, 2, 2, 32, expert_layers=(0, 1), shared_hidden=16, expert_hidden=8, characters=chars,
    )
    with torch.no_grad():
        for block in stack.blocks:
            for name in chars:
                expert = block.character_experts[name]
                expert.feed_forward_out.weight.normal_(std=0.1)
                expert.feed_forward_out.bias.normal_(std=0.1)
    refresh_training_weights(stack)

    slices = (("B", 0, 5), ("A", 5, 11), ("C", 11, 16))
    total_rows = 20  # Exercise tail padding past character_slices[-1][2].

    grouped_calls = 0

    def fake_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor) -> torch.Tensor:
        nonlocal grouped_calls
        grouped_calls += 1
        parts: list[torch.Tensor] = []
        start = 0
        for group, stop in enumerate(offs.tolist()):
            parts.append(mat_a[start:stop] @ mat_b[group])
            start = stop
        return torch.cat(parts, dim=0)

    monkeypatch.setattr(layers_mod, "_can_use_grouped_mm", lambda _dev, _dtype: True)
    monkeypatch.setattr(F, "grouped_mm", fake_grouped_mm, raising=False)

    # 1. Default (AUTOSPIRE_LEARNER_GROUPED_MM unset, Actor flag enabled): must NOT call F.grouped_mm.
    monkeypatch.delenv("AUTOSPIRE_LEARNER_GROUPED_MM", raising=False)
    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "1")

    layer_default = deepcopy(stack.blocks[0])
    layer_ref = deepcopy(stack.blocks[0])
    refresh_training_weights(layer_default)
    refresh_training_weights(layer_ref)

    tokens = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    normalized = torch.randn(total_rows, 16, dtype=torch.bfloat16, requires_grad=True)
    out_tok, out_delta = layer_default.training_residual(
        tokens, _attend, normalized, None, slices, fused_norm=False,
    )
    assert grouped_calls == 0

    # Reference: manual per-character FFN on the exact same attention + residual_norm path.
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
    for (name, p), ref_p in zip(layer_default.named_parameters(), layer_ref.parameters(), strict=True):
        if name == "self_norm.weight":
            assert p.grad is None and ref_p.grad is None
            continue
        assert p.grad is not None and p.grad.dtype == torch.float32, name
        torch.testing.assert_close(p.grad, ref_p.grad, rtol=0, atol=0, msg=name)

    # Full TransformerStack.packed also stays off F.grouped_mm by default.
    stack_default = deepcopy(stack)
    refresh_training_weights(stack_default)
    x_stack = torch.randn(total_rows, 16, requires_grad=True)
    y_stack = stack_default.packed(
        x_stack, _attend, compute_dtype=torch.bfloat16, character_slices=slices,
    )
    y_stack.sum().backward()
    assert grouped_calls == 0

    # 2. Explicit opt-in (AUTOSPIRE_LEARNER_GROUPED_MM=1, Actor flag disabled): uses F.grouped_mm and matches numerically.
    monkeypatch.setenv("AUTOSPIRE_LEARNER_GROUPED_MM", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "0")

    layer_grouped = deepcopy(stack.blocks[0])
    refresh_training_weights(layer_grouped)
    grp_tokens = tokens.detach().clone().requires_grad_()
    grp_norm = normalized.detach().clone().requires_grad_()
    grp_tok, grp_delta = layer_grouped.training_residual(
        grp_tokens, _attend, grp_norm, None, slices, fused_norm=False,
    )
    assert grouped_calls == 2
    torch.testing.assert_close(grp_tok, out_tok, rtol=0, atol=0)
    torch.testing.assert_close(grp_delta, out_delta, atol=2e-2, rtol=2e-2)

    ((grp_tok * upstream_tok).sum() + (grp_delta * upstream_delta).sum()).backward()
    torch.testing.assert_close(grp_tokens.grad, tokens.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grp_norm.grad, normalized.grad, atol=2e-2, rtol=2e-2)
    for (name, p), ref_p in zip(layer_grouped.named_parameters(), layer_default.parameters(), strict=True):
        if name == "self_norm.weight":
            assert p.grad is None and ref_p.grad is None
            continue
        assert p.grad is not None and p.grad.dtype == torch.float32, name
        torch.testing.assert_close(p.grad, ref_p.grad, atol=3e-2, rtol=3e-2, msg=name)

    # Full stack opt-in invokes F.grouped_mm twice per expert layer and matches gradients.
    grouped_calls = 0
    stack_grouped = deepcopy(stack)
    refresh_training_weights(stack_grouped)
    x_stack_grp = x_stack.detach().clone().requires_grad_()
    y_stack_grp = stack_grouped.packed(
        x_stack_grp, _attend, compute_dtype=torch.bfloat16, character_slices=slices,
    )
    y_stack_grp.sum().backward()
    assert grouped_calls == 4
    torch.testing.assert_close(y_stack_grp, y_stack, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(x_stack_grp.grad, x_stack.grad, atol=5e-2, rtol=5e-2)
    for (name, p), ref_p in zip(stack_grouped.named_parameters(), stack_default.parameters(), strict=True):
        assert p.grad is not None and ref_p.grad is not None, name
        torch.testing.assert_close(p.grad, ref_p.grad, atol=5e-2, rtol=5e-2, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_training_residual_cuda_grouped_mm_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(702)
    device = torch.device("cuda")
    chars = ("A", "B", "C")
    stack = TransformerStack(
        32, 2, 2, 64, expert_layers=(0, 1), shared_hidden=32, expert_hidden=16, characters=chars,
    ).to(device)
    with torch.no_grad():
        for block in stack.blocks:
            for name in chars:
                expert = block.character_experts[name]
                expert.feed_forward_out.weight.normal_(std=0.1)
                expert.feed_forward_out.bias.normal_(std=0.1)
    refresh_training_weights(stack)

    slices = (("B", 0, 12), ("A", 12, 28), ("C", 28, 40))
    x = torch.randn(48, 32, device=device, requires_grad=True)
    upstream = torch.randn(48, 32, device=device)

    monkeypatch.delenv("AUTOSPIRE_LEARNER_GROUPED_MM", raising=False)
    monkeypatch.setenv("AUTOSPIRE_CUDA_GROUPED_MM", "1")
    stack_default = deepcopy(stack)
    refresh_training_weights(stack_default)
    with patch.object(F, "grouped_mm", wraps=F.grouped_mm) as grouped_spy:
        y_default = stack_default.packed(
            x, _attend, compute_dtype=torch.bfloat16, character_slices=slices,
        )
        y_default.backward(upstream)
    assert grouped_spy.call_count == 0

    if not _can_use_grouped_mm(device, torch.bfloat16):
        return

    monkeypatch.setenv("AUTOSPIRE_LEARNER_GROUPED_MM", "1")
    stack_grouped = deepcopy(stack)
    refresh_training_weights(stack_grouped)
    x_grouped = x.detach().clone().requires_grad_()
    with patch.object(F, "grouped_mm", wraps=F.grouped_mm) as grouped_spy:
        y_grouped = stack_grouped.packed(
            x_grouped, _attend, compute_dtype=torch.bfloat16, character_slices=slices,
        )
        y_grouped.backward(upstream)
    assert grouped_spy.call_count == 4
    torch.testing.assert_close(y_grouped, y_default, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(x_grouped.grad, x.grad, atol=5e-2, rtol=5e-2)
    for (name, p), ref_p in zip(stack_grouped.named_parameters(), stack_default.parameters(), strict=True):
        assert p.grad is not None and ref_p.grad is not None, name
        torch.testing.assert_close(p.grad, ref_p.grad, atol=5e-2, rtol=5e-2, msg=name)


class _CudaTagTensor(torch.Tensor):
    is_cuda: bool = True


class _FakeTritonCudaModule(types.ModuleType):
    triton_linear_swiglu: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    swiglu: Callable[[torch.Tensor], torch.Tensor]


@pytest.mark.parametrize(
    ("rows", "expect_triton"),
    [(_TRITON_LINEAR_SWIGLU_MAX_ROWS, True), (_TRITON_LINEAR_SWIGLU_MAX_ROWS + 1, False)],
)
@torch.no_grad()
def test_projection_residual_triton_swiglu_row_gate(
    rows: int, expect_triton: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(703)
    layer = TransformerLayer(32, 2, 32)
    tokens = torch.randn(rows, 32, dtype=torch.bfloat16)
    normalized = torch.randn(rows, 32, dtype=torch.bfloat16)

    triton_calls = 0

    def fake_swiglu(projected: torch.Tensor) -> torch.Tensor:
        gate, up = projected.as_subclass(torch.Tensor).chunk(2, dim=-1)
        return F.silu(gate) * up

    def fake_triton_linear_swiglu(
        inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
    ) -> torch.Tensor:
        nonlocal triton_calls
        triton_calls += 1
        return fake_swiglu(F.linear(inputs.as_subclass(torch.Tensor), weight, bias))

    fake_mod = _FakeTritonCudaModule("kernels._triton_cuda")
    fake_mod.triton_linear_swiglu = fake_triton_linear_swiglu
    fake_mod.swiglu = fake_swiglu

    orig_residual_norm = layers_mod._residual_norm

    def tagged_residual_norm(
        toks: torch.Tensor, delta: torch.Tensor, norm: torch.nn.RMSNorm, *, fused: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_toks, ffn_in = orig_residual_norm(toks, delta, norm, fused=False)
        return out_toks, ffn_in.as_subclass(_CudaTagTensor)

    monkeypatch.setitem(sys.modules, "kernels._triton_cuda", fake_mod)
    monkeypatch.setattr(layers_mod, "use_scene_kernels", lambda _device: True)
    monkeypatch.setattr(layers_mod, "_residual_norm", tagged_residual_norm)

    out_tok, out_delta = layer.projection_residual(
        tokens, _attend, normalized, cached_ffn=None, grouped_slice_meta=None, fused_norm=False,
    )
    assert triton_calls == int(expect_triton)

    # Reference without triton_linear_swiglu fast path.
    monkeypatch.setattr(layers_mod, "_residual_norm", orig_residual_norm)
    monkeypatch.setattr(layers_mod, "use_scene_kernels", lambda _device: False)
    ref_tok, ref_delta = layer.projection_residual(
        tokens, _attend, normalized, cached_ffn=None, grouped_slice_meta=None, fused_norm=False,
    )
    torch.testing.assert_close(out_tok, ref_tok, rtol=0, atol=0)
    torch.testing.assert_close(out_delta.as_subclass(torch.Tensor), ref_delta, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "expect_triton"),
    [(_TRITON_LINEAR_SWIGLU_MAX_ROWS, True), (_TRITON_LINEAR_SWIGLU_MAX_ROWS + 1, False)],
)
@torch.no_grad()
def test_projection_residual_cuda_triton_swiglu_row_gate(
    rows: int, expect_triton: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kernels._triton_cuda as triton_cuda

    torch.manual_seed(704)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    device = torch.device("cuda")
    layer = TransformerLayer(32, 2, 32).to(device)
    tokens = torch.randn(rows, 32, device=device, dtype=torch.bfloat16)
    normalized = torch.randn(rows, 32, device=device, dtype=torch.bfloat16)

    with patch.object(triton_cuda, "triton_linear_swiglu", wraps=triton_cuda.triton_linear_swiglu) as triton_spy:
        out_tok, out_delta = layer.projection_residual(
            tokens, _attend, normalized, cached_ffn=None, grouped_slice_meta=None, fused_norm=True,
        )
    assert triton_spy.call_count == int(expect_triton)

    # Reference: force policy_linear + _swiglu.
    qkv_w = layer.self_attention.qkv_proj.weight.to(torch.bfloat16)
    attended = layer._attention(normalized, _attend, qkv_w)
    attn_delta = policy_linear(layer.self_attention.out_proj, attended)
    ref_tok, ref_in = layers_mod._residual_norm(tokens, attn_delta, layer.feed_forward_norm, fused=True)
    ref_delta = policy_linear(layer.feed_forward_out, layers_mod._swiglu(policy_linear(layer.feed_forward_in, ref_in)))
    torch.testing.assert_close(out_tok, ref_tok, rtol=0, atol=0)
    torch.testing.assert_close(out_delta, ref_delta, atol=2e-2, rtol=2e-2)
