from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.recipe_embedding import split_packed_rows
from autospire.torch_model.scene_encoder import SceneEncoder
from kernels.torch_device import default_device


def _encode_tokens(encoder: SceneEncoder, layouts: Sequence[SceneEncoding], entities: torch.Tensor) -> list[torch.Tensor]:
    encoded, starts = encoder.encode_prepared(encoder.prepare(layouts), entities)
    keys = split_packed_rows(encoded, starts)
    device = entities.device
    return [
        rows if layout.output_rows is None else rows[torch.as_tensor(np.asarray(layout.output_rows, dtype=np.int64), device=device)]
        for layout, rows in zip(layouts, keys, strict=True)
    ]


def test_degree_normalized_fold_keeps_rms_bounded() -> None:
    device = default_device()
    torch.manual_seed(518)
    encoder = SceneEncoder(32).to(device)
    # Compare degree 1 vs degree 20 on the same owner: degree normalization 1/sqrt(deg)
    # plus output_norm keeps row magnitudes tightly bounded regardless of fan-in.
    low_edges = (RecipeRelation(0, 1, "parameter", 0),)
    high_edges = tuple(RecipeRelation(0, i + 1, "parameter", i) for i in range(20))
    low_layout = SceneEncoding(2, None, None, low_edges)
    high_layout = SceneEncoding(21, None, None, high_edges)

    base = torch.randn((21, 32), device=device)
    low_tok, high_tok = _encode_tokens(encoder, (low_layout, high_layout), torch.cat((base[:2], base), dim=0))
    low_rms = torch.sqrt(torch.mean(low_tok[0] ** 2)).item()
    high_rms = torch.sqrt(torch.mean(high_tok[0] ** 2)).item()
    assert 0.5 < low_rms < 1.5
    assert 0.5 < high_rms < 1.5
    # Verify position modulation stays bounded even at large position indices.
    far_edges = (RecipeRelation(0, 1, "parameter", 10_000),)
    far_layout = SceneEncoding(2, None, None, far_edges)
    far_tok, = _encode_tokens(encoder, (far_layout,), base[:2])
    assert torch.all(torch.isfinite(far_tok)).item()
    far_rms = torch.sqrt(torch.mean(far_tok[0] ** 2)).item()
    assert 0.5 < far_rms < 1.5


def test_owner_tag_distinguishes_swapped_power_ownership() -> None:
    device = default_device()
    torch.manual_seed(519)
    encoder = SceneEncoder(16).to(device)
    # Two identical enemies (rows 0, 1) and two distinct powers (rows 2, 3).
    enemy = torch.randn((1, 16), device=device)
    powers = torch.randn((2, 16), device=device)
    rows = torch.cat((enemy, enemy, powers), dim=0)

    # Binding A: enemy 0 owns power 2, enemy 1 owns power 3.
    bind_a = SceneEncoding(4, None, None, (), _owner_tags=((0, 0, 12, -1), (1, 1, 12, -1), (2, 0, 13, -1), (3, 1, 13, -1)))
    # Binding B: enemy 0 owns power 3, enemy 1 owns power 2.
    bind_b = SceneEncoding(4, None, None, (), _owner_tags=((0, 0, 12, -1), (1, 1, 12, -1), (2, 1, 13, -1), (3, 0, 13, -1)))
    tok_a, tok_b = _encode_tokens(encoder, (bind_a, bind_b), torch.cat((rows, rows), dim=0))
    # Swapping ownership changes power representations via owner_tag.
    assert not torch.allclose(tok_a[2], tok_b[2], atol=1e-4)
    assert not torch.allclose(tok_a[3], tok_b[3], atol=1e-4)
    # Furthermore, even if the two powers have IDENTICAL embeddings, their owner_tags
    # distinguish which enemy they belong to.
    same_powers = torch.cat((enemy, enemy, powers[:1], powers[:1]), dim=0)
    same_tok, = _encode_tokens(encoder, (bind_a,), same_powers)
    assert not torch.allclose(same_tok[2], same_tok[3], atol=1e-4)


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_typed_directed_owner_bindings_break_symmetry_and_preserve_order(device: torch.device, dtype: torch.dtype) -> None:
    torch.manual_seed(520)
    encoder = SceneEncoder(16).to(device)
    with torch.no_grad():
        encoder.owner_rel_scale.weight.normal_(0.0, 0.2)
        encoder.owner_rel_bias.weight.normal_(0.0, 0.2)
        encoder.owner_pos_weight.normal_(0.0, 0.2)

    base_row = torch.randn((1, 16), device=device).to(dtype)
    rows = base_row.repeat(3, 1)

    # 1. Direction asymmetry: owner (slot 20) vs child (slot 21) on identical rows produce distinct outputs.
    directed = SceneEncoding(3, None, None, (), _owner_tags=((0, 0, 20, -1), (1, 0, 21, -1)))
    tok_dir, = _encode_tokens(encoder, (directed,), rows)
    assert not torch.allclose(tok_dir[0].float(), tok_dir[1].float(), atol=1e-3)

    # 2. Relation-kind distinction: different relation kind slots on identical rows produce distinct outputs.
    other_kind = SceneEncoding(3, None, None, (), _owner_tags=((0, 0, 12, -1), (1, 0, 13, -1)))
    tok_kind, = _encode_tokens(encoder, (other_kind,), rows)
    assert not torch.allclose(tok_dir[1].float(), tok_kind[1].float(), atol=1e-3)

    # 3. Position order distinction (selected / known_draw_before): pos=0 vs pos=2 produce distinct outputs.
    ordered = SceneEncoding(3, None, None, (), _owner_tags=((0, 0, 18, -1), (1, 0, 19, 0), (2, 0, 19, 2)))
    tok_ord, = _encode_tokens(encoder, (ordered,), rows)
    assert not torch.allclose(tok_ord[1].float(), tok_ord[2].float(), atol=1e-3)

    # 4. Gradients flow into typed/directed relation parameters and leaf_folds.
    actor = SceneEncoding(
        row_count=5,
        input_rows=None,
        output_rows=(0, 1, 2),
        _folds=(RecipeRelation(0, 3, "intent", 0), RecipeRelation(0, 4, "parameter", 0)),
        _owner_tags=((0, 0, 18, -1), (1, 0, 19, 0), (2, 0, 19, 1)),
    )
    full_rows = torch.randn((5, 16), device=device).to(dtype)
    encoder.zero_grad()
    loss = torch.sum(_encode_tokens(encoder, (actor,), full_rows)[0].float() ** 2)
    assert torch.isfinite(loss).item()
    loss.backward()
    named = dict(encoder.named_parameters())
    for key in (
        "output_norm.weight", "owner_tag_weight", "owner_rel_scale.weight", "owner_rel_bias.weight",
        "owner_pos_weight", "fold_projection.weight", "fold_kind_scale.weight", "fold_kind_bias.weight",
    ):
        grad = named[key].grad
        assert grad is not None and torch.any(grad != 0).item(), key


def test_batched_scene_encoder_matches_separate_calls() -> None:
    device = default_device()
    torch.manual_seed(521)
    encoder = SceneEncoder(16).to(device)
    first = SceneEncoding(
        3, None, (0, 1),
        _folds=(RecipeRelation(0, 2, "intent", 0),),
        _owner_tags=((0, 0, 0, -1), (1, 0, 1, -1)),
    )
    second = SceneEncoding(
        4, None, None,
        _folds=(),
        _owner_tags=((1, 0, 2, -1), (2, 0, 3, 0)),
    )
    third = SceneEncoding(2, None, None, ())
    r1 = torch.randn((3, 16), device=device)
    r2 = torch.randn((4, 16), device=device)
    r3 = torch.randn((2, 16), device=device)
    batched = _encode_tokens(encoder, (first, second, third), torch.cat((r1, r2, r3), dim=0))
    for layout, rows, got in zip((first, second, third), (r1, r2, r3), batched, strict=True):
        expected, = _encode_tokens(encoder, (layout,), rows)
        np.testing.assert_allclose(got.detach().cpu().numpy(), expected.detach().cpu().numpy(), atol=1e-6)


def test_cold_pile_pooling_produces_fixed_slots_and_gradients() -> None:
    torch.manual_seed(606)
    encoder = SceneEncoder(width=16, heads=2)
    layout = SceneEncoding(
        row_count=7,
        input_rows=None,
        output_rows=(0, 1),
        _folds=(),
        _cold_groups=((0, (2, 3, 4)), (1, (5, 6))),
    )
    entities = torch.randn(7, 16, requires_grad=True)
    prepared = encoder.prepare([layout])
    keys, cold, _ = encoder.encode_scene_prepared(prepared, entities)
    assert keys.shape == (7, 16)
    assert cold.shape == (2 * encoder.cold_pool_slots, 16)
    loss = cold.pow(2).sum()
    loss.backward()
    assert entities.grad is not None and entities.grad[2:].abs().sum().item() > 0
    assert encoder.cold_pool_queries.grad is not None and encoder.cold_pool_queries.grad.abs().sum().item() > 0
