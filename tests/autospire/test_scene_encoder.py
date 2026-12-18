from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.torch_model.recipe_embedding import split_packed_rows
from autospire.torch_model.scene_encoder import SceneEncoder
from kernels.torch_device import default_device


def _encode_tokens(encoder: SceneEncoder, layouts: Sequence[SceneEncoding], entities: torch.Tensor) -> list[torch.Tensor]:
    encoded, starts = encoder.encode_raw(layouts, entities)
    keys = split_packed_rows(encoded, starts)
    device = entities.device
    return [
        rows if layout.output_rows is None else rows[torch.as_tensor(np.asarray(layout.output_rows, dtype=np.int64), device=device)]
        for layout, rows in zip(layouts, keys, strict=True)
    ]


def test_degree_normalized_fold_and_bidirectional_relations_keep_rms_bounded() -> None:
    device = default_device()
    torch.manual_seed(518)
    encoder = SceneEncoder(32, {"power": 0, "parameter": 1}).to(device)
    # Compare degree 1 vs degree 20 on the same owner: degree normalization 1/sqrt(deg)
    # plus output_norm keeps row magnitudes tightly bounded regardless of fan-in.
    low_edges = (RecipeRelation(0, 1, "power", 0),)
    high_edges = tuple(RecipeRelation(0, i + 1, "power", i) for i in range(20))
    low_layout = SceneEncoding(2, None, None, (), low_edges)
    high_layout = SceneEncoding(21, None, None, (), high_edges)

    base = torch.randn((21, 32), device=device)
    low_tok, high_tok = _encode_tokens(encoder, (low_layout, high_layout), torch.cat((base[:2], base), dim=0))
    low_rms = torch.sqrt(torch.mean(low_tok[0] ** 2)).item()
    high_rms = torch.sqrt(torch.mean(high_tok[0] ** 2)).item()
    assert 0.5 < low_rms < 1.5
    assert 0.5 < high_rms < 1.5
    # Verify position modulation stays bounded even at large position indices.
    far_edges = (RecipeRelation(0, 1, "power", 10_000),)
    far_layout = SceneEncoding(2, None, None, (), far_edges)
    far_tok, = _encode_tokens(encoder, (far_layout,), base[:2])
    assert torch.all(torch.isfinite(far_tok)).item()
    far_rms = torch.sqrt(torch.mean(far_tok[0] ** 2)).item()
    assert 0.5 < far_rms < 1.5


def test_owner_tag_and_bidirectional_relations_distinguish_swapped_power_ownership() -> None:
    device = default_device()
    torch.manual_seed(519)
    encoder = SceneEncoder(16, {"power": 0}).to(device)
    # Two identical enemies (rows 0, 1) and two distinct powers (rows 2, 3).
    enemy = torch.randn((1, 16), device=device)
    powers = torch.randn((2, 16), device=device)
    rows = torch.cat((enemy, enemy, powers), dim=0)

    # Binding A: enemy 0 owns power 2, enemy 1 owns power 3.
    bind_a = SceneEncoding(
        4, None, None, (),
        (RecipeRelation(0, 2, "power", 0), RecipeRelation(1, 3, "power", 0)),
        owner_tags=((0, 0), (1, 1), (2, 0), (3, 1)),
    )
    # Binding B: enemy 0 owns power 3, enemy 1 owns power 2.
    bind_b = SceneEncoding(
        4, None, None, (),
        (RecipeRelation(0, 3, "power", 0), RecipeRelation(1, 2, "power", 0)),
        owner_tags=((0, 0), (1, 1), (2, 1), (3, 0)),
    )
    tok_a, tok_b = _encode_tokens(encoder, (bind_a, bind_b), torch.cat((rows, rows), dim=0))
    # Swapping ownership changes both enemy representations and power representations.
    assert not torch.allclose(tok_a[0], tok_b[0], atol=1e-4)
    assert not torch.allclose(tok_a[1], tok_b[1], atol=1e-4)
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
def test_multihop_map_propagation_and_target_encoding_parity(device: torch.device, dtype: torch.dtype) -> None:
    torch.manual_seed(520)
    encoder = SceneEncoder(16, {"power": 0, "intent": 1, "parameter": 2}).to(device)
    # Chain of 4 map nodes: 1 -> 2 -> 3 -> 4, node 0 (player), plus unrelated row 7.
    edges = ((1, 2), (2, 3), (3, 4))
    layout = SceneLayout(
        row_count=8,
        retained=(0, 1, 2, 3, 4, 7),
        positions=(0, 1, 2, 3, 4, -1, -1, 5),
        folds=((RecipeRelation(0, 5, "intent", 0), RecipeRelation(0, 6, "parameter", 0)),),
        relations=(RecipeRelation(0, 1, "power", 0),),
        owner_tags=((0, 0), (1, 0)),
        map_edges=edges,
        map_hops=3,
    )
    actor = layout.actor_encoding()
    target_node = layout.target_encoding((1,))
    target_player = layout.target_encoding((0,))
    rows = torch.randn((8, 16), device=device).to(dtype)
    # Change only leaf node 4 at hop 3: with map_hops=3, root node 1 must feel it.
    altered = rows.clone()
    altered[4] = altered[4] + torch.ones((16,), dtype=dtype, device=device) * 2.0

    tok_base, = _encode_tokens(encoder, (actor,), rows)
    tok_alt, = _encode_tokens(encoder, (actor,), altered)
    assert not torch.allclose(tok_base[1].float(), tok_alt[1].float(), atol=1e-3)

    # Packed target encodings must match the corresponding rows of full actor encoding.
    assert target_node.input_rows is not None and target_player.input_rows is not None
    node_rows = rows[torch.tensor(target_node.input_rows, dtype=torch.long, device=device)]
    player_rows = rows[torch.tensor(target_player.input_rows, dtype=torch.long, device=device)]
    full_tok, sparse_node, sparse_player = _encode_tokens(
        encoder, (actor, target_node, target_player), torch.cat((rows, node_rows, player_rows), dim=0),
    )
    atol = 1e-5 if dtype == torch.float32 else 0.015
    assert torch.allclose(full_tok[1:2].float(), sparse_node.float(), atol=atol)
    assert torch.allclose(full_tok[0:1].float(), sparse_player.float(), atol=atol)

    # Gradients must flow into map_up, map_down, owner_tag_weight, leaf_folds, and output_norm.
    encoder.zero_grad()
    loss = torch.sum(_encode_tokens(encoder, (actor,), rows)[0].float() ** 2)
    assert torch.isfinite(loss).item()
    loss.backward()
    named = dict(encoder.named_parameters())
    for key in (
        "map_up.weight", "map_down.weight", "relation_source.weight", "relation_target.weight",
        "output_norm.weight", "owner_tag_weight", "reverse_relation_bias",
        "fold_projection.weight", "fold_kind_scale.weight", "fold_kind_bias.weight",
    ):
        grad = named[key].grad
        assert grad is not None and torch.any(grad != 0).item(), key


def test_batched_scene_encoder_matches_separate_calls() -> None:
    device = default_device()
    torch.manual_seed(521)
    encoder = SceneEncoder(16, {"power": 0, "candidate": 1}).to(device)
    first = SceneEncoding(
        3, None, (0, 1),
        folds=((RecipeRelation(0, 2, "intent", 0),),),
        relations=(RecipeRelation(0, 1, "power", 0),),
        owner_tags=((0, 0), (1, 0)),
    )
    second = SceneEncoding(
        4, None, None,
        folds=(),
        relations=(RecipeRelation(0, 1, "candidate", 0),),
        map_edges=((1, 2), (2, 3)),
        map_hops=2,
    )
    third = SceneEncoding(2, None, None, (), ())
    r1 = torch.randn((3, 16), device=device)
    r2 = torch.randn((4, 16), device=device)
    r3 = torch.randn((2, 16), device=device)
    batched = _encode_tokens(encoder, (first, second, third), torch.cat((r1, r2, r3), dim=0))
    for layout, rows, got in zip((first, second, third), (r1, r2, r3), batched, strict=True):
        expected, = _encode_tokens(encoder, (layout,), rows)
        np.testing.assert_allclose(got.detach().cpu().numpy(), expected.detach().cpu().numpy(), atol=1e-6)


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_sparse_training_map_keeps_dense_rows_and_gradients(device: torch.device) -> None:
    torch.manual_seed(923)
    encoder = SceneEncoder(32, {"power": 0}).to(device)
    layouts = (
        SceneEncoding(19, None, None, (), (), map_edges=((1, 5), (2, 5)), map_hops=1),
        SceneEncoding(25, None, None, (), (RecipeRelation(1, 3, "power", None),)),
        SceneEncoding(28, None, None, (), (), map_edges=((1, 8), (8, 9), (9, 12)), map_hops=3),
    )
    inputs = torch.randn(72, 32, device=device, requires_grad=True)
    weights = torch.randn_like(inputs)
    params = inputs, encoder.map_up.weight, encoder.map_down.weight
    dense = encoder.prepare(layouts)
    sparse = encoder.prepare_training(layouts)
    assert sparse.map_rows is not None and sparse.lengths[sparse.map_rows] == 7
    expected, starts = encoder.encode_prepared(dense, inputs)
    actual, packed_starts = encoder.encode_prepared(sparse, inputs)
    assert starts == packed_starts
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, params, weights), torch.autograd.grad(expected, params, weights))
