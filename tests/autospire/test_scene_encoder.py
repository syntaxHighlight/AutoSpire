from collections.abc import Sequence

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from autospire.mlx_model.recipe_embedding import split_packed_rows
from autospire.mlx_model.scene_encoder import SceneEncoder
from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding, SceneLayout

pytestmark = pytest.mark.metal


def _encode_tokens(encoder: SceneEncoder, layouts: Sequence[SceneEncoding], entities: mx.array) -> list[mx.array]:
    encoded, starts = encoder.encode_raw(layouts, entities)
    keys = split_packed_rows(encoded, starts)
    return [
        rows if layout.output_rows is None else rows[mx.array(np.asarray(layout.output_rows, dtype=np.int32))]
        for layout, rows in zip(layouts, keys, strict=True)
    ]


def test_degree_normalized_fold_and_bidirectional_relations_keep_rms_bounded() -> None:
    mx.random.seed(518)
    encoder = SceneEncoder(32, {"power": 0, "parameter": 1})
    # Compare degree 1 vs degree 20 on the same owner: degree normalization 1/sqrt(deg)
    # plus output_norm keeps row magnitudes tightly bounded regardless of fan-in.
    low_edges = (RecipeRelation(0, 1, "power", 0),)
    high_edges = tuple(RecipeRelation(0, i + 1, "power", i) for i in range(20))
    low_layout = SceneEncoding(2, None, None, (), low_edges)
    high_layout = SceneEncoding(21, None, None, (), high_edges)

    base = mx.random.normal((21, 32))
    low_tok, high_tok = _encode_tokens(encoder, (low_layout, high_layout), mx.concatenate((base[:2], base)))
    low_rms = mx.sqrt(mx.mean(mx.square(low_tok[0]))).item()
    high_rms = mx.sqrt(mx.mean(mx.square(high_tok[0]))).item()
    assert 0.5 < low_rms < 1.5
    assert 0.5 < high_rms < 1.5
    # Verify position modulation stays bounded even at large position indices.
    far_edges = (RecipeRelation(0, 1, "power", 10_000),)
    far_layout = SceneEncoding(2, None, None, (), far_edges)
    far_tok, = _encode_tokens(encoder, (far_layout,), base[:2])
    assert mx.all(mx.isfinite(far_tok)).item()
    far_rms = mx.sqrt(mx.mean(mx.square(far_tok[0]))).item()
    assert 0.5 < far_rms < 1.5


def test_owner_tag_and_bidirectional_relations_distinguish_swapped_power_ownership() -> None:
    mx.random.seed(519)
    encoder = SceneEncoder(16, {"power": 0})
    # Two identical enemies (rows 0, 1) and two distinct powers (rows 2, 3).
    enemy = mx.random.normal((1, 16))
    powers = mx.random.normal((2, 16))
    rows = mx.concatenate((enemy, enemy, powers))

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
    tok_a, tok_b = _encode_tokens(encoder, (bind_a, bind_b), mx.concatenate((rows, rows)))
    # Swapping ownership changes both enemy representations and power representations.
    assert not mx.allclose(tok_a[0], tok_b[0], atol=1e-4).item()
    assert not mx.allclose(tok_a[1], tok_b[1], atol=1e-4).item()
    assert not mx.allclose(tok_a[2], tok_b[2], atol=1e-4).item()
    assert not mx.allclose(tok_a[3], tok_b[3], atol=1e-4).item()
    # Furthermore, even if the two powers have IDENTICAL embeddings, their owner_tags
    # distinguish which enemy they belong to.
    same_powers = mx.concatenate((enemy, enemy, powers[:1], powers[:1]))
    same_tok, = _encode_tokens(encoder, (bind_a,), same_powers)
    assert not mx.allclose(same_tok[2], same_tok[3], atol=1e-4).item()


@pytest.mark.parametrize("device", [mx.gpu, mx.cpu])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_multihop_map_propagation_and_target_encoding_parity(device: mx.DeviceType, dtype: mx.Dtype) -> None:
    with mx.stream(device):
        mx.random.seed(520)
        encoder = SceneEncoder(16, {"power": 0, "intent": 1, "parameter": 2})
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
        rows = mx.random.normal((8, 16)).astype(dtype)
        # Change only leaf node 4 at hop 3: with map_hops=3, root node 1 must feel it.
        altered = rows.at[4].add(mx.ones((16,), dtype=dtype) * 2.0)

        tok_base, = _encode_tokens(encoder, (actor,), rows)
        tok_alt, = _encode_tokens(encoder, (actor,), altered)
        assert not mx.allclose(tok_base[1], tok_alt[1], atol=1e-3).item()

        # Packed target encodings must match the corresponding rows of full actor encoding.
        assert target_node.input_rows is not None and target_player.input_rows is not None
        node_rows = rows[mx.array(target_node.input_rows)]
        player_rows = rows[mx.array(target_player.input_rows)]
        full_tok, sparse_node, sparse_player = _encode_tokens(
            encoder, (actor, target_node, target_player), mx.concatenate((rows, node_rows, player_rows)),
        )
        atol = 1e-5 if dtype == mx.float32 else 0.015
        assert mx.allclose(full_tok[1:2], sparse_node, atol=atol).item()
        assert mx.allclose(full_tok[0:1], sparse_player, atol=atol).item()

        # Gradients must flow into map_up, map_down, owner_tag_weight, leaf_folds, and output_norm.
        def objective(module: SceneEncoder) -> mx.array:
            return mx.sum(mx.square(_encode_tokens(module, (actor,), rows)[0].astype(mx.float32)))

        loss, grads = nn.value_and_grad(encoder, objective)(encoder)
        assert mx.isfinite(loss).item()
        for key in ("map_up", "map_down", "relation_source", "relation_target", "output_norm"):
            assert mx.any(grads[key]["weight"] != 0).item(), key
        assert mx.any(grads["owner_tag_weight"] != 0).item()
        assert mx.any(grads["reverse_relation_bias"] != 0).item()
        assert mx.any(grads["fold_projection"]["intent"]["weight"] != 0).item()


def test_batched_scene_encoder_matches_separate_calls() -> None:
    mx.random.seed(521)
    encoder = SceneEncoder(16, {"power": 0, "candidate": 1})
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
    r1 = mx.random.normal((3, 16))
    r2 = mx.random.normal((4, 16))
    r3 = mx.random.normal((2, 16))
    batched = _encode_tokens(encoder, (first, second, third), mx.concatenate((r1, r2, r3)))
    for layout, rows, got in zip((first, second, third), (r1, r2, r3), batched, strict=True):
        expected, = _encode_tokens(encoder, (layout,), rows)
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1e-6)
