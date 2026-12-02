from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from autospire.mlx_model.recipe_embedding import EntityRecipeEncoder
from autospire.recipes import RecipeRows

pytestmark = pytest.mark.metal


def test_weighted_projection_uses_embedding_precision_and_trains_both_weights() -> None:
    encoder = EntityRecipeEncoder(2, 3, mx.bfloat16, embedding_width=2, embedding_precision="float32")
    encoder.embedding.weight = mx.array([[1.001953125, 1.0], [1.0, 1.0]])
    assert encoder.projection is not None
    encoder.projection.weight = mx.array([[1.0, 0.5], [-1.0, 2.0], [2.0, -1.0]])
    rows = RecipeRows(3, np.array([0, 2, 2, 4], dtype=np.uint32), np.array([0, 1, 0, 1], dtype=np.uint32),
                      np.array([1.0, -1.0, 2.0, -0.5], dtype=np.float32))

    values = encoder(rows)
    assert encoder.width == 3 and values.dtype == encoder.compute_dtype == mx.bfloat16
    assert encoder.embedding.weight.shape == (2, 2)
    assert values.tolist() == [[1 / 512, -1 / 512, 1 / 256], [0.0] * 3, [2.25, 1.5, 1.5078125]]

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return model(rows)[0].astype(mx.float32).sum()

    _, gradients = nn.value_and_grad(encoder, loss)(encoder)
    assert gradients["embedding"]["weight"].tolist() == [[2.0, 1.5], [-2.0, -1.5]]
    assert gradients["projection"]["weight"].tolist() == [[1 / 512, 0.0]] * 3


def test_embedding_rms_normalizes_projected_rows_and_preserves_empty_rows() -> None:
    encoder = EntityRecipeEncoder(2, 4, mx.float32, embedding_width=2, embedding_precision="bfloat16",
                                  embedding_normalization="rmsnorm")
    encoder.embedding.weight = mx.array([[1.001953125, 2.0], [-1.0, 0.0]])
    assert encoder.projection is not None and encoder.normalization is not None
    encoder.projection.weight = mx.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    encoder.normalization.weight = mx.array([1.0, 0.5, 1.0, 1.0])
    rows = RecipeRows(2, np.array([0, 2, 2], dtype=np.uint32), np.array([0, 1], dtype=np.uint32),
                      np.array([2.0, -1.0], dtype=np.float32))
    all_empty = encoder.prepare_batch(())
    assert encoder.embedding_compute_dtype == mx.bfloat16
    assert encoder.encode_prepared(all_empty).shape == (0, 4)
    assert encoder.encode_prepared(all_empty).dtype == mx.float32

    values = encoder(rows)
    assert values.dtype == mx.float32
    expected = mx.array([3.0, 2.0, 0.0, 0.0]) / np.sqrt(6.25 + encoder.normalization.eps)
    assert values.tolist() == [expected.astype(mx.bfloat16).tolist(), [0.0] * 4]

    def loss(model: EntityRecipeEncoder) -> mx.array:
        return model(rows).sum()

    _, gradients = nn.value_and_grad(encoder, loss)(encoder)
    assert all(mx.any(gradients[name]["weight"] != 0).item() for name in ("embedding", "projection", "normalization"))


def test_explicit_embedding_defaults_preserve_weights_and_output() -> None:
    mx.random.seed(83)
    default = EntityRecipeEncoder(3, 4, "bfloat16")
    mx.random.seed(83)
    explicit = EntityRecipeEncoder(3, 4, "bfloat16", embedding_width=4, embedding_precision="bfloat16",
                                   embedding_normalization="none")
    rows = RecipeRows(1, np.array([0, 2], dtype=np.uint32), np.array([0, 2], dtype=np.uint32),
                      np.array([0.5, 1.5], dtype=np.float32))
    assert list(default.parameters()) == list(explicit.parameters()) == ["embedding"]
    assert mx.array_equal(default.embedding.weight, explicit.embedding.weight).item()
    assert mx.array_equal(default(rows), explicit(rows)).item()
