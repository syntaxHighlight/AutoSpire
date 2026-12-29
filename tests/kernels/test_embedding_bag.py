"""Actor CSR buckets retain recipe semantics across replays."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from autospire.representation.packing import PreparedRecipeBatch
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from kernels.torch_device import cuda_graph_capture

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("weighted", [False, True])
def test_static_entity_encoder_matches_projected_recipes(device: str, weighted: bool) -> None:
    torch.manual_seed(173)
    model = EntityRecipeEncoder(
        13, 64, "bfloat16", numeric_symbol_ids=(2, 8),
    ).to(device)
    with torch.inference_mode():
        model.publish_compute_weights()
        indices = np.array([2, 7, 2, 1, 8], dtype=np.int64)
        offsets = np.array([0, 0, 3, 4, 4, 5], dtype=np.int64)
        weights = np.array([0.1, -0.7, 1.5, 0., -1.], dtype=np.float32) if weighted else None
        expected = model.encode_prepared(PreparedRecipeBatch((5,), indices, offsets, weights))
        actual = model.encode_static(
            torch.tensor(np.pad(indices, (0, 7)), device=device, dtype=torch.int32),
            torch.tensor(np.pad(offsets, (0, 3), mode="edge"), device=device, dtype=torch.int32),
            None if weights is None else torch.tensor(np.pad(weights, (0, 7), constant_values=np.nan), device=device),
        )
    torch.testing.assert_close(actual[:5], expected)
    assert torch.count_nonzero(actual[5:]) == 0


@_CUDA
def test_embedding_graph_refreshes_terms_boundaries_and_weights() -> None:
    model = EntityRecipeEncoder(13, 32, torch.bfloat16, numeric_symbol_ids=(2, 7)).cuda()
    with torch.inference_mode():
        model.publish_compute_weights()
        indices = torch.tensor([1, 2, 3, 0], device="cuda")
        offsets = torch.tensor([0, 3, 3, 3], device="cuda")
        coefficients = torch.ones(4, device="cuda")
        model.encode_static(indices, offsets, coefficients)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(graph):
            actual = model.encode_static(indices, offsets, coefficients)

        model.embedding.weight.neg_()
        model.publish_compute_weights()
        indices[3] = 7
        coefficients.mul_(0.5)
        offsets.copy_(torch.tensor([0, 0, 2, 4], device="cuda"))
        graph.replay()
        weight = model.embedding.weight
        is_num = model.numeric_mask[indices].to(weight.dtype)
        disc = F.embedding_bag(
            indices, weight, offsets, mode="sum", include_last_offset=True,
            per_sample_weights=coefficients * (1.0 - is_num),
        )
        num = F.embedding_bag(
            indices, weight, offsets, mode="sum", include_last_offset=True,
            per_sample_weights=coefficients * is_num,
        )
        expected = model._apply_entity_ffn(model._combine_and_normalize(disc.bfloat16(), num.bfloat16()))
        torch.testing.assert_close(actual, expected)
        offsets.zero_()
        graph.replay()
        assert torch.count_nonzero(actual) == 0


@_CUDA
def test_frozen_cuda_bags_round_after_weighted_sum_like_training() -> None:
    torch.manual_seed(1241)
    model = EntityRecipeEncoder(17, 64, torch.bfloat16, numeric_symbol_ids=(1, 7)).cuda()
    indices = np.array([1, 2, 2, 7, 8, 9, 4, 7, 1, 6], dtype=np.int64)
    offsets = np.array([0, 3, 3, 6, 10], dtype=np.int64)
    weights = np.array([1.003, 2.01, -1.99, 0.09, 1.1, 1.33, -0.6, 1.27, 0.9, 0.42], dtype=np.float32)
    batch = PreparedRecipeBatch((4,), indices, offsets, weights)
    expected = model.encode_prepared(batch)
    assert expected.requires_grad
    with torch.inference_mode():
        model.publish_compute_weights()
        eager = model.encode_prepared(batch)
        static = model.encode_static(*(torch.tensor(a, device="cuda") for a in (indices, offsets, weights)))
    torch.testing.assert_close(eager, expected, rtol=0, atol=0)
    torch.testing.assert_close(static, expected, rtol=0, atol=0)
