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
@torch.inference_mode()
def test_static_entity_encoder_matches_projected_recipes(device: str, weighted: bool) -> None:
    torch.manual_seed(173)
    model = EntityRecipeEncoder(
        13, 64, embedding_width=32, embedding_precision="bfloat16", embedding_normalization="rmsnorm",
    ).to(device)
    model.refresh_frozen_weights()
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
@pytest.mark.parametrize("dtype,width", [(torch.float32, 67), (torch.bfloat16, 256)])
@pytest.mark.parametrize("weighted", [False, True])
@torch.inference_mode()
def test_triton_embedding_bag_matches_sum(dtype: torch.dtype, width: int, weighted: bool) -> None:
    from kernels._triton_embedding import embedding_bag

    torch.manual_seed(761)
    weight = torch.randn(17, width, device="cuda", dtype=dtype)
    indices = torch.randint(17, (320,), device="cuda", dtype=torch.int32)
    coefficients = torch.randn(320, device="cuda") if weighted else None
    offsets = torch.tensor([0, 0, 1, 4, 4, 277, 277, 277], device="cuda", dtype=torch.int32)
    out = torch.full((7, width), torch.nan, device="cuda", dtype=dtype)
    expected = F.embedding_bag(
        indices[:277], weight, offsets, mode="sum", include_last_offset=True,
        per_sample_weights=None if coefficients is None else coefficients[:277].to(dtype),
    )
    actual = embedding_bag(indices, weight, offsets, coefficients, out=out)
    assert actual is out
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual[[0, 3, 5, 6]]) == 0
    assert embedding_bag(indices[:0], weight, offsets[:1]).shape == (0, width)
    assert torch.count_nonzero(embedding_bag(indices[:0], weight, offsets[:2])) == 0


@_CUDA
@torch.inference_mode()
def test_embedding_graph_refreshes_terms_boundaries_and_frozen_weight() -> None:
    model = EntityRecipeEncoder(13, 32, torch.bfloat16).cuda()
    model.refresh_frozen_weights()
    indices = torch.tensor([1, 2, 3, 0], device="cuda")
    offsets = torch.tensor([0, 3, 3, 3], device="cuda")
    coefficients = torch.ones(4, device="cuda")
    model.encode_static(indices, offsets, coefficients)
    graph = torch.cuda.CUDAGraph()
    with cuda_graph_capture(), torch.cuda.graph(graph):
        actual = model.encode_static(indices, offsets, coefficients)

    model.embedding.weight.neg_()
    model.refresh_frozen_weights()
    indices[3] = 7
    coefficients.mul_(0.5)
    offsets.copy_(torch.tensor([0, 0, 2, 4], device="cuda"))
    graph.replay()
    expected = F.embedding_bag(
        indices, model.embedding.weight.bfloat16(), offsets,
        mode="sum", include_last_offset=True, per_sample_weights=coefficients.bfloat16(),
    )
    torch.testing.assert_close(actual, expected)
    offsets.zero_()
    graph.replay()
    assert torch.count_nonzero(actual) == 0
