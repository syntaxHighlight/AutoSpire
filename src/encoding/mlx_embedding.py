"""Native embedding lookup with graph-local casts and FP32 master adjoints."""

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding


class ComputeEmbedding(Embedding):
    def __init__(self, source: Embedding, dtype: mx.Dtype) -> None:
        Module.__init__(self)  # type: ignore[no-untyped-call]  # Native Module lacks annotations.
        self.weight = source.weight
        self.compute_dtype = dtype

    def __call__(self, indices: mx.array) -> mx.array:
        return embedding_lookup(self, indices)


def embedding_lookup(module: Embedding, indices: mx.array) -> mx.array:
    """Native gather with output casts, retaining FP32 master-table adjoints."""
    dtype = module.compute_dtype if isinstance(module, ComputeEmbedding) else module.weight.dtype
    return mx.take(module.weight, indices, axis=0).astype(dtype)


def embedding_weight(module: Embedding) -> mx.array:
    """Read complete tables in the same precision as indexed embedding calls."""
    dtype = module.compute_dtype if isinstance(module, ComputeEmbedding) else module.weight.dtype
    return module.weight.astype(dtype)

