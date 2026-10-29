"""Differentiable compute casts for the policy's native linear and embedding layers.

Arrays stored on modules remain FP32 masters. Compute weights are graph-local
casts, so parameter updates and restored weights need no cache invalidation.
"""

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.utils import tree_unflatten


class ComputeLinear(Linear):
    def __init__(self, source: Linear, dtype: mx.Dtype) -> None:
        Module.__init__(self)  # type: ignore[no-untyped-call]  # Native Module lacks annotations.
        self.weight = source.weight
        if 'bias' in source:
            self.bias = source.bias
        self.compute_dtype = dtype

    def __call__(self, value: mx.array) -> mx.array:
        value = value.astype(self.compute_dtype)
        weight = self.weight.astype(self.compute_dtype)
        if 'bias' in self:
            return mx.addmm(self.bias.astype(self.compute_dtype), value, weight.T)
        return value @ weight.T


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


def configure_compute_layers(module: Module, dtype: mx.Dtype) -> None:
    """Adapt native matrix layers once, retaining parameter paths and ownership."""
    modules: list[tuple[str, Module]] = module.named_modules()  # type: ignore[no-untyped-call]
    replacements: list[tuple[str, Module]] = []
    for path, layer in modules:
        if isinstance(layer, (ComputeLinear, ComputeEmbedding)):
            layer.compute_dtype = dtype
        elif isinstance(layer, (Linear, Embedding)):
            adapted = ComputeLinear(layer, dtype) if isinstance(layer, Linear) else ComputeEmbedding(layer, dtype)
            trainable = layer.trainable_parameters()  # type: ignore[no-untyped-call]
            frozen = [name for name in ('weight', 'bias') if name in layer and name not in trainable]
            if frozen:
                adapted.freeze(keys=frozen)
            adapted.train(layer.training)
            replacements.append((path, adapted))
    if replacements:
        module.update_modules(tree_unflatten(replacements))
