"""Differentiable compute casts for the policy's native linear and embedding layers.

Arrays stored on modules remain FP32 masters. Compute weights are graph-local
casts, so parameter updates and restored weights need no cache invalidation.
"""

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.utils import tree_unflatten

from encoding.mlx_embedding import ComputeEmbedding
from encoding.mlx_embedding import embedding_lookup as embedding_lookup
from encoding.mlx_embedding import embedding_weight as embedding_weight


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
