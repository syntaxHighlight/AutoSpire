"""Transformer primitives shared by scene, action, and history models."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn

from kernels.mlx_scene_ffn import RMS_NORM_BF16_MAX_WIDTH, rms_norm_bf16, swiglu_bf16

type PackedAttention = Callable[[mx.array, mx.array, mx.array], mx.array]
type AffineParameters = tuple[mx.array, mx.array]
type NormParameters = tuple[mx.array] | AffineParameters
type PackedLayerParameters = tuple[
    mx.array, NormParameters, mx.array, NormParameters, AffineParameters, AffineParameters,
]
type PackedStackParameters = tuple[tuple[PackedLayerParameters, ...], NormParameters]


@dataclass(frozen=True, slots=True)
class PackedStackStructure:
    heads: int
    layer_epsilons: tuple[tuple[float, float], ...]
    final_epsilon: float
    swiglu: bool


def _affine(parameters: AffineParameters, inputs: mx.array) -> mx.array:
    weight, bias = parameters
    return mx.addmm(bias.astype(inputs.dtype), inputs, weight.astype(inputs.dtype).T)


def _norm_parameters(layer: nn.LayerNorm | nn.RMSNorm) -> NormParameters:
    return (layer.weight,) if isinstance(layer, nn.RMSNorm) else (layer.weight, layer.bias)


def _packed_norm(parameters: NormParameters, inputs: mx.array, epsilon: float) -> mx.array:
    inputs = inputs.astype(mx.float32)
    if len(parameters) == 1:
        return mx.fast.rms_norm(inputs, parameters[0], epsilon)
    weight, bias = parameters
    return mx.fast.layer_norm(inputs, weight, bias, epsilon)


def _feed_forward_activation(projected: mx.array, swiglu: bool) -> mx.array:
    if swiglu:
        gate, up = mx.split(projected, 2, axis=-1)
        return nn.silu(gate) * up
    return nn.gelu(projected)


def _packed_layer(
    tokens: mx.array, attention: PackedAttention, parameters: PackedLayerParameters,
    heads: int, epsilons: tuple[float, float], swiglu: bool, compute_dtype: mx.Dtype,
) -> mx.array:
    qkv, self_norm, attention_out, feed_forward_norm, feed_forward_in, feed_forward_out = parameters
    normalized = _packed_norm(self_norm, tokens, epsilons[0]).astype(compute_dtype)
    q, k, v = mx.split(normalized @ qkv.astype(compute_dtype), 3, axis=-1)
    length, width = tokens.shape
    attended = attention(q.reshape(length, heads, -1), k.reshape(length, heads, -1),
                         v.reshape(length, heads, -1)).reshape(length, width)
    tokens = tokens + attended @ attention_out.astype(attended.dtype).T
    fused_swiglu = swiglu and compute_dtype == mx.bfloat16
    if fused_swiglu and len(feed_forward_norm) == 1 and width <= RMS_NORM_BF16_MAX_WIDTH:
        normalized = rms_norm_bf16(tokens.astype(mx.float32), feed_forward_norm[0], epsilons[1])
    else:
        normalized = _packed_norm(feed_forward_norm, tokens, epsilons[1]).astype(compute_dtype)
    projected = _affine(feed_forward_in, normalized)
    activated = swiglu_bf16(projected) if fused_swiglu else _feed_forward_activation(projected, swiglu)
    return tokens + _affine(feed_forward_out, activated)


def packed_stack(
    tokens: mx.array, attention: PackedAttention, parameters: PackedStackParameters,
    structure: PackedStackStructure, *, normalize: bool = True, fp32_residuals: bool = False,
) -> mx.array:
    layers, final_norm = parameters
    compute_dtype = tokens.dtype
    if fp32_residuals:
        tokens = tokens.astype(mx.float32)
    for block, epsilons in zip(layers, structure.layer_epsilons, strict=True):
        tokens = _packed_layer(tokens, attention, block, structure.heads, epsilons, structure.swiglu, compute_dtype)
    return _packed_norm(final_norm, tokens, structure.final_epsilon).astype(tokens.dtype) if normalize else tokens


def policy_linear(layer: nn.Linear, inputs: mx.array) -> mx.array:
    """Use the activation dtype for projections and retain FP32 parameters."""
    if inputs.dtype == layer.weight.dtype:
        return layer(inputs)
    weight = layer.weight.astype(inputs.dtype).T
    if "bias" in layer:
        return mx.addmm(layer.bias.astype(inputs.dtype), inputs, weight)
    return inputs @ weight


def policy_norm(layer: nn.LayerNorm | nn.RMSNorm, inputs: mx.array) -> mx.array:
    return layer(inputs.astype(mx.float32)).astype(inputs.dtype)


def token_count(
    inputs: mx.array, width: int, name: str, *, allows_empty: bool = False
) -> int:
    if inputs.ndim != 2 or inputs.shape[1] != width or (not allows_empty and not inputs.shape[0]):
        label = "possibly empty" if allows_empty else "nonempty"
        raise ValueError(f"{name} requires a {label} [T,{width}] token matrix")
    if not mx.issubdtype(inputs.dtype, mx.floating):
        raise ValueError(f"{name} must have a floating-point dtype")
    return inputs.shape[0]


def feed_forward_width(width: int, heads: int, layers: int, requested: int | None) -> int:
    if width <= 0 or heads <= 0 or width % heads or layers <= 0:
        raise ValueError("positive layer, width, and head counts required, with heads dividing width")
    if requested is None:
        return 4 * width
    if requested <= 0:
        raise ValueError("feed-forward width must be positive")
    return requested


def sinusoidal_positions(length: int, width: int, dtype: mx.Dtype, offset: int = 0) -> mx.array:
    pairs = (width + 1) // 2
    positions = mx.arange(offset, offset + length, dtype=mx.float32)[:, None]
    frequencies = mx.exp(mx.arange(pairs, dtype=mx.float32) * (-2 * math.log(10_000) / width))
    angles = positions * frequencies
    encoded = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(length, pairs * 2)
    return encoded[:, :width].astype(dtype)


def pad_tokens(tokens: mx.array, length: int) -> mx.array:
    missing = length - tokens.shape[0]
    return tokens if missing == 0 else mx.pad(tokens, [(0, missing), (0, 0)])


@dataclass(frozen=True, slots=True)
class AttentionCache:
    """Projected FP32 keys and values, both [batch, heads, positions, head width]."""

    keys: mx.array
    values: mx.array

    @property
    def count(self) -> int:
        return self.keys.shape[2]

    @property
    def bytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes


class PolicyAttention(nn.MultiHeadAttention):
    def _heads(self, projected: mx.array) -> mx.array:
        return mx.unflatten(projected, -1, (self.num_heads, -1)).transpose(0, 2, 1, 3)

    def _output(self, attended: mx.array, dtype: mx.Dtype) -> mx.array:
        merged = attended.transpose(0, 2, 1, 3).flatten(-2, -1)
        return policy_linear(self.out_proj, merged.astype(dtype))

    @staticmethod
    def _explicit_attention(
        queries: mx.array, keys: mx.array, values: mx.array, mask: mx.array | None
    ) -> mx.array:
        scores = (queries @ keys.transpose(0, 1, 3, 2)) / math.sqrt(queries.shape[-1])
        if mask is not None:
            scores = scores + mask.astype(scores.dtype)
        return mx.softmax(scores, axis=-1, precise=True) @ values

    def compute(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        mask: mx.array | None = None,
        causal: bool = False,
    ) -> mx.array:
        if causal:
            mask = self.create_additive_causal_mask(queries.shape[1], dtype=mx.float32)
        if queries.dtype == mx.float32:
            return super().__call__(queries, keys, values, mask=mask)
        return self.compute_projected(
            policy_linear(self.query_proj, queries),
            policy_linear(self.key_proj, keys),
            policy_linear(self.value_proj, values),
            mask=mask,
        )

    def compute_projected(
        self, queries: mx.array, keys: mx.array, values: mx.array, *, mask: mx.array | None
    ) -> mx.array:
        # Small BF16 query batches use FP32 arithmetic and the same
        # differentiable path for teacher forcing and sampling.
        q = self._heads(queries).astype(mx.float32)
        k = self._heads(keys).astype(mx.float32)
        v = self._heads(values).astype(mx.float32)
        return self._output(self._explicit_attention(q, k, v, mask), queries.dtype)

    def relation_attention(self, tokens: mx.array, bias: mx.array) -> mx.array:
        # The fused SDPA backward does not differentiate an additive mask.
        q = self._heads(self.query_proj(tokens))
        k = self._heads(self.key_proj(tokens))
        v = self._heads(self.value_proj(tokens))
        attended = self._explicit_attention(q, k, v, bias).transpose(0, 2, 1, 3)
        return self.out_proj(attended.flatten(-2, -1))

    def extend_causal(
        self, tokens: mx.array, prefix: AttentionCache | None
    ) -> tuple[mx.array, AttentionCache]:
        q = self._heads(policy_linear(self.query_proj, tokens)).astype(mx.float32)
        k = self._heads(policy_linear(self.key_proj, tokens)).astype(mx.float32)
        v = self._heads(policy_linear(self.value_proj, tokens)).astype(mx.float32)
        offset = 0
        if prefix is not None:
            offset = prefix.count
            k = mx.concatenate([prefix.keys, k], axis=2)
            v = mx.concatenate([prefix.values, v], axis=2)
        cache = AttentionCache(k, v)
        mask = None
        if tokens.shape[1] > 1:
            rows = mx.arange(offset, cache.count)[:, None]
            cols = mx.arange(cache.count)[None, :]
            mask = (rows < cols).astype(mx.float32) * mx.finfo(mx.float32).min
        if tokens.dtype == mx.float32:
            output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=math.sqrt(1 / q.shape[-1]), mask=mask
            )
        else:
            output = self._explicit_attention(q, k, v, mask)
        return self._output(output, tokens.dtype), cache


class MemoryAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.attention = PolicyAttention(width, heads)

    def __call__(self, tokens: mx.array, memory: mx.array) -> mx.array:
        return tokens + self.attention.compute(policy_norm(self.query_norm, tokens), memory, memory)


class TransformerLayer(nn.Module):
    def __init__(
        self, width: int, heads: int, hidden: int, *, attends_to_memory: bool, swiglu: bool, rms_norm: bool = False,
    ) -> None:
        super().__init__()
        normalization = nn.RMSNorm if rms_norm else nn.LayerNorm
        self.self_norm = normalization(width)
        self.self_attention = PolicyAttention(width, heads)
        self.memory_attention = MemoryAttention(width, heads) if attends_to_memory else None
        self.feed_forward_norm = normalization(width)
        self.swiglu = swiglu
        self.feed_forward_in = nn.Linear(width, 2 * hidden if swiglu else hidden)
        self.feed_forward_out = nn.Linear(hidden, width)

    def _feed_forward(self, tokens: mx.array) -> mx.array:
        normalized = policy_norm(self.feed_forward_norm, tokens)
        activated = _feed_forward_activation(policy_linear(self.feed_forward_in, normalized), self.swiglu)
        return tokens + policy_linear(self.feed_forward_out, activated)

    def __call__(
        self, tokens: mx.array, *, causal: bool, relation_bias: mx.array | None, memory: mx.array | None
    ) -> mx.array:
        normalized = policy_norm(self.self_norm, tokens)
        if relation_bias is None:
            attended = self.self_attention.compute(normalized, normalized, normalized, causal=causal)
        else:
            attended = self.self_attention.relation_attention(normalized, relation_bias)
        tokens = tokens + attended
        if self.memory_attention is not None and memory is not None:
            tokens = self.memory_attention(tokens, memory)
        return self._feed_forward(tokens)

    def fused_projection(self, dtype: mx.Dtype) -> mx.array:
        attention = self.self_attention
        return mx.concatenate(
            [layer.weight.astype(dtype) for layer in (attention.query_proj, attention.key_proj, attention.value_proj)]
        ).T

    def packed_parameters(self, qkv_projection: mx.array) -> PackedLayerParameters:
        return (qkv_projection, _norm_parameters(self.self_norm),
                self.self_attention.out_proj.weight,
                _norm_parameters(self.feed_forward_norm),
                (self.feed_forward_in.weight, self.feed_forward_in.bias),
                (self.feed_forward_out.weight, self.feed_forward_out.bias))

    def extend_causal(self, tokens: mx.array, prefix: AttentionCache | None) -> tuple[mx.array, AttentionCache]:
        attended, cache = self.self_attention.extend_causal(policy_norm(self.self_norm, tokens), prefix)
        return self._feed_forward(tokens + attended), cache


class TransformerStack(nn.Module):
    def __init__(self, width: int, heads: int, layers: int, hidden: int, *,
                 causal: bool, attends_to_memory: bool = False, swiglu: bool = False,
                 rms_norm: bool = False) -> None:
        super().__init__()
        self.blocks = [
            TransformerLayer(width, heads, hidden, attends_to_memory=attends_to_memory,
                             swiglu=swiglu, rms_norm=rms_norm)
            for _ in range(layers)
        ]
        self.final_norm = nn.RMSNorm(width) if rms_norm else nn.LayerNorm(width)
        self.causal = causal

    def __call__(
        self, tokens: mx.array, *, memory: mx.array | None = None, relation_bias: mx.array | None = None
    ) -> mx.array:
        for block in self.blocks:
            tokens = block(tokens, causal=self.causal, relation_bias=relation_bias, memory=memory)
        return policy_norm(self.final_norm, tokens)

    def packed(
        self, tokens: mx.array, attention: PackedAttention, projections: Sequence[mx.array]
    ) -> mx.array:
        return packed_stack(tokens, attention, self.packed_parameters(projections), self.packed_structure())

    def packed_parameters(self, projections: Sequence[mx.array]) -> PackedStackParameters:
        return (tuple(block.packed_parameters(projection)
                      for block, projection in zip(self.blocks, projections, strict=True)),
                _norm_parameters(self.final_norm))

    def packed_structure(self) -> PackedStackStructure:
        return PackedStackStructure(
            self.blocks[0].self_attention.num_heads,
            tuple((block.self_norm.eps, block.feed_forward_norm.eps) for block in self.blocks),
            self.final_norm.eps,
            self.blocks[0].swiglu,
        )

    def extend_causal(
        self, tokens: mx.array, prefix: Sequence[AttentionCache] | None
    ) -> tuple[mx.array, tuple[AttentionCache, ...]]:
        caches: list[AttentionCache] = []
        for index, block in enumerate(self.blocks):
            tokens, cache = block.extend_causal(tokens, None if prefix is None else prefix[index])
            caches.append(cache)
        return policy_norm(self.final_norm, tokens)[0, -1], tuple(caches)
