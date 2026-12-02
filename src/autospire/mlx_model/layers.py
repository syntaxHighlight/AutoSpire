"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import mlx.core as mx
from mlx import nn

from autospire.config import default_feed_forward_width
from kernels.mlx_scene_attention import packed_scene_attention
from kernels.mlx_scene_ffn import RMS_NORM_BF16_MAX_WIDTH, rms_norm_bf16, swiglu_bf16

type PackedAttention = Callable[[mx.array, mx.array, mx.array], mx.array]
type AffineParameters = tuple[mx.array, mx.array]
type NormParameters = tuple[mx.array]
type PackedLayerParameters = tuple[
    mx.array, NormParameters, mx.array, NormParameters, AffineParameters, AffineParameters,
]
type PackedStackParameters = tuple[tuple[PackedLayerParameters, ...], NormParameters]


@dataclass(frozen=True, slots=True)
class PackedStackStructure:
    heads: int
    layer_epsilons: tuple[tuple[float, float], ...]
    final_epsilon: float


@dataclass(frozen=True, slots=True)
class PackedReadout:
    rows: mx.array
    attention: PackedAttention


def packed_readout_rows(
    starts: tuple[int, ...], rows: Sequence[Sequence[int]],
) -> tuple[mx.array, tuple[int, ...]]:
    positions = [start + row for start, selected in zip(starts[:-1], rows, strict=True) for row in selected]
    return mx.array(positions, dtype=mx.int32), tuple(accumulate(map(len, rows), initial=0))


def uses_packed_scene_attention(head_width: int) -> bool:
    return mx.default_device().type == mx.gpu and head_width in range(8, 65, 8)


def packed_self_attention(offsets: mx.array, starts: tuple[int, ...], *, use_metal: bool) -> PackedAttention:
    if use_metal:
        def tiled(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
            return packed_scene_attention(q, k, v, offsets)
        return tiled

    def native(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        outputs = []
        for start, stop in pairwise(starts):
            inputs = [values[start:stop].transpose(1, 0, 2)[None] for values in (q, k, v)]
            result = mx.fast.scaled_dot_product_attention(*inputs, scale=q.shape[-1] ** -0.5)
            outputs.append(result[0].transpose(1, 0, 2))
        return mx.pad(mx.concatenate(outputs), [(0, len(q) - starts[-1]), (0, 0), (0, 0)])
    return native


def _affine(parameters: AffineParameters, inputs: mx.array) -> mx.array:
    weight, bias = parameters
    return mx.addmm(bias.astype(inputs.dtype), inputs, weight.astype(inputs.dtype).T)


def _packed_norm(parameters: NormParameters, inputs: mx.array, epsilon: float) -> mx.array:
    return mx.fast.rms_norm(inputs.astype(mx.float32), parameters[0], epsilon)


def _swiglu(projected: mx.array) -> mx.array:
    gate, up = mx.split(projected, 2, axis=-1)
    return nn.silu(gate) * up


def _packed_layer(
    tokens: mx.array, attention: PackedAttention, parameters: PackedLayerParameters,
    heads: int, epsilons: tuple[float, float], compute_dtype: mx.Dtype, rows: mx.array | None = None,
) -> mx.array:
    qkv, self_norm, attention_out, feed_forward_norm, feed_forward_in, feed_forward_out = parameters
    normalized = _packed_norm(self_norm, tokens, epsilons[0])
    length, width = tokens.shape
    projection = qkv.astype(compute_dtype)
    if rows is None:
        q, k, v = mx.split(normalized.astype(compute_dtype) @ projection, 3, axis=-1)
    else:
        # Only these rows need an output. Every input row still participates as a key and value.
        q = normalized[rows].astype(compute_dtype) @ projection[:, :width]
        k, v = mx.split(normalized.astype(compute_dtype) @ projection[:, width:], 2, axis=-1)
        tokens = tokens[rows]
    attended = attention(q.reshape(len(q), heads, -1), k.reshape(length, heads, -1),
                         v.reshape(length, heads, -1)).reshape(len(q), width)
    tokens = tokens + attended @ attention_out.astype(attended.dtype).T
    fused_swiglu = compute_dtype == mx.bfloat16
    if fused_swiglu and width <= RMS_NORM_BF16_MAX_WIDTH:
        normalized = rms_norm_bf16(tokens.astype(mx.float32), feed_forward_norm[0], epsilons[1])
    else:
        normalized = _packed_norm(feed_forward_norm, tokens, epsilons[1]).astype(compute_dtype)
    projected = _affine(feed_forward_in, normalized)
    activated = swiglu_bf16(projected) if fused_swiglu else _swiglu(projected)
    return tokens + _affine(feed_forward_out, activated)


def packed_stack(
    tokens: mx.array, attention: PackedAttention, parameters: PackedStackParameters,
    structure: PackedStackStructure, *, normalize: bool = True, fp32_residuals: bool = False,
    layer_order: Sequence[int] | None = None, compute_dtype: mx.Dtype | None = None,
    readout: PackedReadout | None = None,
) -> mx.array:
    layers, final_norm = parameters
    if compute_dtype is None:
        compute_dtype = tokens.dtype
    if fp32_residuals:
        tokens = tokens.astype(mx.float32)
    order = range(len(layers)) if layer_order is None else layer_order
    for index in order if readout is None else order[:-1]:
        tokens = _packed_layer(tokens, attention, layers[index], structure.heads,
                               structure.layer_epsilons[index], compute_dtype)
    if readout is not None:
        index = order[-1]
        # Thin query and dense K/V projections meet again in the input gradient.
        # Keep that reduction and the small readout GEMMs in FP32 across batch shapes.
        tokens = _packed_layer(tokens, readout.attention, layers[index], structure.heads,
                               structure.layer_epsilons[index], mx.float32, readout.rows)
    return _packed_norm(final_norm, tokens, structure.final_epsilon).astype(tokens.dtype) if normalize else tokens


def policy_linear(layer: nn.Linear, inputs: mx.array) -> mx.array:
    """Use the activation dtype for projections and retain FP32 parameters."""
    if inputs.dtype == layer.weight.dtype:
        return layer(inputs)
    weight = layer.weight.astype(inputs.dtype).T
    if "bias" in layer:
        return mx.addmm(layer.bias.astype(inputs.dtype), inputs, weight)
    return inputs @ weight


def policy_norm(layer: nn.RMSNorm, inputs: mx.array) -> mx.array:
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
        return default_feed_forward_width(width)
    if requested <= 0:
        raise ValueError("feed-forward width must be positive")
    return requested


def sinusoidal_positions(length: int, width: int, dtype: mx.Dtype) -> mx.array:
    pairs = (width + 1) // 2
    positions = mx.arange(length, dtype=mx.float32)[:, None]
    frequencies = mx.exp(mx.arange(pairs, dtype=mx.float32) * (-2 * math.log(10_000) / width))
    angles = positions * frequencies
    encoded = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(length, pairs * 2)
    return encoded[:, :width].astype(dtype)


def pad_tokens(tokens: mx.array, length: int) -> mx.array:
    missing = length - tokens.shape[0]
    return tokens if missing == 0 else mx.pad(tokens, [(0, missing), (0, 0)])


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
    ) -> mx.array:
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


class MemoryAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.RMSNorm(width)
        self.attention = PolicyAttention(width, heads)

    def __call__(self, tokens: mx.array, memory: mx.array) -> mx.array:
        return tokens + self.attention.compute(policy_norm(self.query_norm, tokens), memory, memory)


class TransformerLayer(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, *, attends_to_memory: bool) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width)
        self.self_attention = PolicyAttention(width, heads)
        self.memory_attention = MemoryAttention(width, heads) if attends_to_memory else None
        self.feed_forward_norm = nn.RMSNorm(width)
        self.feed_forward_in = nn.Linear(width, 2 * hidden)
        self.feed_forward_out = nn.Linear(hidden, width)

    def __call__(
        self, tokens: mx.array, *, attention_mask: mx.array | None, relation_bias: mx.array | None,
        memory: mx.array | None,
    ) -> mx.array:
        normalized = policy_norm(self.self_norm, tokens)
        if relation_bias is None:
            attended = self.self_attention.compute(normalized, normalized, normalized, mask=attention_mask)
        else:
            attended = self.self_attention.relation_attention(normalized, relation_bias)
        tokens = tokens + attended
        if self.memory_attention is not None and memory is not None:
            tokens = self.memory_attention(tokens, memory)
        normalized = policy_norm(self.feed_forward_norm, tokens)
        activated = _swiglu(policy_linear(self.feed_forward_in, normalized))
        return tokens + policy_linear(self.feed_forward_out, activated)

    def fused_projection(self, dtype: mx.Dtype) -> mx.array:
        attention = self.self_attention
        return mx.concatenate(
            [layer.weight.astype(dtype) for layer in (attention.query_proj, attention.key_proj, attention.value_proj)]
        ).T

    def packed_parameters(self, qkv_projection: mx.array) -> PackedLayerParameters:
        return (qkv_projection, (self.self_norm.weight,),
                self.self_attention.out_proj.weight,
                (self.feed_forward_norm.weight,),
                (self.feed_forward_in.weight, self.feed_forward_in.bias),
                (self.feed_forward_out.weight, self.feed_forward_out.bias))


class TransformerStack(nn.Module):
    def __init__(
        self, width: int, heads: int, layers: int, hidden: int, *, causal: bool, attends_to_memory: bool = False,
    ) -> None:
        super().__init__()
        self.blocks = [
            TransformerLayer(width, heads, hidden, attends_to_memory=attends_to_memory)
            for _ in range(layers)
        ]
        self.final_norm = nn.RMSNorm(width)
        self.causal = causal

    def __call__(
        self, tokens: mx.array, *, memory: mx.array | None = None, relation_bias: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        if self.causal:
            causal_mask = PolicyAttention.create_additive_causal_mask(tokens.shape[1])
            attention_mask = causal_mask if attention_mask is None else attention_mask + causal_mask
        if relation_bias is not None and attention_mask is not None:
            relation_bias = relation_bias + attention_mask
        for block in self.blocks:
            tokens = block(tokens, attention_mask=attention_mask, relation_bias=relation_bias, memory=memory)
        return policy_norm(self.final_norm, tokens)

    def packed(
        self, tokens: mx.array, attention: PackedAttention, projections: Sequence[mx.array], *,
        compute_dtype: mx.Dtype, readout: PackedReadout | None = None,
    ) -> mx.array:
        return packed_stack(
            tokens, attention, self.packed_parameters(projections), self.packed_structure(),
            fp32_residuals=True, compute_dtype=compute_dtype, readout=readout,
        )

    def packed_parameters(self, projections: Sequence[mx.array]) -> PackedStackParameters:
        return (tuple(block.packed_parameters(projection)
                      for block, projection in zip(self.blocks, projections, strict=True)),
                (self.final_norm.weight,))

    def packed_structure(self) -> PackedStackStructure:
        return PackedStackStructure(
            self.blocks[0].self_attention.num_heads,
            tuple((block.self_norm.eps, block.feed_forward_norm.eps) for block in self.blocks),
            self.final_norm.eps,
        )
