"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from threading import local

import mlx.core as mx
from mlx import nn

from kernels.mlx_scene_attention import PackedAttention
from kernels.mlx_scene_ffn import RMS_NORM_BF16_MAX_WIDTH, rms_norm_bf16, swiglu_bf16

type AffineParameters = tuple[mx.array, mx.array]
type NormParameters = tuple[mx.array]
type RoutedFFNSlice = tuple[int, int, AffineParameters, AffineParameters]
type PackedLayerParameters = tuple[
    mx.array, NormParameters, mx.array, NormParameters, AffineParameters, AffineParameters,
]
type PackedStackParameters = tuple[tuple[PackedLayerParameters, ...], NormParameters]


class _CompiledActivations(local):
    """Keep MLX 0.32.4's mutable compiled-function cache handles thread-local."""

    def __init__(self) -> None:
        self.silu = mx.compile(_silu, shapeless=True)
        self.log_softmax = mx.compile(_log_softmax, shapeless=True)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _log_softmax(x: mx.array) -> mx.array:
    shifted = x - mx.stop_gradient(mx.max(x, axis=-1, keepdims=True))
    return shifted - mx.logsumexp(shifted, axis=-1, keepdims=True)


compiled_activations = _CompiledActivations()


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


def _affine(parameters: AffineParameters, inputs: mx.array) -> mx.array:
    weight, bias = parameters
    return mx.addmm(bias.astype(inputs.dtype), inputs, weight.astype(inputs.dtype).T)


def _packed_norm(parameters: NormParameters, inputs: mx.array, epsilon: float) -> mx.array:
    return mx.fast.rms_norm(inputs.astype(mx.float32), parameters[0], epsilon)


def _swiglu(projected: mx.array) -> mx.array:
    gate, up = mx.split(projected, 2, axis=-1)
    return compiled_activations.silu(gate) * up


def _packed_layer(
    tokens: mx.array, attention: PackedAttention, parameters: PackedLayerParameters,
    heads: int, epsilons: tuple[float, float], compute_dtype: mx.Dtype, rows: mx.array | None = None,
    routed_ffn: tuple[RoutedFFNSlice, ...] | None = None,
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
    use_bf16 = compute_dtype == mx.bfloat16
    if use_bf16 and width <= RMS_NORM_BF16_MAX_WIDTH:
        normalized = rms_norm_bf16(tokens.astype(mx.float32), feed_forward_norm[0], epsilons[1])
    else:
        normalized = _packed_norm(feed_forward_norm, tokens, epsilons[1]).astype(compute_dtype)
    if routed_ffn is None:
        projected = _affine(feed_forward_in, normalized)
        activated = swiglu_bf16(projected) if use_bf16 else _swiglu(projected)
        return tokens + _affine(feed_forward_out, activated)
    parts = []
    for start, stop, slice_in, slice_out in routed_ffn:
        projected = _affine(slice_in, normalized[start:stop])
        activated = swiglu_bf16(projected) if use_bf16 else _swiglu(projected)
        parts.append(_affine(slice_out, activated))
    ffn_output = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    if len(ffn_output) < len(tokens):
        ffn_output = pad_tokens(ffn_output, len(tokens))
    return tokens + ffn_output


def packed_stack(
    tokens: mx.array, attention: PackedAttention, parameters: PackedStackParameters,
    structure: PackedStackStructure, *, compute_dtype: mx.Dtype, normalize: bool = True,
    layer_order: Sequence[int] | None = None,
    readout: PackedReadout | None = None,
    routed_ffns: Sequence[tuple[RoutedFFNSlice, ...] | None] | None = None,
) -> mx.array:
    layers, final_norm = parameters
    tokens = tokens.astype(mx.float32)
    order = range(len(layers)) if layer_order is None else layer_order
    for index in order if readout is None else order[:-1]:
        layer_routed = None if routed_ffns is None else routed_ffns[index]
        tokens = _packed_layer(tokens, attention, layers[index], structure.heads,
                               structure.layer_epsilons[index], compute_dtype, routed_ffn=layer_routed)
    if readout is not None:
        index = order[-1]
        layer_routed = None if routed_ffns is None else routed_ffns[index]
        # Thin query and dense K/V projections meet again in the input gradient.
        # Keep that reduction and the small readout GEMMs in FP32 across batch shapes.
        tokens = _packed_layer(tokens, readout.attention, layers[index], structure.heads,
                               structure.layer_epsilons[index], mx.float32, readout.rows, routed_ffn=layer_routed)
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


class CharacterExpertFFN(nn.Module):
    """Per-character parallel SwiGLU branch with zero-initialized output projection."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.feed_forward_in = nn.Linear(width, 2 * hidden)
        self.feed_forward_out = nn.Linear(hidden, width)
        self.feed_forward_out.weight = mx.zeros_like(self.feed_forward_out.weight)
        self.feed_forward_out.bias = mx.zeros_like(self.feed_forward_out.bias)


def _fuse_ffn_parameters(
    shared_in: AffineParameters,
    shared_out: AffineParameters,
    expert: CharacterExpertFFN,
) -> tuple[AffineParameters, AffineParameters]:
    shared_in_w, shared_in_b = shared_in
    shared_out_w, shared_out_b = shared_out
    shared_gate_w, shared_up_w = mx.split(shared_in_w, 2, axis=0)
    shared_gate_b, shared_up_b = mx.split(shared_in_b, 2, axis=0)
    expert_gate_w, expert_up_w = mx.split(expert.feed_forward_in.weight, 2, axis=0)
    expert_gate_b, expert_up_b = mx.split(expert.feed_forward_in.bias, 2, axis=0)
    fused_in = (
        mx.concatenate([shared_gate_w, expert_gate_w, shared_up_w, expert_up_w], axis=0),
        mx.concatenate([shared_gate_b, expert_gate_b, shared_up_b, expert_up_b], axis=0),
    )
    fused_out = (
        mx.concatenate([shared_out_w, expert.feed_forward_out.weight], axis=1),
        shared_out_b + expert.feed_forward_out.bias,
    )
    return fused_in, fused_out


class TransformerLayer(nn.Module):
    def __init__(
        self, width: int, heads: int, hidden: int, *,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width)
        self.self_attention = nn.MultiHeadAttention(width, heads)
        self.feed_forward_norm = nn.RMSNorm(width)
        self.feed_forward_in = nn.Linear(width, 2 * hidden)
        self.feed_forward_out = nn.Linear(hidden, width)
        self._expert_hidden = expert_hidden
        if expert_hidden is not None:
            self.character_experts: dict[str, CharacterExpertFFN] = {
                name: CharacterExpertFFN(width, expert_hidden) for name in characters
            }

    @property
    def has_character_experts(self) -> bool:
        return self._expert_hidden is not None

    @property
    def active_feed_forward_width(self) -> int:
        return self.feed_forward_out.weight.shape[1] + (self._expert_hidden or 0)

    def fused_projection(self, dtype: mx.Dtype) -> mx.array:
        attention = self.self_attention
        return mx.concatenate(
            [layer.weight.astype(dtype) for layer in (attention.query_proj, attention.key_proj, attention.value_proj)]
        ).T

    def fused_ffn_parameters(self, character: str) -> tuple[AffineParameters, AffineParameters]:
        return _fuse_ffn_parameters(
            (self.feed_forward_in.weight, self.feed_forward_in.bias),
            (self.feed_forward_out.weight, self.feed_forward_out.bias),
            self.character_experts[character],
        )

    def packed_parameters(self, qkv_projection: mx.array, *, character: str | None = None) -> PackedLayerParameters:
        if self._expert_hidden is not None:
            if character is None:
                raise ValueError("Character expert layer requires an active character")
            ffn_in, ffn_out = self.fused_ffn_parameters(character)
        else:
            ffn_in = (self.feed_forward_in.weight, self.feed_forward_in.bias)
            ffn_out = (self.feed_forward_out.weight, self.feed_forward_out.bias)
        return (qkv_projection, (self.self_norm.weight,),
                self.self_attention.out_proj.weight,
                (self.feed_forward_norm.weight,),
                ffn_in, ffn_out)


class TransformerStack(nn.Module):
    def __init__(
        self, width: int, heads: int, layers: int, hidden: int, *,
        expert_layers: Sequence[int] = (), shared_hidden: int | None = None,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        expert_set = set(expert_layers)
        if expert_set and (shared_hidden is None or expert_hidden is None or not characters):
            raise ValueError("Character expert stack requires shared_hidden, expert_hidden, and characters")
        self.blocks = [
            TransformerLayer(
                width, heads,
                shared_hidden if index in expert_set and shared_hidden is not None else hidden,
                expert_hidden=expert_hidden if index in expert_set else None,
                characters=characters if index in expert_set else (),
            )
            for index in range(layers)
        ]
        self.final_norm = nn.RMSNorm(width)

    def packed(
        self, tokens: mx.array, attention: PackedAttention, projections: Sequence[mx.array], *,
        compute_dtype: mx.Dtype, readout: PackedReadout | None = None,
        character: str | None = None,
    ) -> mx.array:
        return packed_stack(
            tokens, attention, self.packed_parameters(projections, character=character), self.packed_structure(),
            compute_dtype=compute_dtype, readout=readout,
        )

    def packed_parameters(
        self, projections: Sequence[mx.array], *, character: str | None = None,
    ) -> PackedStackParameters:
        return (tuple(block.packed_parameters(projection, character=character)
                      for block, projection in zip(self.blocks, projections, strict=True)),
                (self.final_norm.weight,))

    def packed_structure(self) -> PackedStackStructure:
        return PackedStackStructure(
            self.blocks[0].self_attention.num_heads,
            tuple((block.self_norm.eps, block.feed_forward_norm.eps) for block in self.blocks),
            self.final_norm.eps,
        )
