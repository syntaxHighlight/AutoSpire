"""Complete actions through scene-local discrete Flow and legal projection."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from game.observation import ProtocolError
from policy.action_layout import ActionLayout as ActionLayout
from policy.host_flow_inputs import OBJECT_OFFSET
from policy.mlx_actions import ROLES
from policy.mlx_attention import Attention, SwiGLU
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import execute
from policy.mlx_flow_inputs import CANCEL as CANCEL
from policy.mlx_flow_inputs import END as END
from policy.mlx_flow_inputs import PAD as PAD
from policy.mlx_flow_inputs import SELECTED as SELECTED
from policy.mlx_flow_inputs import SUBMIT as SUBMIT
from policy.mlx_flow_inputs import UNSELECTED as UNSELECTED
from policy.mlx_flow_inputs import (
    FlowConditionArrays,
    FlowLayoutArrays,
    pack_flow_noise,
    pack_flow_objects,
    prepare_flow_layout,
)
from policy.mlx_precision import embedding_weight


@dataclass(frozen=True)
class FlowNoise:
    categories: mx.array
    time: mx.array
    target: mx.array


@dataclass(frozen=True)
class PreparedFlow:
    """Differentiable candidate conditions scoped to one complete decision."""

    lengths: tuple[int, ...]
    arrays: FlowConditionArrays
    output_shape: tuple[int, int]


def training_noise(layout: ActionLayout, action: tuple[str, ...], key: mx.array) -> FlowNoise:
    time_key, mixture_key = mx.random.split(key)
    # alpha is the probability of a visible clean field. The absorbing forward
    # process never replaces a field with an incorrect entity or operation.
    time = mx.random.randint(0, 8, key=time_key).astype(mx.float32) / 8
    target = mx.array(layout.target(action))
    visible = mx.random.uniform(shape=target.shape, key=mixture_key) < time
    return FlowNoise(mx.where(visible, target, -1), time, target)


def remdm_probabilities(posterior: mx.array, current: mx.array,
                        alpha: float | mx.array, next_alpha: float | mx.array) -> mx.array:
    """ReMDM-rescale eta=.5; MASK is the last output category.

    alpha is clean-field survival (paper time runs in the opposite direction).
    SUBS uses delta(current) on visible fields, never the network softmax.
    The terminal step has sigma=0 and decodes every remaining MASK.
    """
    alpha, following = mx.array(alpha), mx.array(next_alpha)
    sigma = .5 * mx.minimum(1., (1. - following) / mx.maximum(alpha, 1e-5))
    decode = (following - alpha + sigma * alpha) / mx.maximum(1. - alpha, 1e-5)
    own = mx.arange(posterior.shape[-1]) == current[..., None]
    visible = current != -1
    tokens = mx.where(visible[..., None], own * (1. - sigma), posterior * decode)
    mask = mx.where(visible, sigma, 1. - decode)
    return mx.concatenate([tokens, mx.broadcast_to(mask, current.shape)[..., None]], axis=-1)


def endpoint_completion(logits: mx.array, current: mx.array) -> mx.array:
    """Teacher-forced noisy endpoint: visible copies plus MASK predictions."""
    return mx.where(current == -1, mx.argmax(logits, axis=-1).astype(mx.int32), current)


def terminal_scores(logits: mx.array, current: mx.array, valid: mx.array, *,
                    gumbel: mx.array | None = None) -> mx.array:
    """SUBS endpoint scores with a finite, derived minimum-edit repair cost.

    Only MASK positions use network scores (and optional sampling noise).
    R bounds the difference between any two complete MASK assignments, so
    P=2R+1 makes one visible edit strictly worse than every such difference.
    Joint projection can repair inconsistent copies without all-infinite rows.
    """
    logits = mx.where(valid, logits.astype(mx.float32), -float('inf'))
    endpoint = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if gumbel is not None:
        endpoint = endpoint + gumbel
    masked = current == -1
    ranges = mx.max(mx.where(valid, endpoint, -float('inf')), axis=-1) - mx.min(
        mx.where(valid, endpoint, float('inf')), axis=-1)
    ranges = mx.where(masked & mx.any(valid, axis=-1), ranges, 0.)
    penalty = (2 * mx.sum(ranges, axis=-1) + 1)[..., None, None]
    own = mx.arange(logits.shape[-1]) == current[..., None]
    copies = mx.where(own, 0., -penalty)
    return mx.where(valid, mx.where(masked[..., None], endpoint, copies), -float('inf'))


def pointer_scores(queries: mx.array, keys: mx.array) -> mx.array:
    """Merged candidate scoring baseline; query positions never expand features."""
    return mx.matmul(queries, keys.swapaxes(-1, -2)) / math.sqrt(keys.shape[-1])


class ConditionalBlock(Module):
    """AdaLN owns both normalizations; no extra ordinary norm is stacked."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.modulation = Linear(width, 4 * width)
        self.attention = Attention(width, heads)
        self.ffn = SwiGLU(width, 8 * width // 3)

    def __call__(self, value: mx.array, condition: mx.array, valid: mx.array) -> mx.array:
        shift, scale, fshift, fscale = mx.split(self.modulation(silu(condition)), 4, axis=-1)
        normalized = mx.fast.layer_norm(value, None, None, 1e-5)
        normalized = normalized * (1 + scale[:, None]) + shift[:, None]
        value = value + self.attention(normalized, normalized, key_valid=valid, query_valid=valid)
        normalized = mx.fast.layer_norm(value, None, None, 1e-5)
        normalized = normalized * (1 + fscale[:, None]) + fshift[:, None]
        return mx.where(valid[..., None], value + self.ffn(normalized), 0.)


class FlowHead(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.flow_dimension
        self.fixed = Embedding(OBJECT_OFFSET, width)
        self.mask = Embedding(1, width)
        self.binary = Embedding(2, width)
        self.objects = Linear(config.dimension, width, bias=False)
        self.context = Linear(config.trace_dimension, width, bias=False)
        self.candidate_modulation = Linear(width, 2 * width)
        self.candidate_ffn = SwiGLU(width, 8 * width // 3)
        self.read = Linear(width, width, bias=False)
        self.key = Linear(width, width, bias=False)
        self.roles = Embedding(len(ROLES), width)
        self.time_input = Linear(3, width)
        self.time_output = Linear(width, width)
        self.layers = [ConditionalBlock(width, config.flow_heads) for _ in range(config.flow_layers)]
        self.output = Linear(width, width, bias=False)

    def __call__(self, state: mx.array, objects: mx.array, references: tuple[str, ...],
                 layout: ActionLayout, noisy: mx.array, time: mx.array) -> mx.array:
        return self.forward_batch([state], [objects], [references], [layout], [noisy], [time])[0]

    def forward_batch(self, states: Sequence[mx.array], objects: Sequence[mx.array],
                      references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                      noisy: Sequence[mx.array], times: Sequence[mx.array], *, padding: int = 0
                      ) -> mx.array:
        """Training and ordinary inference share the prepared endpoint core."""
        prepared = self.prepare_batch(states, objects, references, layouts, padding=padding)
        return self.forward_prepared(prepared, noisy, times)

    def prepare_batch(self, states: Sequence[mx.array], objects: Sequence[mx.array],
                      references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout], *,
                      padding: int = 0) -> PreparedFlow:
        """Lower CPU layout first, then project static conditions in an array core."""
        if not layouts or not (len(states) == len(objects) == len(references) == len(layouts)):
            raise ValueError('Flow preparation requires a nonempty matching batch')
        if any(entities.shape[0] != len(refs)
               for entities, refs in zip(objects, references, strict=True)):
            raise ProtocolError('Flow current entity tensor does not match its references')
        inputs = prepare_flow_layout(references, layouts, padding=padding)
        conditions = cast(FlowConditionArrays, execute(self, 'flow', 'prepare_arrays',
            mx.stack(list(states)), pack_flow_objects(objects, inputs[5].shape[1]), inputs))
        output_shape = (max(len(layout.roles) for layout in layouts) + padding,
                        max(max(map(len, layout.domains)) for layout in layouts))
        return PreparedFlow(tuple(len(layout.roles) for layout in layouts), conditions, output_shape)

    def prepare_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays
                       ) -> FlowConditionArrays:
        """Pure array static conditioning, also called inside the global model graph."""
        source, anchors, category_valid, role_ids, slot_valid, _, variants, ordered = inputs
        contexts = self.context(states)
        scale, shift = mx.split(self.candidate_modulation(silu(contexts)), 2, axis=-1)
        projected = self.objects(objects)
        dynamic = projected + self.candidate_ffn(projected * (1 + scale[:, None]) + shift[:, None])
        fixed = embedding_weight(self.fixed)
        batch = states.shape[0]
        fixed_reads = mx.broadcast_to(self.read(fixed)[None], (batch, *fixed.shape))
        fixed_keys = mx.broadcast_to(self.key(fixed)[None], (batch, *fixed.shape))
        dynamic_reads, dynamic_keys = self.read(dynamic), self.key(dynamic)
        if variants.shape[1] == 3:
            # Set bits share the expensive entity encoding and projections.
            # Only the two learned state offsets are added; ordinary groups
            # never allocate the extra entity rows.
            binary = embedding_weight(self.binary)
            rbits, kbits = self.read(binary), self.key(binary)
            dynamic_reads = mx.concatenate([dynamic_reads, dynamic_reads + rbits[0],
                                            dynamic_reads + rbits[1]], axis=1)
            dynamic_keys = mx.concatenate([dynamic_keys, dynamic_keys + kbits[0],
                                           dynamic_keys + kbits[1]], axis=1)
        reads = mx.concatenate([fixed_reads, dynamic_reads], axis=1)
        keys = mx.concatenate([fixed_keys, dynamic_keys], axis=1)
        slots, width = role_ids.shape[1], reads.shape[-1]
        angles = mx.arange(slots)[:, None] * mx.exp(
            -math.log(10000.) * mx.arange(0, width, 2) / width)[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(slots, -1)[:, :width]
        positions = mx.where(ordered[:, None, None], order[None], 0).astype(reads.dtype)
        anchored = mx.take_along_axis(reads, anchors[..., None], axis=1)
        anchored = mx.where((anchors > 0)[..., None], anchored, 0.)
        return (reads, category_valid, self.roles(role_ids), positions, contexts,
                keys, source, anchored, slot_valid, mx.sum(slot_valid, axis=-1))

    def forward_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays,
                       noisy: mx.array, times: mx.array) -> mx.array:
        """Pure array complete Flow forward for outer compiled training methods."""
        return self.endpoint_arrays(self.prepare_arrays(states, objects, inputs), noisy, times)

    def forward_prepared(self, prepared: PreparedFlow, noisy: Sequence[mx.array],
                         times: Sequence[mx.array]) -> mx.array:
        """Evaluate only changing slot states and time against prepared conditions."""
        current, time = pack_flow_noise(noisy, times, prepared.lengths,
                                        prepared.arrays[2].shape[1])
        logits = cast(mx.array, execute(self, 'flow', 'endpoint_arrays', prepared.arrays,
                                       current, time))
        return logits[:, :prepared.output_shape[0], :prepared.output_shape[1]]

    def endpoint_arrays(self, prepared: FlowConditionArrays, noisy: mx.array,
                        times: mx.array) -> mx.array:
        """Pure array dynamic endpoint; all sample content is an explicit argument."""
        reads, category_valid, roles, positions, contexts, keys, source, anchors, slot_valid, _ = prepared
        time_input = mx.stack([times, mx.sin(math.pi * times), mx.cos(math.pi * times)], axis=-1)
        condition = contexts + self.time_output(silu(self.time_input(time_input)))
        selected_ids = mx.take_along_axis(source, mx.maximum(noisy, 0)[..., None], axis=2).squeeze(2)
        selected = mx.take_along_axis(reads, selected_ids[..., None], axis=1)
        selected = mx.where((noisy == -1)[..., None], embedding_weight(self.mask)[0], selected)
        values = mx.where(slot_valid[..., None], selected + roles + positions + anchors, 0.)
        for layer in self.layers:
            values = layer(values, condition, slot_valid)
        queries = self.output(mx.fast.layer_norm(values, None, None, 1e-5))
        # One shared pointer matrix: no [batch, slot, candidate, width] tensor.
        bank_logits = pointer_scores(queries, keys)
        logits = mx.take_along_axis(bank_logits, source, axis=2)
        return mx.where(category_valid, logits.astype(mx.float32), -float('inf'))


def endpoint_loss(logits: mx.array, target: mx.array, layout: ActionLayout | None = None, *,
                  noisy: mx.array | None = None, time: mx.array | None = None) -> mx.array:
    losses = (mx.logsumexp(logits, axis=-1)
              - mx.take_along_axis(logits, target[:, None], axis=-1).squeeze(-1))
    if noisy is not None and time is not None:
        losses = mx.where(noisy == -1, losses, 0.) / mx.maximum(1. - time, 1e-5)
    if layout is not None and layout.unordered:
        # A forced submit mode carries no supervision. Cancellation, when the
        # public protocol distinguishes it from a legal empty submit, is a
        # separate state. Candidate denominator never depends on label count.
        mode_count = int(len(layout.domains[0]) > 1)
        denominator = len(layout.candidate_references) + mode_count
        return losses[1 - mode_count:].sum() / max(1, denominator)
    return losses.mean()
