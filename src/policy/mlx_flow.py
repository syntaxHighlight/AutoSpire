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
from policy.host_flow_inputs import OBJECT_OFFSET, flow_category_indices
from policy.mlx_actions import ROLES
from policy.mlx_attention import Attention, SwiGLU
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import execute, execution_for
from policy.mlx_flow_inputs import CANCEL as CANCEL
from policy.mlx_flow_inputs import END as END
from policy.mlx_flow_inputs import PAD as PAD
from policy.mlx_flow_inputs import SELECTED as SELECTED
from policy.mlx_flow_inputs import SUBMIT as SUBMIT
from policy.mlx_flow_inputs import UNSELECTED as UNSELECTED
from policy.mlx_flow_inputs import (
    FlowCategoryAdapter,
    FlowConditionArrays,
    FlowLayoutArrays,
    pack_flow_noise,
    pack_flow_objects,
    prepare_category_adapter,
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
    adapter: FlowCategoryAdapter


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


def packed_pointer_scores(queries: mx.array, fixed: mx.array, dynamic: mx.array,
                          binary: mx.array, owners: mx.array) -> mx.array:
    """Score shared keys once and each compact instance only against its own scene."""
    batch, slots, width = queries.shape
    shared = mx.matmul(queries.reshape(-1, width), mx.concatenate([fixed, binary]).T)
    shared = shared.reshape(batch, slots, OBJECT_OFFSET + 2).transpose(0, 2, 1)
    instance = mx.gather_mm(dynamic[:, None, :], queries.swapaxes(-1, -2),
                            rhs_indices=owners, sorted_indices=True)[:, 0, :]
    return mx.concatenate([shared[:, :OBJECT_OFFSET].reshape(-1, slots), instance,
                           shared[:, OBJECT_OFFSET:].reshape(-1, slots)]) / math.sqrt(width)


def candidate_owners(layout: FlowLayoutArrays) -> mx.array:
    batch = layout[4].shape[0]
    return mx.concatenate([mx.repeat(mx.arange(batch), OBJECT_OFFSET), layout[1][layout[9]],
                           mx.repeat(mx.arange(batch), 2)])


def packed_logsumexp(rows: mx.array, owners: mx.array, batch: int) -> mx.array:
    """One probability domain per scene/slot, across fixed and dynamic candidates."""
    maxima = mx.full((batch, rows.shape[1]), -float('inf')).at[owners].maximum(rows)
    maxima = mx.stop_gradient(mx.where(mx.isfinite(maxima), maxima, 0.))
    sums = mx.zeros_like(maxima).at[owners].add(mx.exp(rows - maxima[owners]))
    return maxima + mx.log(mx.maximum(sums, 1e-30))


def packed_remdm_log_probabilities(rows: mx.array, current: mx.array, owners: mx.array,
                                    alpha: float | mx.array,
                                    next_alpha: float | mx.array) -> mx.array:
    """Joint segmented ReMDM tokens followed by one MASK row per scene."""
    alpha, following = mx.array(alpha), mx.array(next_alpha)
    sigma = .5 * mx.minimum(1., (1. - following) / mx.maximum(alpha, 1e-5))
    decode = (following - alpha + sigma * alpha) / mx.maximum(1. - alpha, 1e-5)
    posterior = rows - packed_logsumexp(rows, owners, current.shape[0])[owners]
    visible = current != -1
    own = mx.arange(rows.shape[0])[:, None] == current[owners]
    copied = mx.where(own, mx.log(1. - sigma), -float('inf'))
    tokens = mx.where(visible[owners], copied, posterior + mx.log(decode))
    tokens = mx.where(mx.isfinite(rows), tokens, -float('inf'))
    mask = mx.log(mx.where(visible, sigma, 1. - decode))
    return mx.concatenate([tokens, mask])


def packed_gumbel(keys: mx.array, owners: mx.array, namespaces: mx.array,
                   identities: mx.array, slots: int) -> mx.array:
    """Per-session draws addressed by candidate identity, independent of batch packing."""
    # The namespace/identity pair addresses a native MLX random key. For a
    # given session draw key this mapping is injective and never uses the
    # candidate's global packed row number.
    addressed = mx.stack([keys[owners, 0] ^ namespaces.astype(mx.uint32),
                          keys[owners, 1] ^ identities.astype(mx.uint32)], axis=-1)
    uniform = mx.vmap(lambda key: mx.random.uniform(low=1e-7, high=1 - 1e-7,
                                                    shape=(slots,), key=key))(addressed)
    return -mx.log(-mx.log(uniform))


def sample_packed_categories(log_probabilities: mx.array, owners: mx.array,
                              gumbel: mx.array, batch: int) -> mx.array:
    """Segmented Gumbel-max never scores a candidate from another scene."""
    perturbed = log_probabilities + gumbel
    all_owners = mx.concatenate([owners, mx.arange(batch)])
    maxima = mx.full((batch, perturbed.shape[1]), -float('inf')).at[all_owners].maximum(perturbed)
    ids = mx.arange(perturbed.shape[0])[:, None]
    selected = mx.full(maxima.shape, perturbed.shape[0], dtype=mx.int32).at[all_owners].minimum(
        mx.where(perturbed == maxima[all_owners], ids, perturbed.shape[0]))
    return mx.where(selected >= owners.shape[0], -1, selected)


def packed_terminal_scores(rows: mx.array, current: mx.array, owners: mx.array,
                            slot_valid: mx.array, *, gumbel: mx.array | None = None) -> mx.array:
    """SUBS and minimum-visible-edit repair on the same packed probability domain."""
    batch = current.shape[0]
    valid = mx.isfinite(rows)
    endpoint = rows - packed_logsumexp(rows, owners, batch)[owners]
    if gumbel is not None:
        endpoint = endpoint + gumbel
    maxima = mx.full(current.shape, -float('inf')).at[owners].maximum(endpoint)
    minima = mx.full(current.shape, float('inf')).at[owners].minimum(
        mx.where(valid, endpoint, float('inf')))
    masked = current == -1
    ranges = mx.where(masked & slot_valid, maxima - minima, 0.)
    penalty = (2 * ranges.sum(axis=-1) + 1)[:, None]
    own = mx.arange(rows.shape[0])[:, None] == current[owners]
    copies = mx.where(own, 0., -penalty[owners])
    return mx.where(valid, mx.where(masked[owners], endpoint, copies), -float('inf'))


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

    def _execution_scope(self) -> str:
        execution = execution_for(self)
        return 'global' if execution is not None and execution.mode == 'global' else 'flow'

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
        conditions = cast(FlowConditionArrays, execute(self, self._execution_scope(), 'prepare_arrays',
            mx.stack(list(states)), pack_flow_objects(objects, inputs), inputs))
        output_shape = (max(len(layout.roles) for layout in layouts) + padding,
                        max(max(map(len, layout.domains)) for layout in layouts))
        adapter = prepare_category_adapter(flow_category_indices(references, layouts, inputs[9].size),
            inputs[4].shape[1], slots=output_shape[0], count=output_shape[1])
        return PreparedFlow(tuple(len(layout.roles) for layout in layouts), conditions, output_shape,
                            adapter)

    def prepare_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays
                       ) -> FlowConditionArrays:
        """Pure array static conditioning, also called inside the global model graph."""
        (_, owners, category_valid, role_ids, slot_valid, valid, anchors, ordered,
         anchor_valid, pointers, pointer_valid) = inputs
        contexts = self.context(states)
        scale, shift = mx.split(self.candidate_modulation(silu(contexts)), 2, axis=-1)
        projected = self.objects(objects)
        dynamic = projected + self.candidate_ffn(projected * (1 + scale[owners]) + shift[owners])
        dynamic = mx.where(valid[:, None], dynamic, 0.)
        fixed, binary = embedding_weight(self.fixed), embedding_weight(self.binary)
        batch = states.shape[0]
        fixed_reads = mx.broadcast_to(self.read(fixed)[None], (batch, *fixed.shape)).reshape(-1, fixed.shape[-1])
        binary_reads = mx.broadcast_to(self.read(binary)[None], (batch, *binary.shape)).reshape(-1, binary.shape[-1])
        dynamic_reads = self.read(dynamic)
        reads = mx.concatenate([fixed_reads, dynamic_reads[pointers], binary_reads])
        slots, width = role_ids.shape[1], reads.shape[-1]
        angles = mx.arange(slots)[:, None] * mx.exp(
            -math.log(10000.) * mx.arange(0, width, 2) / width)[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(slots, -1)[:, :width]
        positions = mx.where(ordered[:, None, None], order[None], 0).astype(reads.dtype)
        anchored = mx.where(anchor_valid[..., None], dynamic_reads[anchors], 0.)
        return (reads, category_valid, self.roles(role_ids), positions, contexts,
                mx.where(pointer_valid[:, None], self.key(dynamic[pointers]), 0.), mx.concatenate([self.key(fixed), self.key(binary)]),
                anchored, slot_valid, candidate_owners(inputs), anchor_valid,
                mx.concatenate([mx.zeros((batch * OBJECT_OFFSET,), dtype=mx.int32),
                    mx.ones(pointers.shape, dtype=mx.int32), mx.full((2 * batch,), 2, mx.int32)]),
                mx.concatenate([mx.tile(mx.arange(OBJECT_OFFSET), (batch,)), inputs[0][pointers],
                                mx.tile(mx.arange(2), (batch,))]))

    def forward_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays,
                       noisy: mx.array, times: mx.array) -> mx.array:
        """Pure array complete Flow forward for outer compiled training methods."""
        return self.endpoint_arrays(self.prepare_arrays(states, objects, inputs), noisy, times)

    def forward_prepared(self, prepared: PreparedFlow, noisy: Sequence[mx.array],
                         times: Sequence[mx.array]) -> mx.array:
        """Evaluate only changing slot states and time against prepared conditions."""
        current, time = pack_flow_noise(noisy, times, prepared.lengths,
                                        prepared.arrays[2].shape[1])
        current = prepared.adapter.encode(current)
        logits = self.forward_prepared_arrays(prepared, current, time)
        return prepared.adapter.unpack(logits)

    def forward_prepared_arrays(self, prepared: PreparedFlow, current: mx.array,
                                times: mx.array) -> mx.array:
        return cast(mx.array, execute(self, self._execution_scope(), 'endpoint_arrays',
                                      prepared.arrays, current, times))

    def endpoint_arrays(self, prepared: FlowConditionArrays, noisy: mx.array,
                        times: mx.array) -> mx.array:
        """Packed scores; shared bank IDs express both visible state and supervision."""
        (reads, valid, roles, positions, contexts, dynamic, shared, anchors, slots, owners,
         anchored, _, _) = prepared
        time_input = mx.stack([times, mx.sin(math.pi * times), mx.cos(math.pi * times)], axis=-1)
        condition = contexts + self.time_output(silu(self.time_input(time_input)))
        selected = reads[mx.maximum(noisy, 0)]
        # Binary output drops the instance's common logit offset. Input reads
        # retain it, including the original additional anchor on visible bits.
        selected = selected + mx.where((anchored & (noisy != -1))[..., None], anchors, 0.)
        selected = mx.where((noisy == -1)[..., None], embedding_weight(self.mask)[0], selected)
        values = mx.where(slots[..., None], selected + roles + positions + anchors, 0.)
        for layer in self.layers:
            values = layer(values, condition, slots)
        queries = self.output(mx.fast.layer_norm(values, None, None, 1e-5))
        batch = contexts.shape[0]
        dynamic_owners = owners[batch * OBJECT_OFFSET:batch * OBJECT_OFFSET + dynamic.shape[0]]
        logits = packed_pointer_scores(queries, shared[:OBJECT_OFFSET], dynamic,
                                        shared[OBJECT_OFFSET:], dynamic_owners)
        return mx.where(valid, logits.astype(mx.float32), -float('inf'))

    def generation_step_arrays(self, prepared: FlowConditionArrays, current: mx.array,
                                time: mx.array, following: mx.array, keys: mx.array
                                ) -> tuple[mx.array, mx.array, mx.array]:
        """One bounded batched Flow round: network, joint posterior and owned RNG."""
        batch, slots = current.shape
        logits = self.endpoint_arrays(prepared, current, mx.broadcast_to(time, (batch,)))
        probabilities = packed_remdm_log_probabilities(logits, current, prepared[9], time, following)
        split = mx.vmap(mx.random.split)(keys)
        owners = mx.concatenate([prepared[9], mx.arange(batch)])
        namespaces = mx.concatenate([prepared[11], mx.full((batch,), 3, mx.int32)])
        identities = mx.concatenate([prepared[12], mx.zeros((batch,), mx.int32)])
        gumbel = packed_gumbel(split[:, 1], owners, namespaces, identities, slots)
        proposed = sample_packed_categories(probabilities, prepared[9], gumbel, batch)
        return logits, mx.where(prepared[8], proposed, -1), split[:, 0]

    def finish_generation_arrays(self, prepared: FlowConditionArrays, logits: mx.array,
                                  visible: mx.array, keys: mx.array, sample: mx.array
                                  ) -> tuple[mx.array, mx.array, mx.array]:
        """One group's SUBS/minimum-edit endpoint; unrelated groups remain separate calls."""
        log_scores = packed_terminal_scores(logits, visible, prepared[9], prepared[8])
        split = mx.vmap(mx.random.split)(keys)
        gumbel = packed_gumbel(split[:, 1], prepared[9], prepared[11], prepared[12], visible.shape[1])
        perturbed = packed_terminal_scores(logits, visible, prepared[9], prepared[8], gumbel=gumbel)
        return mx.where(sample, perturbed, log_scores), log_scores, mx.where(sample, split[:, 0], keys)

    def generation_step(self, prepared: PreparedFlow, current: mx.array, time: mx.array,
                         following: mx.array, keys: mx.array
                         ) -> tuple[mx.array, mx.array, mx.array]:
        return cast(tuple[mx.array, mx.array, mx.array], execute(self, self._execution_scope(),
            'generation_step_arrays', prepared.arrays, current, time, following, keys))

    def finish_generation(self, prepared: PreparedFlow, logits: mx.array, visible: mx.array,
                           keys: mx.array, *, sample: bool
                           ) -> tuple[mx.array, mx.array, mx.array]:
        return cast(tuple[mx.array, mx.array, mx.array], execute(self, self._execution_scope(),
            'finish_generation_arrays', prepared.arrays, logits, visible, keys, mx.array(sample)))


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
