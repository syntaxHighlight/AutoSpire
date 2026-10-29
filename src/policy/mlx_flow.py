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

from game.action_structure import ACTION_SYMBOLS
from game.observation import ProtocolError
from policy.action_layout import ActionLayout as ActionLayout
from policy.mlx_actions import ROLES
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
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
    """Graph-local conditions for one solve or training forward; never model state."""

    lengths: tuple[int, ...]
    candidates: mx.array
    category_valid: mx.array
    roles: mx.array
    positions: mx.array
    contexts: mx.array
    cross_kv: tuple[mx.array, mx.array]
    key_valid: mx.array
    slot_valid: mx.array
    slot_counts: mx.array
    output_shape: tuple[int, int]

    @property
    def arrays(self) -> FlowConditionArrays:
        return (self.candidates, self.category_valid, self.roles, self.positions, self.contexts,
                *self.cross_kv, self.key_valid, self.slot_valid, self.slot_counts)


def training_noise(layout: ActionLayout, action: tuple[str, ...], key: mx.array) -> FlowNoise:
    source_key, time_key, mixture_key = mx.random.split(key, 3)
    counts = mx.array([len(domain) for domain in layout.domains])
    source = mx.floor(mx.random.uniform(shape=(len(counts),), key=source_key) * counts).astype(mx.int32)
    time = mx.random.uniform(key=time_key)
    target = mx.array(layout.target(action))
    endpoint = mx.random.uniform(shape=target.shape, key=mixture_key) < time
    return FlowNoise(mx.where(endpoint, target, source), time, target)


class FlowHead(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.flow_dimension
        self.operations = Embedding(len(ACTION_SYMBOLS), width)
        self.specials = Embedding(2, width)
        self.binary = Embedding(2, width)
        self.selection_modes = Embedding(2, width)
        self.tools = Embedding(2, width)
        self.coordinates = Linear(3, width, bias=False)
        self.objects = Linear(config.dimension, width, bias=False)
        self.context = Linear(config.trace_dimension, width, bias=False)
        self.roles = Embedding(len(ROLES), width)
        self.time_input = Linear(3, width)
        self.time_output = Linear(width, width)
        self.cross = Attention(width, config.flow_heads)
        self.layers = [TransformerBlock(width, config.flow_heads, 8 * width // 3)
                       for _ in range(config.flow_layers)]
        self.norm = RMSNorm(width)
        self.output = Linear(width, width, bias=False)

    def candidates(self, layout: ActionLayout, objects: mx.array,
                   references: tuple[str, ...]) -> tuple[mx.array, mx.array]:
        inputs = prepare_flow_layout([references], [layout])
        projected = self.objects(pack_flow_objects([objects], inputs[5].shape[1]))
        candidates, valid = self._candidates(projected, inputs)
        length, categories = len(layout.roles), max(map(len, layout.domains))
        return candidates[0, :length, :categories], valid[0, :length, :categories]

    def _candidates(self, projected: mx.array, inputs: FlowLayoutArrays
                    ) -> tuple[mx.array, mx.array]:
        """Gather runtime IDs from one differentiable bank, with no layout data."""
        source, addition, valid, _, _, _, numbers, _ = inputs
        batch, slots, categories = source.shape
        width = projected.shape[-1]
        tables = mx.concatenate([mx.zeros((1, width), dtype=projected.dtype),
            embedding_weight(self.operations), embedding_weight(self.specials),
            embedding_weight(self.binary), embedding_weight(self.selection_modes),
            embedding_weight(self.tools)])
        coordinates = self.coordinates(mx.stack([
            numbers / 10, mx.log1p(numbers), (numbers == 0).astype(mx.float32)], axis=-1))
        bank = mx.concatenate([mx.broadcast_to(tables[None], (batch, *tables.shape)),
                               projected, coordinates], axis=1)

        def gather(indices: mx.array) -> mx.array:
            values = mx.take_along_axis(bank, indices.reshape(batch, -1, 1), axis=1)
            return values.reshape(batch, slots, categories, width)

        return gather(source) + gather(addition), valid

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
        return PreparedFlow(tuple(len(layout.roles) for layout in layouts), *conditions[:5],
                            (conditions[5], conditions[6]), *conditions[7:], output_shape)

    def prepare_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays
                       ) -> FlowConditionArrays:
        """Pure array static conditioning, also called inside the global model graph."""
        _, _, _, role_ids, slot_valid, entity_valid, _, ordered = inputs
        projected = self.objects(objects)
        candidates, category_valid = self._candidates(projected, inputs)
        slots, width = candidates.shape[1], candidates.shape[-1]
        positions = mx.arange(slots)[:, None]
        frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
        angles = positions * frequencies[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(slots, -1)[:, :width]
        position_rows = mx.where(ordered[:, None, None], order[None], 0).astype(candidates.dtype)
        contexts = self.context(states)
        keys = mx.concatenate([contexts[:, None], projected], axis=1)
        cross_key, cross_value = self.cross.project_kv(keys)
        key_valid = mx.concatenate([mx.ones((states.shape[0], 1), dtype=mx.bool_), entity_valid],
                                   axis=1)
        return (candidates, category_valid, self.roles(role_ids), position_rows, contexts,
                cross_key, cross_value, key_valid, slot_valid, mx.sum(slot_valid, axis=-1))

    def forward_arrays(self, states: mx.array, objects: mx.array, inputs: FlowLayoutArrays,
                       noisy: mx.array, times: mx.array) -> mx.array:
        """Pure array complete Flow forward for outer compiled training methods."""
        return self.endpoint_arrays(self.prepare_arrays(states, objects, inputs), noisy, times)

    def forward_prepared(self, prepared: PreparedFlow, noisy: Sequence[mx.array],
                         times: Sequence[mx.array]) -> mx.array:
        """Evaluate only changing slot states and time against prepared conditions."""
        current, time = pack_flow_noise(noisy, times, prepared.lengths,
                                        prepared.candidates.shape[1])
        logits = cast(mx.array, execute(self, 'flow', 'endpoint_arrays', prepared.arrays,
                                       current, time))
        return logits[:, :prepared.output_shape[0], :prepared.output_shape[1]]

    def endpoint_arrays(self, prepared: FlowConditionArrays, noisy: mx.array,
                        times: mx.array) -> mx.array:
        """Pure array dynamic endpoint; all sample content is an explicit argument."""
        (candidates, category_valid, roles, positions, contexts, cross_key, cross_value,
         key_valid, slot_valid, _) = prepared
        time_input = mx.stack([times, mx.sin(math.pi * times), mx.cos(math.pi * times)], axis=-1)
        time_rows = self.time_output(silu(self.time_input(time_input)))
        selected = mx.take_along_axis(candidates, noisy[:, :, None, None], axis=2).squeeze(2)
        values = selected + roles + positions + time_rows[:, None] + contexts[:, None]
        values = mx.where(slot_valid[:, :, None], values, 0)
        values = values + self.cross.attend(values, (cross_key, cross_value), key_valid=key_valid,
                                            query_valid=slot_valid)
        for layer in self.layers:
            values = layer(values, valid=slot_valid)
        logits = mx.sum(self.output(self.norm(values))[:, :, None, :] * candidates,
                        axis=-1) / candidates.shape[-1] ** .5
        return mx.where(category_valid, logits.astype(mx.float32), -float('inf'))


def endpoint_loss(logits: mx.array, target: mx.array, layout: ActionLayout | None = None) -> mx.array:
    losses = (mx.logsumexp(logits, axis=-1)
              - mx.take_along_axis(logits, target[:, None], axis=-1).squeeze(-1))
    if layout is not None and layout.unordered:
        # A forced submit mode carries no supervision. Cancellation, when the
        # public protocol distinguishes it from a legal empty submit, is a
        # separate state. Candidate denominator never depends on label count.
        mode_count = int(len(layout.domains[0]) > 1)
        denominator = len(layout.candidate_references) + mode_count
        return losses[1 - mode_count:].sum() / max(1, denominator)
    return losses.mean()
