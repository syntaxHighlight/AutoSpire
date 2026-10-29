"""CPU lowering for complete actions, packed histories and Flow supervision.

The tuples in this module contain only arrays. Public references, layouts and
trajectory boundaries are resolved here, before differentiation or compilation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import mlx.core as mx
import numpy as np

from encoding.mlx_field_inputs import consume_arrays
from game.observation import ProtocolError
from policy.host_trajectory_inputs import FlowGroupMetadata
from policy.host_trajectory_inputs import prepare_action_inputs as prepare_host_action_inputs
from policy.mlx_flow import ActionLayout, FlowNoise
from policy.mlx_flow_inputs import FlowLayoutArrays, flow_capacity, prepare_flow_layout

ActionArrayInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                    mx.array, mx.array, mx.array, mx.array, mx.array]
HistoryArrayInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                     mx.array]
FlowGroupInputs: TypeAlias = tuple[mx.array, mx.array, FlowLayoutArrays, mx.array,
                                  mx.array, mx.array, mx.array, mx.array]
FlowTemplateInputs: TypeAlias = tuple[mx.array, mx.array, FlowLayoutArrays, mx.array,
                                     mx.array, mx.array]


def prepare_action_inputs(actions: Sequence[tuple[str, ...] | None],
                          references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                          object_offsets: Sequence[int], *, capacity: int | None = None
                          ) -> ActionArrayInputs:
    host = prepare_host_action_inputs(actions, references, layouts, object_offsets, capacity=capacity)
    return cast(ActionArrayInputs, consume_arrays(host))


@dataclass(frozen=True)
class PreparedFlowGroup:
    inputs: FlowGroupInputs
    indices: tuple[int, ...]
    shapes: tuple[tuple[int, int], ...]


def attach_flow_noise(templates: Sequence[FlowTemplateInputs], metadata: Sequence[FlowGroupMetadata],
                       noises: Sequence[FlowNoise], *, validate_targets: bool = True
                       ) -> tuple[PreparedFlowGroup, ...]:
    """Attach GPU noise/time to previously lowered deterministic inputs."""
    if sum(len(info.indices) for info in metadata) != len(noises):
        raise ValueError('Flow array supervision batch size mismatch')
    groups = []
    for template, info in zip(templates, metadata, strict=True):
        indices, entities, layout, clean, weights, active = template
        padded = (*info.indices, *((info.indices[0],) * (indices.shape[0] - len(info.indices))))
        noisy, times, targets = [], [], []
        slots = clean.shape[1]
        for row, index in enumerate(padded):
            length = info.shapes[row if row < len(info.indices) else 0][0]
            noise = noises[index]
            if noise.target.shape != (length,) or noise.categories.shape != (length,):
                raise ProtocolError('Flow target does not match its complete action layout')
            if validate_targets and not bool(mx.all(noise.target == clean[row, :length])):
                raise ProtocolError('Flow noise target is bound to a different action')
            noisy.append(mx.pad(noise.categories, [(0, slots - length)]))
            targets.append(mx.pad(noise.target, [(0, slots - length)]))
            times.append(noise.time)
        groups.append(PreparedFlowGroup((indices, entities, layout, mx.stack(noisy), mx.stack(times),
            clean if validate_targets else mx.stack(targets), weights, active), info.indices, info.shapes))
    return tuple(groups)


def prepare_flow_groups(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                        object_offsets: Sequence[int], object_sentinel: int,
                        noises: Sequence[FlowNoise]) -> tuple[PreparedFlowGroup, ...]:
    """Bound bucket work and lower labels/noise without closing over examples."""
    if not (len(references) == len(layouts) == len(object_offsets) == len(noises)):
        raise ValueError('Flow array supervision batch size mismatch')
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, (refs, layout) in enumerate(zip(references, layouts, strict=True)):
        shape = (flow_capacity(len(layout.roles)), flow_capacity(max(map(len, layout.domains))),
                 flow_capacity(len(refs)))
        buckets.setdefault(shape, []).append(index)
    result = []
    for (slots, categories, entities), indices in sorted(buckets.items()):
        limit = max(1, min(32, 8192 // (slots * categories),
                           262144 // (slots * (slots + entities + 1))))
        # Full groups and the final power-of-two group have bounded structures.
        limit = 1 << (limit.bit_length() - 1)
        for start in range(0, len(indices), limit):
            group = indices[start:start + limit]
            batch = flow_capacity(len(group))
            padded_indices = [*group, *([group[0]] * (batch - len(group)))]
            inputs = prepare_flow_layout([references[index] for index in padded_indices],
                                         [layouts[index] for index in padded_indices],
                                         entity_capacity=entities)
            object_indices = np.full((batch, entities), object_sentinel, dtype=np.int32)
            weights = np.zeros((batch, slots), dtype=np.float32)
            noisy, targets, times = [], [], []
            for row, index in enumerate(padded_indices):
                layout, noise = layouts[index], noises[index]
                if noise.target.shape != (len(layout.roles),):
                    raise ProtocolError('Flow target does not match its complete action layout')
                object_indices[row, :len(references[index])] = np.arange(
                    object_offsets[index], object_offsets[index] + len(references[index]))
                noisy.append(mx.pad(noise.categories, [(0, slots - len(layout.roles))]))
                targets.append(mx.pad(noise.target, [(0, slots - len(layout.roles))]))
                times.append(noise.time)
                if row < len(group):
                    if layout.unordered:
                        mode = int(len(layout.domains[0]) > 1)
                        weights[row, 1 - mode:len(layout.roles)] = 1. / max(
                            1, len(layout.candidate_references) + mode)
                    else:
                        weights[row, :len(layout.roles)] = 1. / len(layout.roles)
            result.append(PreparedFlowGroup((mx.array(padded_indices), mx.array(object_indices),
                inputs, mx.stack(noisy), mx.stack(times), mx.stack(targets), mx.array(weights),
                mx.array(np.arange(batch) < len(group))),
                tuple(group), tuple((len(layouts[index].roles), max(map(len, layouts[index].domains)))
                                    for index in group)))
    return tuple(result)
