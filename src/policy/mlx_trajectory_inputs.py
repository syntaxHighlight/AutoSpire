"""CPU lowering for complete actions, packed histories and Flow supervision.

The tuples in this module contain only arrays. Public references, layouts and
trajectory boundaries are resolved here, before differentiation or compilation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import mlx.core as mx

from encoding.mlx_field_inputs import consume_arrays
from game.observation import ProtocolError
from policy.host_flow_inputs import FlowCategoryIndices
from policy.host_trajectory_inputs import FlowGroupMetadata, prepare_flow_templates
from policy.host_trajectory_inputs import prepare_action_inputs as prepare_host_action_inputs
from policy.mlx_flow import ActionLayout, FlowNoise
from policy.mlx_flow_inputs import FlowLayoutArrays, prepare_category_adapter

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
    categories: FlowCategoryIndices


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
            # Padded rows repeat the first valid decision, whose target has
            # already been checked. Keep one host synchronization per decision.
            if (validate_targets and row < len(info.indices)
                    and not bool(mx.all(noise.target == clean[row, :length]))):
                raise ProtocolError('Flow noise target is bound to a different action')
            noisy.append(mx.pad(noise.categories, [(0, slots - length)]))
            targets.append(mx.pad(noise.target, [(0, slots - length)]))
            times.append(noise.time)
        # Fixed valid-field normalization with inverse mask-probability weight.
        # Do not normalize by the random number of masked fields.
        weights = weights * (mx.stack(noisy) == -1) / mx.maximum(1. - mx.stack(times)[:, None], 1e-5)
        adapter = prepare_category_adapter(info.categories, slots)
        groups.append(PreparedFlowGroup((indices, entities, layout, adapter.encode(mx.stack(noisy)), mx.stack(times),
            adapter.encode(clean if validate_targets else mx.stack(targets)),
            weights, active), info.indices, info.shapes, info.categories))
    return tuple(groups)


def prepare_flow_groups(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                        object_offsets: Sequence[int], object_sentinel: int,
                        noises: Sequence[FlowNoise]) -> tuple[PreparedFlowGroup, ...]:
    host, metadata = prepare_flow_templates(references, layouts, object_offsets,
                                            object_sentinel, [None] * len(layouts))
    templates = cast(tuple[FlowTemplateInputs, ...], consume_arrays(host))
    return attach_flow_noise(templates, metadata, noises, validate_targets=False)
