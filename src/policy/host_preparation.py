"""Model-independent CPU preparation shared by online decisions and data loaders.

Only ``inputs`` and ``flow_inputs`` cross the numerical boundary. Metadata retains public action
semantics, original map versions and trajectory order for restore/display. No
weights, embeddings, Flow noise or GPU random state are read or cached here.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

from encoding.arrays import ArraySceneInput
from encoding.host_field_inputs import HostArray
from encoding.map_input import (
    CachedMapInput,
    MapVersion,
    PreparedMapInput,
    prepare_cached_map_input,
    scene_map_input,
)
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.action_layout import ActionLayout
from policy.host_scene_inputs import HostSceneArrayInputs, SceneGroupMetadata, prepare_scene_groups
from policy.host_trajectory_inputs import (
    FlowGroupMetadata,
    HostActionArrayInputs,
    HostFlowTemplateInputs,
    HostHistoryArrayInputs,
    prepare_action_inputs,
    prepare_flow_templates,
)
from policy.mlx_crystal import crystal_actions

HostTrajectoryInputs: TypeAlias = tuple[tuple[HostSceneArrayInputs, ...], HostArray,
                                        HostActionArrayInputs, HostHistoryArrayInputs]


@dataclass(frozen=True)
class HostPreparationConfig:
    max_decisions: int = 32768
    scene_batch_size: int = 32
    scene_entity_slots: int = 8192

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError('host preparation budgets must be positive integers')


@dataclass(frozen=True)
class RawDecision:
    observation: Observation
    space: ActionSpace
    action: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PreparedDecision:
    array_scene: ArraySceneInput
    space: ActionSpace
    action: tuple[str, ...] | None
    map_version: MapVersion | None


@dataclass(frozen=True)
class TrajectoryMetadata:
    groups: tuple[SceneGroupMetadata, ...]
    steps: tuple[PreparedDecision, ...]
    layouts: tuple[ActionLayout, ...]
    references: tuple[tuple[str, ...], ...]
    object_offsets: tuple[int, ...]
    object_sentinel: int
    scene_positions: tuple[int, ...]
    action_positions: tuple[int | None, ...]
    successors: tuple[int | None, ...]
    slices: tuple[tuple[int, int], ...]
    event_count: int
    flow_groups: tuple[FlowGroupMetadata, ...]


@dataclass(frozen=True)
class HostArrayTrajectory:
    """A CPU batch with no learned values or random draws.

    Inputs preserve the numerical Scene/action/history tuple contract. Integer
    IDs/offset gathers are int32, masks bool, numeric rows/weights float32.
    Scene and Flow metadata give the unpadded rows, references and restore order;
    masked padded rows never add decisions. Object sentinels address a zero row.
    Persistent caches keep their existing vocabulary/source/schema identities;
    these batch-dependent offsets and capacities are never persisted there.
    """

    inputs: HostTrajectoryInputs
    metadata: TrajectoryMetadata
    flow_inputs: tuple[HostFlowTemplateInputs, ...]


@dataclass(frozen=True)
class HostBatchPreparer:
    vocabulary: Vocabulary
    config: HostPreparationConfig = HostPreparationConfig()

    def prepare_trajectories(self, trajectories: Sequence[Sequence[object]], *,
                             map_versions: Sequence[MapVersion | None] | None = None
                             ) -> tuple[tuple[PreparedDecision, ...], ...]:
        """Select immutable array layouts before differentiation; archives stay arrays."""
        if map_versions is not None and len(map_versions) != len(trajectories):
            raise ValueError('trajectory/map version size mismatch')
        result = []
        for index, trajectory in enumerate(trajectories):
            previous = None if map_versions is None else map_versions[index]
            rows = []
            terminal = False
            for step in trajectory:
                space = getattr(step, 'space', None)
                action = getattr(step, 'action', None)
                if not isinstance(space, ActionSpace) or terminal:
                    raise ProtocolError('MLX trajectory requires ordered public decisions')
                if space.terminal:
                    terminal = True
                    continue
                if action is not None and (not isinstance(action, tuple)
                                          or any(not isinstance(token, str) for token in action)):
                    raise ProtocolError('MLX trajectory requires a complete action label')
                arrays = getattr(step, 'array_scene', None)
                if not isinstance(arrays, ArraySceneInput):
                    observation = getattr(step, 'observation', None)
                    if not isinstance(observation, Observation):
                        raise ProtocolError('MLX decision requires an array scene or public observation')
                    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), self.vocabulary)
                cached = getattr(step, 'cached_map', None)
                proposed = getattr(step, 'prepared_map', None)
                if isinstance(cached, CachedMapInput) and cached.source is arrays:
                    prepared = prepare_cached_map_input(cached, previous)
                    arrays, previous = prepared.scene, prepared.version
                elif (isinstance(proposed, PreparedMapInput) and proposed.source is arrays
                      and proposed.required_refs == tuple(space.structure.references)
                      and proposed.previous == previous):
                    arrays, previous = proposed.scene, proposed.version
                elif isinstance(step, PreparedDecision):
                    previous = step.map_version
                else:
                    arrays, previous = scene_map_input(arrays, self.vocabulary, previous,
                                                       required_refs=space.structure.references)
                rows.append(PreparedDecision(arrays, space, action, previous))
            if not rows:
                raise ValueError('MLX trajectories require at least one nonterminal decision')
            if len(rows) > self.config.max_decisions:
                raise ProtocolError('MLX decision history budget exceeded; trajectory was not truncated')
            result.append(tuple(rows))
        return tuple(result)

    def action_layout(self, step: PreparedDecision) -> ActionLayout:
        return ActionLayout.from_structure(step.space.structure,
                                            crystal_actions(step.array_scene, self.vocabulary))

    def prepare_array_trajectory(self, trajectories: Sequence[Sequence[object]], *,
                                 include_last_action: bool = False, padding: int = 0
                                 ) -> HostArrayTrajectory:
        """Resolve CPU scene/action/history layouts once, before a numerical call."""
        if type(padding) is not int or padding < 0:
            raise ValueError('MLX trajectory padding must be nonnegative')
        prepared = self.prepare_trajectories(trajectories)
        steps = tuple(step for trajectory in prepared for step in trajectory)
        if not steps:
            raise ValueError('MLX history requires a nonempty trajectory batch')
        groups = prepare_scene_groups([step.array_scene for step in steps],
            [step.space.structure.references for step in steps], self.vocabulary, max_scenes=self.config.scene_batch_size,
            entity_slots=self.config.scene_entity_slots)
        size = len(steps)
        references: list[tuple[str, ...]] = [()] * len(steps)
        layouts: list[ActionLayout | None] = [None] * len(steps)
        object_offsets = [0] * len(steps)
        summary_indices = np.zeros(size, dtype=np.int32)
        object_offset = summary_offset = 0
        for group in groups:
            for row, index in enumerate(group.metadata.scene_indices):
                references[index] = group.metadata.references[row]
                layouts[index] = ActionLayout.from_structure(steps[index].space.structure,
                                                              group.metadata.crystals[row])
                object_offsets[index] = object_offset + group.metadata.object_offsets[row]
                summary_indices[index] = summary_offset + row
            object_offset += group.inputs[1][-1].shape[0]
            summary_offset += group.inputs[-3].shape[0]
        resolved_layouts = tuple(layout for layout in layouts if layout is not None)
        if len(resolved_layouts) != len(steps):
            raise ValueError('Scene preparation omitted a trajectory decision')
        action_inputs = prepare_action_inputs([step.action for step in steps], references,
            resolved_layouts, object_offsets, capacity=size)
        event_indices: list[int] = []
        resets: list[bool] = []
        scene_positions = []
        action_positions: list[int | None] = []
        successors: list[int | None] = []
        slices = []
        offset = 0
        for trajectory in prepared:
            slices.append((offset, offset + len(trajectory)))
            for index, step in enumerate(trajectory):
                scene_positions.append(len(event_indices))
                event_indices.append(offset)
                resets.append(index == 0)
                successors.append(offset + 1 if index + 1 < len(trajectory) else None)
                if index + 1 < len(trajectory) or include_last_action:
                    if step.action is None:
                        raise ProtocolError('complete MLX history requires each previous action')
                    action_positions.append(len(event_indices))
                    event_indices.append(size + offset)
                    resets.append(False)
                else:
                    action_positions.append(None)
                offset += 1
        count = len(event_indices)
        positions = count + padding
        event_indices.extend([0] * (positions - count))
        resets.extend([False] * (positions - count))
        scene_gather = np.zeros(size, dtype=np.int32)
        scene_gather[:len(steps)] = scene_positions
        history_inputs: HostHistoryArrayInputs = (np.array(event_indices, dtype=np.int32), scene_gather,
            np.array([resets], dtype=np.bool_), np.arange(positions)[None] < count,
            np.arange(size) < len(steps), np.array(count, dtype=np.int32))
        flow_inputs, flow_groups = prepare_flow_templates(references, resolved_layouts,
            object_offsets, object_offset, [step.action for step in steps])
        return HostArrayTrajectory((tuple(group.inputs for group in groups),
            summary_indices, action_inputs, history_inputs), TrajectoryMetadata(tuple(group.metadata for group in groups), steps,
            resolved_layouts, tuple(references), tuple(object_offsets), object_offset,
            tuple(scene_positions), tuple(action_positions), tuple(successors), tuple(slices), count,
            flow_groups), flow_inputs)

