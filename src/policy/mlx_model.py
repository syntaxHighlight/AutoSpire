"""Pure MLX shared Scene/GDN/Flow/value model on public observations."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx
import numpy as np
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten

from encoding.arrays import ArraySceneInput
from encoding.map_input import CachedMapInput, MapVersion, prepare_cached_map_input, scene_map_input
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.iql import ValueHead
from policy.mlx_config import MODEL_VERSION, MLXPolicyConfig
from policy.mlx_crystal import crystal_actions
from policy.mlx_execution import execute, execution_for
from policy.mlx_flow import ActionLayout, FlowHead, FlowNoise, PreparedFlow, endpoint_loss
from policy.mlx_flow_inputs import flow_capacity
from policy.mlx_gdn import GDNTrace, LayerState
from policy.mlx_policy_arrays import (
    CompleteActionEncoder,
    OnlineArrayOutputs,
    PolicyArrayCore,
    TrajectoryArrayInputs,
    TrajectoryArrayOutputs,
)
from policy.mlx_precision import configure_compute_layers, embedding_weight
from policy.mlx_scene import EncodedScene, QuerySceneEncoder
from policy.mlx_scene_inputs import PreparedSceneGroup
from policy.mlx_trajectory_inputs import (
    HistoryArrayInputs,
    PreparedFlowGroup,
    prepare_action_inputs,
    prepare_flow_groups,
)


class DecisionInput(Protocol):
    @property
    def observation(self) -> Observation: ...
    @property
    def space(self) -> ActionSpace: ...
    @property
    def action(self) -> tuple[str, ...] | None: ...


@dataclass(frozen=True)
class RawDecision:
    observation: Observation
    space: ActionSpace
    action: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DecisionFeatures:
    scene: EncodedScene
    state: mx.array
    history: tuple[LayerState, ...] | None
    layout: ActionLayout
    map_version: MapVersion | None = None
    scene_event: mx.array | None = None


@dataclass(frozen=True)
class PreparedDecision:
    array_scene: ArraySceneInput
    space: ActionSpace
    action: tuple[str, ...] | None
    map_version: MapVersion | None


@dataclass(frozen=True)
class TrajectoryFeatures:
    decisions: tuple[DecisionFeatures, ...]
    steps: tuple[PreparedDecision, ...]
    scene_positions: tuple[int, ...]
    action_positions: tuple[int | None, ...]
    successors: tuple[int | None, ...]
    trajectory_slices: tuple[tuple[int, int], ...]
    event_count: int
    physical_positions: int
    history: tuple[LayerState, ...]
    complete_actions: mx.array | None = None

    @property
    def decision_count(self) -> int:
        return len(self.decisions)


@dataclass(frozen=True)
class PreparedArrayTrajectory:
    inputs: TrajectoryArrayInputs
    groups: tuple[PreparedSceneGroup, ...]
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


class MLXPolicy(PolicyArrayCore):
    model_version = MODEL_VERSION

    def __init__(self, vocabulary: Vocabulary, config: MLXPolicyConfig | None = None, *,
                 seed: int = 0) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.vocabulary = vocabulary
        self.policy_config = config or MLXPolicyConfig()
        config = self.policy_config
        self.scene = QuerySceneEncoder(vocabulary, config)
        self.scene_input = Linear(config.trace_dimension, config.trace_dimension, bias=False)
        self.action_input = Linear(config.trace_dimension, config.trace_dimension, bias=False)
        self.event_types = Embedding(2, config.trace_dimension)
        self.action_encoder = CompleteActionEncoder(config)
        self.trace = GDNTrace(config.trace_dimension, config.trace_layers, config.trace_loops)
        self.flow = FlowHead(config)
        self.value_head = ValueHead(config.trace_dimension)
        self.q_action_encoder = Linear(config.trace_dimension, config.trace_dimension, bias=False)
        self._weight_version = 0
        self._training_key = mx.random.key(seed)
        self.scene_batch_size = 32
        self.scene_entity_slots = 8192
        self.graph_chunk_size: int | None = 64
        self.graph_recompute = True
        self.set_compute_dtype(mx.float32)

    @property
    def compute_dtype(self) -> mx.Dtype:
        return self._compute_dtype

    def set_compute_dtype(self, dtype: mx.Dtype) -> None:
        """Keep FP32 masters and value readouts while selecting backbone arithmetic."""
        if dtype not in (mx.float32, mx.bfloat16):
            raise ValueError('policy compute precision must be float32 or bfloat16')
        self._compute_dtype = dtype
        configure_compute_layers(self, dtype)
        # The EMA model retains only the complete Q path, so V/Flow may have
        # been pruned before runtime configuration.
        for name in ('value_head', 'q_action_encoder'):
            module = self.get(name)
            if isinstance(module, Module):
                configure_compute_layers(module, mx.float32)
        for layer in self.trace.layers:
            configure_compute_layers(layer.decay, mx.float32)
            configure_compute_layers(layer.beta, mx.float32)
        execution = execution_for(self)
        if execution is not None:
            execution.invalidate()

    def set_graph_options(self, chunk_size: int | None, recompute: bool) -> None:
        """Static numerical scheduling changes invalidate compiled callables."""
        if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
            raise ValueError('GDN chunk size must be positive')
        if self.graph_chunk_size == chunk_size and self.graph_recompute == recompute:
            return
        self.graph_chunk_size, self.graph_recompute = chunk_size, recompute
        execution = execution_for(self)
        if execution is not None:
            # The owner of a shared policy may also have compiled Q objectives.
            execution.invalidate()

    @property
    def training_key(self) -> mx.array:
        return self._training_key

    def commit_training_key(self, key: mx.array) -> None:
        self._training_key = key

    @property
    def weight_version(self) -> int:
        return self._weight_version

    def mark_updated(self) -> None:
        self._weight_version += 1

    def optimizer_output_heads(self) -> tuple[Module, ...]:
        return (self.flow.output, self.value_head.output)

    def predict_v(self, features: Sequence[DecisionFeatures]) -> mx.array:
        """Read action-before values at the explicitly mapped Scene positions."""
        return self.value_head(mx.stack([item.state for item in features]))

    def parameter_arrays(self) -> dict[str, mx.array]:
        result: list[tuple[str, mx.array]] = []
        # The upstream tree method returns MLX arrays but lacks annotations.
        tree_flatten(self.parameters(), destination=result)  # type: ignore[no-untyped-call]
        return dict(result)

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        metadata = dict(model_version=MODEL_VERSION, config=asdict(self.policy_config),
                        vocabulary=asdict(self.vocabulary),
                        compute_precision='bf16' if self.compute_dtype == mx.bfloat16 else 'fp32')
        (path / 'config.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
        mx.save_safetensors(path / 'model.safetensors', self.parameter_arrays())

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'MLXPolicy':
        path = Path(directory)
        raw = json.loads((path / 'config.json').read_text())
        if not isinstance(raw, dict) or raw.get('model_version') != MODEL_VERSION:
            raise ProtocolError('incompatible MLX model identity; train this architecture from scratch')
        precision = raw.get('compute_precision', 'fp32')
        if precision not in ('fp32', 'bf16'):
            raise ProtocolError('invalid saved MLX compute precision')
        config = raw.get('config')
        if (not isinstance(config, dict) or set(config) != {field.name for field in fields(MLXPolicyConfig)}
                or any(type(value) is not int for value in config.values())):
            raise ProtocolError('invalid MLX model configuration')
        dimensions = {name: value for name, value in config.items() if isinstance(value, int)}
        vocabulary = raw.get('vocabulary')
        if not isinstance(vocabulary, dict):
            raise ProtocolError('invalid saved MLX vocabulary')
        categories = vocabulary.get('categories')
        relations = vocabulary.get('relations')
        if (not isinstance(categories, dict) or not isinstance(relations, list)
                or any(not isinstance(name, str) for name in relations)
                or any(not isinstance(name, str) or not isinstance(values, list)
                       or any(not isinstance(value, str) for value in values)
                       for name, values in categories.items())):
            raise ProtocolError('invalid saved MLX vocabulary domains')
        protocol, build = vocabulary.get('protocol'), vocabulary.get('game_build')
        catalog = vocabulary.get('catalog_fingerprint')
        if (not isinstance(protocol, str) or not isinstance(build, str)
                or catalog is not None and not isinstance(catalog, str)):
            raise ProtocolError('invalid saved MLX vocabulary identity')
        restored = Vocabulary({name: tuple(values) for name, values in categories.items()},
                              tuple(relations), protocol, build, catalog)
        model = cls(restored, MLXPolicyConfig(**dimensions))
        model.load_weights(str(path / 'model.safetensors'), strict=True)
        model.set_dtype(mx.float32)
        model.set_compute_dtype(mx.bfloat16 if precision == 'bf16' else mx.float32)
        return model

    def decision_features(self, observation: Observation, space: ActionSpace, *,
                          history: tuple[LayerState, ...] | None = None,
                          map_version: MapVersion | None = None) -> DecisionFeatures:
        return self.decision_features_batch([observation], [space], histories=[history],
                                             map_versions=[map_version])[0]

    def _merge_histories(self, histories: Sequence[tuple[LayerState, ...] | None]
                         ) -> tuple[LayerState, ...] | None:
        example = next((history for history in histories if history is not None), None)
        if example is None:
            return None
        if any(history is not None and len(history) != len(example) for history in histories):
            raise ProtocolError('MLX batched histories have incompatible layer counts')
        return tuple(LayerState(
            mx.concatenate([mx.zeros_like(layer.memory) if history is None else history[index].memory
                            for history in histories]),
            mx.concatenate([mx.zeros_like(layer.convolution) if history is None else history[index].convolution
                            for history in histories])) for index, layer in enumerate(example))

    def decision_features_batch(self, observations: Sequence[Observation], spaces: Sequence[ActionSpace], *,
                                histories: Sequence[tuple[LayerState, ...] | None],
                                map_versions: Sequence[MapVersion | None]) -> tuple[DecisionFeatures, ...]:
        if not (len(observations) == len(spaces) == len(histories) == len(map_versions)):
            raise ValueError('MLX decision batch size mismatch')
        if not observations:
            return ()
        prepared = self.prepare_trajectories([(RawDecision(observation, space),)
                                             for observation, space in zip(observations, spaces, strict=True)],
                                            map_versions=map_versions)
        scenes = self.scene.encode_many([rows[0].array_scene for rows in prepared],
                                        [space.structure.references for space in spaces],
                                        max_scenes=self.scene_batch_size,
                                        entity_slots=self.scene_entity_slots)
        for scene, space in zip(scenes, spaces, strict=True):
            if any(ref not in scene.references for ref in space.structure.references):
                raise ProtocolError('legal MLX command references an unencoded entity')
        events = mx.stack([self.scene_input(scene.summary) + embedding_weight(self.event_types)[0]
                           for scene in scenes])
        hidden, states = self.trace(events[:, None], self._merge_histories(histories))
        return tuple(DecisionFeatures(scene, hidden[row, 0],
                                       tuple(LayerState(layer.memory[row:row + 1], layer.convolution[row:row + 1])
                                             for layer in states),
                                       ActionLayout.from_structure(space.structure, scene.crystal), prepared[row][0].map_version,
                                       events[row])
                     for row, (scene, space) in enumerate(zip(scenes, spaces, strict=True)))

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
                if isinstance(cached, CachedMapInput) and cached.source is arrays:
                    prepared = prepare_cached_map_input(cached, previous)
                    arrays, previous = prepared.scene, prepared.version
                elif isinstance(step, PreparedDecision):
                    previous = step.map_version
                else:
                    arrays, previous = scene_map_input(arrays, self.vocabulary, previous,
                                                       required_refs=space.structure.references)
                rows.append(PreparedDecision(arrays, space, action, previous))
            if not rows:
                raise ValueError('MLX trajectories require at least one nonterminal decision')
            if len(rows) > self.policy_config.max_decisions:
                raise ProtocolError('MLX decision history budget exceeded; trajectory was not truncated')
            result.append(tuple(rows))
        return tuple(result)

    def action_layout(self, step: PreparedDecision) -> ActionLayout:
        return ActionLayout.from_structure(step.space.structure,
                                            crystal_actions(step.array_scene, self.vocabulary))

    def prepare_array_trajectory(self, trajectories: Sequence[Sequence[object]], *,
                                 include_last_action: bool = False, padding: int = 0
                                 ) -> PreparedArrayTrajectory:
        """Resolve CPU scene/action/history layouts once, before a numerical call."""
        if type(padding) is not int or padding < 0:
            raise ValueError('MLX trajectory padding must be nonnegative')
        prepared = self.prepare_trajectories(trajectories)
        steps = tuple(step for trajectory in prepared for step in trajectory)
        if not steps:
            raise ValueError('MLX history requires a nonempty trajectory batch')
        groups = self.scene.prepare_many([step.array_scene for step in steps],
            [step.space.structure.references for step in steps], max_scenes=self.scene_batch_size,
            entity_slots=self.scene_entity_slots)
        size = len(steps)
        references: list[tuple[str, ...]] = [()] * len(steps)
        layouts: list[ActionLayout | None] = [None] * len(steps)
        object_offsets = [0] * len(steps)
        summary_indices = np.zeros(size, dtype=np.int32)
        object_offset = summary_offset = 0
        for group in groups:
            for row, index in enumerate(group.scene_indices):
                references[index] = group.references[row]
                layouts[index] = ActionLayout.from_structure(steps[index].space.structure,
                                                              group.crystals[row])
                object_offsets[index] = object_offset + group.object_offsets[row]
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
        history_inputs: HistoryArrayInputs = (mx.array(event_indices), mx.array(scene_gather),
            mx.array([resets]), mx.array(np.arange(positions)[None] < count),
            mx.array(np.arange(size) < len(steps)), mx.array(count))
        return PreparedArrayTrajectory((tuple(group.inputs for group in groups),
            mx.array(summary_indices), action_inputs, history_inputs), groups, steps,
            resolved_layouts, tuple(references), tuple(object_offsets), object_offset,
            tuple(scene_positions), tuple(action_positions), tuple(successors), tuple(slices), count)

    def generate_online_batch(self, observations: Sequence[Observation], spaces: Sequence[ActionSpace], *,
                               histories: Sequence[tuple[LayerState, ...] | None],
                               map_versions: Sequence[MapVersion | None], keys: Sequence[mx.array],
                               sample: bool
                               ) -> tuple[tuple[DecisionFeatures, ...], list[tuple[str, ...]],
                                          list[mx.array], list[mx.array]]:
        """CPU transport and legal projection around the complete online array graph."""
        rows = self.prepare_trajectories([(RawDecision(observation, space),)
            for observation, space in zip(observations, spaces, strict=True)], map_versions=map_versions)
        prepared = self.prepare_array_trajectory(rows)
        noises = tuple(FlowNoise(mx.zeros((len(layout.roles),), dtype=mx.int32), mx.array(0.),
                                  mx.zeros((len(layout.roles),), dtype=mx.int32))
                       for layout in prepared.layouts)
        groups = prepare_flow_groups(prepared.references, prepared.layouts, prepared.object_offsets,
                                     prepared.object_sentinel, noises)
        merged = self._merge_histories(histories)
        size = prepared.inputs[1].shape[0]
        extra = size - len(rows)
        history_arrays = () if merged is None else tuple((
            mx.pad(layer.memory, [(0, extra), *[(0, 0)] * (layer.memory.ndim - 1)]),
            mx.pad(layer.convolution, [(0, extra), *[(0, 0)] * (layer.convolution.ndim - 1)]))
            for layer in merged)
        indices = prepared.inputs[1]
        key_array = mx.pad(mx.stack(list(keys)), [(0, extra), (0, 0)])
        result = cast(OnlineArrayOutputs, execute(self, 'global', 'online_arrays',
            tuple(group.inputs for group in prepared.groups), indices, history_arrays,
            tuple(group.inputs for group in groups), key_array,
            mx.arange(self.policy_config.flow_steps, dtype=mx.float32) / self.policy_config.flow_steps,
            mx.array(sample)))
        hidden, outputs, states, events, packed_scores, packed_log_scores, new_keys = result
        score_rows = self.unpack_flow_arrays(groups, packed_scores, len(rows))
        log_rows = self.unpack_flow_arrays(groups, packed_log_scores, len(rows))
        if not bool(mx.all(mx.stack([mx.all(mx.isfinite(mx.exp(row))) for row in log_rows]))):
            raise ProtocolError('MLX Flow endpoint posterior is nonfinite')
        scenes: dict[int, EncodedScene] = {}
        for group, output in zip(prepared.groups, outputs, strict=True):
            scenes.update(zip(group.scene_indices, self.scene.wrap_prepared(group, output), strict=True))
        features, actions, scores = [], [], []
        for index, (step, layout, score, log_prob) in enumerate(zip(
            prepared.steps, prepared.layouts, score_rows, log_rows, strict=True,
        )):
            action, _ = layout.project(score, beam_width=self.policy_config.flow_beam_width)
            target = mx.array(layout.target(action))
            actions.append(action)
            scores.append(mx.take_along_axis(log_prob, target[:, None], axis=-1).sum())
            history = tuple(LayerState(memory[index:index + 1], convolution[index:index + 1])
                            for memory, convolution in states)
            features.append(DecisionFeatures(scenes[index], hidden[index], history, layout,
                                              step.map_version, events[index]))
        return tuple(features), actions, scores, [new_keys[index] for index in range(len(rows))]

    def prepare_array_flow(self, prepared: PreparedArrayTrajectory,
                           noises: Sequence[FlowNoise]) -> tuple[PreparedFlowGroup, ...]:
        for step, layout, noise in zip(prepared.steps, prepared.layouts, noises, strict=True):
            if step.action is None:
                raise ProtocolError('Flow training requires every complete action label')
            if noise.target.shape != (len(layout.roles),) or not bool(mx.all(
                    noise.target == mx.array(layout.target(step.action)))):
                raise ProtocolError('Flow noise target is bound to a different action')
        return prepare_flow_groups(prepared.references, prepared.layouts, prepared.object_offsets,
                                   prepared.object_sentinel, noises)

    @staticmethod
    def unpack_flow_arrays(groups: Sequence[PreparedFlowGroup], logits: Sequence[mx.array],
                           count: int) -> tuple[mx.array, ...]:
        result: dict[int, mx.array] = {}
        for group, rows in zip(groups, logits, strict=True):
            for row, (index, (slots, categories)) in enumerate(zip(group.indices, group.shapes,
                                                                  strict=True)):
                result[index] = rows[row, :slots, :categories]
        return tuple(result[index] for index in range(count))

    def trajectory_features(self, trajectories: Sequence[Sequence[object]], *,
                            chunk_size: int | None = None, padding: int = 0,
                            include_last_action: bool = False,
                            recompute: bool = False) -> TrajectoryFeatures:
        if type(padding) is not int or padding < 0:
            raise ValueError('MLX trajectory padding must be nonnegative')
        self.set_graph_options(chunk_size, recompute)
        execution = execution_for(self)
        prepared = self.prepare_array_trajectory(trajectories,
            include_last_action=include_last_action, padding=padding)
        if execution is not None and execution.mode == 'global':
            from policy.mlx_bounded import Tape, trajectory

            features = trajectory(Tape(self, training=False), self, prepared)
            outputs: TrajectoryArrayOutputs = (
                cast(mx.array, features.states.value), cast(mx.array, features.actions.value),
                cast(mx.array, features.objects.value),
                tuple(cast(tuple[mx.array, mx.array], value.value) for value in features.scenes),
                cast(tuple[tuple[mx.array, mx.array], ...], features.history.value))
        else:
            # Materialization is an eager scheduling boundary. Both paths use
            # the same Scene/action/history arithmetic and preserve all VJPs.
            scene_outputs = []
            for group in prepared.groups:
                value = (checkpoint(self.scene, self.scene.execute_prepared)(group.inputs)
                         if recompute else self.scene.execute_prepared(group.inputs))
                mx.eval(value)
                scene_outputs.append(value)
            outputs = self.history_arrays(tuple(scene_outputs), *prepared.inputs[1:])
        hidden, encoded, _, scenes, states = outputs
        scenes_by_index: dict[int, EncodedScene] = {}
        for group, output in zip(prepared.groups, scenes, strict=True):
            scenes_by_index.update(zip(group.scene_indices,
                self.scene.wrap_prepared(group, output), strict=True))
        decisions = tuple(DecisionFeatures(scenes_by_index[index], hidden[index], None,
            prepared.layouts[index], step.map_version) for index, step in enumerate(prepared.steps))
        return TrajectoryFeatures(decisions, prepared.steps, prepared.scene_positions,
            prepared.action_positions, prepared.successors, prepared.slices, prepared.event_count,
            prepared.event_count + padding,
            tuple(LayerState(memory, convolution) for memory, convolution in states),
            encoded[:len(prepared.steps)])

    def action_features(self, scene: EncodedScene, action: tuple[str, ...],
                        layout: ActionLayout) -> mx.array:
        """Encode the same validated complete-action meaning for history and Q."""
        return self.action_encoder(action, scene, layout)

    def action_features_batch(self, scenes: Sequence[EncodedScene], actions: Sequence[tuple[str, ...]],
                              layouts: Sequence[ActionLayout]) -> mx.array:
        return self.action_encoder.encode_many(actions, scenes, layouts)

    def action_event(self, scene: EncodedScene, action: tuple[str, ...],
                     layout: ActionLayout) -> mx.array:
        return self.action_input(self.action_features(scene, action, layout)) + embedding_weight(self.event_types)[1]

    def commit_action(self, features: DecisionFeatures, action: tuple[str, ...]
                      ) -> tuple[LayerState, ...]:
        return self.commit_actions([features], [action])[0]

    def commit_actions(self, features: Sequence[DecisionFeatures], actions: Sequence[tuple[str, ...]]
                       ) -> tuple[tuple[LayerState, ...], ...]:
        if len(features) != len(actions) or not features:
            raise ValueError('MLX action commit requires a nonempty matching batch')
        for item, action in zip(features, actions, strict=True):
            item.layout.target(action)
            if item.history is None:
                raise ProtocolError('offline trajectory features cannot be committed to an online session')
        execution = execution_for(self)
        if execution is not None and execution.mode == 'global':
            offsets = []
            offset = 0
            for item in features:
                offsets.append(offset)
                offset += len(item.scene.references)
            size = flow_capacity(len(features))
            action_inputs = prepare_action_inputs(actions, [item.scene.references for item in features],
                [item.layout for item in features], offsets, capacity=size)
            merged = self._merge_histories([item.history for item in features])
            assert merged is not None
            extra = size - len(features)
            history_arrays = tuple((
                mx.pad(layer.memory, [(0, extra), *[(0, 0)] * (layer.memory.ndim - 1)]),
                mx.pad(layer.convolution, [(0, extra), *[(0, 0)] * (layer.convolution.ndim - 1)]))
                for layer in merged)
            objects = mx.concatenate([item.scene.objects for item in features])
            objects = mx.pad(objects, [(0, flow_capacity(objects.shape[0]) - objects.shape[0]), (0, 0)])
            flat_states = cast(tuple[tuple[mx.array, mx.array], ...], execute(self, 'global',
                'commit_actions_arrays', objects, action_inputs, history_arrays))
            return tuple(tuple(LayerState(memory[row:row + 1], convolution[row:row + 1])
                               for memory, convolution in flat_states) for row in range(len(features)))
        events = self.action_input(self.action_features_batch([item.scene for item in features], actions,
            [item.layout for item in features])) + embedding_weight(self.event_types)[1]
        _, states = self.trace(events[:, None], self._merge_histories([item.history for item in features]))
        return tuple(tuple(LayerState(layer.memory[row:row + 1], layer.convolution[row:row + 1])
                           for layer in states) for row in range(len(features)))

    def flow_endpoint_logits(self, features: DecisionFeatures, noisy: mx.array,
                             time: mx.array) -> mx.array:
        return self.flow(features.state, features.scene.objects, features.scene.references,
                         features.layout, noisy, time)

    def prepare_flow(self, features: DecisionFeatures) -> PreparedFlow:
        """Prepare one decision for a caller-owned Flow solve, without retaining it."""
        return self.flow.prepare_batch([features.state], [features.scene.objects],
                                       [features.scene.references], [features.layout])

    def flow_endpoint_logits_prepared(self, prepared: PreparedFlow, noisy: mx.array,
                                      time: mx.array) -> mx.array:
        return self.flow.forward_prepared(prepared, [noisy], [time])[0]

    def flow_endpoint_logits_batch(self, features: Sequence[DecisionFeatures],
                                   noisy: Sequence[mx.array], times: Sequence[mx.array], *,
                                   padding: int = 0) -> tuple[mx.array, ...]:
        """Group endpoint SDPA by shape and bounded padded work, preserving every candidate."""
        if not (len(features) == len(noisy) == len(times)):
            raise ValueError('Flow endpoint feature/noise batch size mismatch')
        groups: dict[tuple[int, int, int], list[int]] = {}
        for index, item in enumerate(features):
            shape = (len(item.layout.roles), max(map(len, item.layout.domains)),
                     len(item.scene.objects) + 1)
            bucket = (1 << (shape[0] - 1).bit_length(), 1 << (shape[1] - 1).bit_length(),
                      1 << (shape[2] - 1).bit_length())
            groups.setdefault(bucket, []).append(index)
        results: dict[int, mx.array] = {}
        for (slots, categories, keys), indices in groups.items():
            limit = max(1, min(32, 8192 // (slots * categories),
                               262144 // (slots * (slots + keys))))
            for start in range(0, len(indices), limit):
                group = indices[start:start + limit]
                rows = [features[index] for index in group]
                logits = self.flow.forward_batch([item.state for item in rows],
                    [item.scene.objects for item in rows], [item.scene.references for item in rows],
                    [item.layout for item in rows], [noisy[index] for index in group],
                    [times[index] for index in group], padding=padding)
                for row, index in enumerate(group):
                    layout = features[index].layout
                    results[index] = logits[row, :len(layout.roles), :max(map(len, layout.domains))]
        return tuple(results[index] for index in range(len(features)))

    def bc_trajectory_loss(self, trajectories: Sequence[Sequence[object]], noises: Sequence[FlowNoise], *,
                           chunk_size: int | None = None, recompute: bool = False) -> mx.array:
        return self.bc_trajectory_objective(trajectories, noises, chunk_size=chunk_size,
                                             recompute=recompute)[0]

    def bc_trajectory_objective(self, trajectories: Sequence[Sequence[object]],
                                noises: Sequence[FlowNoise], *, chunk_size: int | None = None,
                                recompute: bool = False) -> tuple[mx.array, tuple[mx.array, ...]]:
        """Differentiate the scalar loss and return endpoint diagnostics as auxiliary arrays."""
        memory = self.trajectory_features(trajectories, chunk_size=chunk_size, recompute=recompute)
        if len(memory.decisions) != len(noises):
            raise ValueError('BC requires a nonempty decision/noise batch')
        losses = []
        logits_batch = self.flow_endpoint_logits_batch(memory.decisions,
            [noise.categories for noise in noises], [noise.time for noise in noises])
        for step, features, noise, logits in zip(memory.steps, memory.decisions, noises,
                                                logits_batch, strict=True):
            if step.action is None:
                raise ProtocolError('MLX BC requires a complete action label')
            if noise.target.shape != (len(features.layout.roles),) or not bool(mx.all(
                    noise.target == mx.array(features.layout.target(step.action)))):
                raise ProtocolError('Flow noise target is bound to a different action')
            losses.append(endpoint_loss(logits, noise.target, features.layout))
        return mx.stack(losses).mean(), logits_batch

    def bc_loss(self, decisions: Sequence[DecisionInput], noises: Sequence[FlowNoise]) -> mx.array:
        return self.bc_trajectory_loss([(step,) for step in decisions], noises)
