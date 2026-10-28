"""Pure MLX shared Scene/GDN/Flow/value model on public observations."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Protocol

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.utils import tree_flatten

from encoding.arrays import ArraySceneInput
from encoding.map_input import CachedMapInput, MapVersion, prepare_cached_map_input, scene_map_input
from encoding.mlx_fields import SharedNumberEmbedding
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.action_structure import ACTION_SYMBOLS
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.iql import ValueHead
from policy.mlx_actions import ROLES
from policy.mlx_attention import RMSNorm
from policy.mlx_config import MODEL_VERSION, MLXPolicyConfig
from policy.mlx_crystal import COORDINATE_ROLES, crystal_actions
from policy.mlx_flow import ActionLayout, FlowHead, FlowNoise, endpoint_loss
from policy.mlx_gdn import GDNTrace, LayerState
from policy.mlx_precision import configure_compute_layers, embedding_weight
from policy.mlx_scene import EncodedScene, QuerySceneEncoder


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

    @property
    def decision_count(self) -> int:
        return len(self.decisions)


class CompleteActionEncoder(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.trace_dimension
        self.operations = Embedding(len(ACTION_SYMBOLS), width)
        self.objects = Linear(config.dimension, width, bias=False)
        self.tools = Embedding(2, width)
        self.coordinates = Linear(3, width, bias=False)
        self.roles = Embedding(len(ROLES), width)
        self.selection_modes = Embedding(2, width)
        self.numbers = SharedNumberEmbedding(8)
        self.count = Linear(8, width, bias=False)
        self.input = Linear(width, width, bias=False)
        self.output = Linear(width, width, bias=False)
        self.norm = RMSNorm(width)

    def __call__(self, action: tuple[str, ...], scene: EncodedScene,
                 layout: ActionLayout) -> mx.array:
        return self.encode_many([action], [scene], [layout])[0]

    def encode_many(self, actions: Sequence[tuple[str, ...]], scenes: Sequence[EncodedScene],
                    layouts: Sequence[ActionLayout]) -> mx.array:
        """Batch object, component and output projections without permutation padding."""
        if not (len(actions) == len(scenes) == len(layouts)):
            raise ValueError('complete action encoding batch size mismatch')
        if not actions:
            return mx.zeros((0, self.roles.weight.shape[-1]))
        meanings = [layout.semantics(action) for layout, action in zip(layouts, actions, strict=True)]
        objects = []
        for semantic, scene in zip(meanings, scenes, strict=True):
            for ref in semantic.references:
                try:
                    objects.append(scene.objects[scene.references.index(ref)])
                except ValueError as error:
                    raise ProtocolError('historical action reference lacks its original entity') from error
        projected = self.objects(mx.stack(objects)) if objects else None
        components = []
        lengths = []
        offset = 0
        for action, scene, semantic in zip(actions, scenes, meanings, strict=True):
            values = [embedding_weight(self.operations)[ACTION_SYMBOLS.index(semantic.operation)]]
            for _ in semantic.references:
                assert projected is not None
                values.append(projected[offset])
                offset += 1
            roles = ['operation', *semantic.roles]
            if (scene.crystal is not None and action[0] == 'choose_option'
                    and len(action) > 1 and action[1] in scene.crystal.clicks):
                tool, x, y = scene.crystal.clicks[action[1]]
                values.append(embedding_weight(self.tools)[tool])
                numbers = mx.array([float(x), float(y)])
                coordinates = self.coordinates(mx.stack([
                    numbers / 10, mx.log1p(numbers), (numbers == 0).astype(mx.float32)], axis=-1))
                values.extend((coordinates[0], coordinates[1]))
                roles.extend(COORDINATE_ROLES)
            if semantic.unordered:
                values.append(embedding_weight(self.selection_modes)[int(semantic.cancelled)])
                roles.append('selection_mode')
            elif semantic.operation == 'select_cards':
                values.append(embedding_weight(self.operations)[ACTION_SYMBOLS.index('finish')])
                roles.append('stop')
            rows = mx.stack(values) + self.roles(mx.array([ROLES.index(role) for role in roles]))
            if semantic.operation == 'select_cards' and not semantic.unordered:
                width = rows.shape[-1]
                frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
                angles = mx.arange(len(values))[:, None] * frequencies[None]
                order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(len(values), -1)[:, :width]
                rows = rows + order.astype(rows.dtype)
            components.append(rows)
            lengths.append(len(rows))
        # Component rows are packed: no action's cardinality introduces PAD
        # states or changes another action's pooling denominator.
        transformed = silu(self.input(mx.concatenate(components)))
        pooled = []
        offset = 0
        for length in lengths:
            pooled.append(transformed[offset:offset + length].mean(axis=0))
            offset += length
        counts = self.numbers(mx.array([len(semantic.references) for semantic in meanings],
                                       dtype=mx.float32), mx.zeros((len(meanings),), dtype=mx.int32))
        return self.output(self.norm(mx.stack(pooled) + self.count(counts)))


class MLXPolicy(Module):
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

    def trajectory_features(self, trajectories: Sequence[Sequence[object]], *,
                            chunk_size: int | None = None, padding: int = 0,
                            include_last_action: bool = False,
                            recompute: bool = False) -> TrajectoryFeatures:
        if type(padding) is not int or padding < 0:
            raise ValueError('MLX trajectory padding must be nonnegative')
        prepared = self.prepare_trajectories(trajectories)
        steps = tuple(step for trajectory in prepared for step in trajectory)
        if not steps:
            raise ValueError('MLX history requires a nonempty trajectory batch')
        scenes = self.scene.encode_many([step.array_scene for step in steps],
                                        [step.space.structure.references for step in steps],
                                        max_scenes=self.scene_batch_size,
                                        entity_slots=self.scene_entity_slots, recompute=recompute)
        layouts = [ActionLayout.from_structure(step.space.structure, scene.crystal)
                   for step, scene in zip(steps, scenes, strict=True)]
        action_indices: list[int] = []
        offset = 0
        for trajectory in prepared:
            action_indices.extend(range(offset, offset + len(trajectory) - int(not include_last_action)))
            offset += len(trajectory)
        actions = []
        for index in action_indices:
            action = steps[index].action
            if action is None:
                raise ProtocolError('complete MLX history requires each previous action')
            actions.append(action)
        encoded_actions = self.action_input(self.action_features_batch(
            [scenes[index] for index in action_indices], actions,
            [layouts[index] for index in action_indices])) + embedding_weight(self.event_types)[1]
        action_events = {index: encoded_actions[row] for row, index in enumerate(action_indices)}
        events: list[mx.array] = []
        resets = []
        scene_positions = []
        action_positions: list[int | None] = []
        successors: list[int | None] = []
        slices = []
        offset = 0
        for trajectory in prepared:
            slices.append((offset, offset + len(trajectory)))
            for index, step in enumerate(trajectory):
                scene = scenes[offset]
                scene_positions.append(len(events))
                events.append(self.scene_input(scene.summary) + embedding_weight(self.event_types)[0])
                resets.append(index == 0)
                successors.append(offset + 1 if index + 1 < len(trajectory) else None)
                if index + 1 < len(trajectory) or include_last_action:
                    if step.action is None:
                        raise ProtocolError('complete MLX history requires each previous action')
                    action_positions.append(len(events))
                    events.append(action_events[offset])
                    resets.append(False)
                else:
                    action_positions.append(None)
                offset += 1
        count = len(events)
        values = mx.pad(mx.stack(events)[None], [(0, 0), (0, padding), (0, 0)])
        reset = mx.array([resets + [False] * padding])
        valid = mx.arange(count + padding)[None] < count
        hidden, history = self.trace(values, reset=reset, valid=valid, chunk_size=chunk_size,
                                     recompute=recompute)
        decisions = tuple(DecisionFeatures(scene, hidden[0, position], None,
                                           ActionLayout.from_structure(step.space.structure, scene.crystal), step.map_version)
                          for scene, step, position in zip(scenes, steps, scene_positions, strict=True))
        return TrajectoryFeatures(decisions, steps, tuple(scene_positions), tuple(action_positions),
                                   tuple(successors), tuple(slices), count, count + padding, history)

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
        events = self.action_input(self.action_features_batch([item.scene for item in features], actions,
            [item.layout for item in features])) + embedding_weight(self.event_types)[1]
        _, states = self.trace(events[:, None], self._merge_histories([item.history for item in features]))
        return tuple(tuple(LayerState(layer.memory[row:row + 1], layer.convolution[row:row + 1])
                           for layer in states) for row in range(len(features)))

    def flow_endpoint_logits(self, features: DecisionFeatures, noisy: mx.array,
                             time: mx.array) -> mx.array:
        return self.flow(features.state, features.scene.objects, features.scene.references,
                         features.layout, noisy, time)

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
