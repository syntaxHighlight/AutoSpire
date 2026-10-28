"""Pure MLX ordinary-decision Scene/GDN/Flow model on public observations."""

import json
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

from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.action_structure import ACTION_SYMBOLS
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.mlx_attention import RMSNorm
from policy.mlx_config import MODEL_VERSION, MLXPolicyConfig
from policy.mlx_flow import ActionLayout, FlowHead, FlowNoise, endpoint_loss
from policy.mlx_gdn import GDNTrace, LayerState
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
    history: tuple[LayerState, ...]
    layout: ActionLayout


class CompleteActionEncoder(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.trace_dimension
        self.operations = Embedding(len(ACTION_SYMBOLS), width)
        self.objects = Linear(config.dimension, width, bias=False)
        self.roles = Embedding(3, width)
        self.count = Embedding(3, width)
        self.input = Linear(width, width, bias=False)
        self.output = Linear(width, width, bias=False)
        self.norm = RMSNorm(width)

    def __call__(self, action: tuple[str, ...], scene: EncodedScene) -> mx.array:
        values = [self.operations.weight[ACTION_SYMBOLS.index(action[0])]]
        for token in action[1:]:
            try:
                values.append(self.objects(scene.objects[scene.references.index(token)]))
            except ValueError as error:
                raise ProtocolError('historical action reference lacks its original entity') from error
        rows = mx.stack(values) + self.roles(mx.arange(len(values)))
        # Nonlinearity before pooling keeps source and target roles distinct.
        pooled = silu(self.input(rows)).mean(axis=0) + self.count.weight[len(action) - 1]
        return self.output(self.norm(pooled))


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
        self._weight_version = 0
        self._training_key = mx.random.key(seed)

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

    def parameter_arrays(self) -> dict[str, mx.array]:
        result: list[tuple[str, mx.array]] = []
        # The upstream tree method returns MLX arrays but lacks annotations.
        tree_flatten(self.parameters(), destination=result)  # type: ignore[no-untyped-call]
        return dict(result)

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        metadata = dict(model_version=MODEL_VERSION, config=asdict(self.policy_config),
                        vocabulary=asdict(self.vocabulary))
        (path / 'config.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
        mx.save_safetensors(path / 'model.safetensors', self.parameter_arrays())

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'MLXPolicy':
        path = Path(directory)
        raw = json.loads((path / 'config.json').read_text())
        if not isinstance(raw, dict) or raw.get('model_version') != MODEL_VERSION:
            raise ProtocolError('incompatible MLX model identity; train this architecture from scratch')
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
        return model

    def decision_features(self, observation: Observation, space: ActionSpace, *,
                          history: tuple[LayerState, ...] | None = None) -> DecisionFeatures:
        layout = ActionLayout.from_structure(space.structure)
        scene = self.scene(SceneInputAdapter().encode(observation), required_refs=space.structure.references)
        if any(ref not in scene.references for ref in space.structure.references):
            raise ProtocolError('legal MLX command references an unencoded entity')
        event = self.scene_input(scene.summary) + self.event_types.weight[0]
        hidden, next_history = self.trace(event[None, None], history)
        return DecisionFeatures(scene, hidden[0, 0], next_history, layout)

    def commit_action(self, features: DecisionFeatures, action: tuple[str, ...]
                      ) -> tuple[LayerState, ...]:
        features.layout.target(action)
        event = self.action_input(self.action_encoder(action, features.scene)) + self.event_types.weight[1]
        _, history = self.trace(event[None, None], features.history)
        return history

    def flow_endpoint_logits(self, features: DecisionFeatures, noisy: mx.array,
                             time: mx.array) -> mx.array:
        return self.flow(features.state, features.scene.objects, features.scene.references,
                         features.layout, noisy, time)

    def bc_loss(self, decisions: Sequence[DecisionInput], noises: Sequence[FlowNoise]) -> mx.array:
        if not decisions or len(decisions) != len(noises):
            raise ValueError('BC requires a nonempty decision/noise batch')
        losses = []
        for step, noise in zip(decisions, noises, strict=True):
            # Ticket 04's samples are independent real decisions. Full causal
            # trajectories and certified transition mapping enter in ticket 05.
            features = self.decision_features(step.observation, step.space)
            if step.action is None:
                raise ProtocolError('MLX BC requires a complete action label')
            if noise.target.shape != (len(features.layout.roles),) or not bool(mx.all(
                    noise.target == mx.array(features.layout.target(step.action)))):
                raise ProtocolError('Flow noise target is bound to a different action')
            logits = self.flow_endpoint_logits(features, noise.categories, noise.time)
            losses.append(endpoint_loss(logits, noise.target))
        return mx.stack(losses).mean()
