"""One MLX online Scene/Trace for Flow, pre-action V and complete-action twin Q."""

from collections.abc import Sequence

import mlx.core as mx
from mlx.nn.layers.base import Module

from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError
from policy.iql import QTargetEMA, TwinQHead, TwinQPrediction, parameter_arrays
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy, TrajectoryFeatures

Q_MODULE_PATHS = (
    'policy.scene', 'policy.scene_input', 'policy.action_input', 'policy.event_types',
    'policy.action_encoder', 'policy.trace', 'policy.q_action_encoder', 'q_head',
)


class FlowIQLModel(Module):
    """Task readouts share one online public-history feature computation."""
    def __init__(self, vocabulary: Vocabulary, config: MLXPolicyConfig | None = None, *,
                 seed: int = 0) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # Native Module lacks annotations.
        self.policy = MLXPolicy(vocabulary, config, seed=seed)
        width = self.policy.policy_config.trace_dimension
        self.q_head = TwinQHead(width, width)

    def parameter_arrays(self) -> dict[str, mx.array]:
        return parameter_arrays(self)

    def features(self, batch: Sequence[Sequence[object]], *, chunk_size: int | None = 64,
                 recompute: bool = True) -> TrajectoryFeatures:
        return self.policy.trajectory_features(batch, chunk_size=chunk_size, recompute=recompute)

    def predict_q(self, features: TrajectoryFeatures) -> TwinQPrediction:
        actions = []
        for step in features.steps:
            if step.action is None:
                raise ProtocolError('complete-action Q requires every action, including the tail')
            actions.append(step.action)
        encoded = self.policy.action_features_batch([item.scene for item in features.decisions],
            actions, [item.layout for item in features.decisions])
        current = self.policy.q_action_encoder(encoded)
        return self.q_head(mx.stack([item.state for item in features.decisions]), current)

    def predict_v(self, features: TrajectoryFeatures) -> mx.array:
        return self.policy.predict_v(features.decisions)

    def make_q_target(self, *, rate: float) -> QTargetEMA['FlowIQLModel']:
        return QTargetEMA(self, factory=lambda: FlowIQLModel(self.policy.vocabulary,
            self.policy.policy_config), module_paths=Q_MODULE_PATHS, rate=rate)

    def optimizer_output_heads(self) -> tuple[Module, ...]:
        return (*self.policy.optimizer_output_heads(), self.q_head.q1.output, self.q_head.q2.output)

    def set_stage(self, stage: str) -> None:
        if stage not in {'bc', 'mc', 'joint'}:
            raise ValueError('unknown Flow/IQL stage')
        self.unfreeze()
        if stage == 'mc':
            self.freeze()
            self.q_head.unfreeze()
            self.policy.value_head.unfreeze()
            self.policy.q_action_encoder.unfreeze()
        elif stage == 'bc':
            self.q_head.freeze()
            self.policy.value_head.freeze()
            self.policy.q_action_encoder.freeze()
        self.train()
