"""Shared policy and complete-action Q computation, independent of training orchestration."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from policy.flow_policy import DecisionFeatures
from policy.iql import QTargetEMA, TwinQHead, TwinQPrediction
from policy.scene_trace import PolicyStep, SceneTraceConfig, SceneTracePolicy

Q_MODULE_PATHS = (
    'policy.scene', 'policy.scene_to_trace', 'policy.trace', 'policy.action_encoder',
    'policy.decision_fusion', 'policy.crystal_encoder', 'policy.action_head.operations',
    'policy.action_head.objects', 'policy.crystal_head.tools', 'policy.crystal_head.roles',
    'policy.crystal_head.coordinate', 'policy.q_action_encoder', 'q_head',
)


class FlowIQLModel(nn.Module):
    """One trainable policy backbone, with independent complete-action twin Q."""

    def __init__(self, config: SceneTraceConfig) -> None:
        super().__init__()
        if config.action_mode != 'flow':
            raise ValueError('Flow/IQL requires a Flow policy')
        self.policy = SceneTracePolicy(config)
        self.q_head = TwinQHead(config.trace_dimension, config.trace_dimension,
                               hidden_dimension=config.effective_value_head_dimension)

    def features(self, batch: Sequence[tuple[PolicyStep, ...]]) -> DecisionFeatures:
        return self.policy.decision_features(self.policy.encode(batch))

    def predict_q(self, features: DecisionFeatures) -> TwinQPrediction:
        result: TwinQPrediction = self.q_head(features.states, self.policy.encode_current_actions(features))
        return result

    def make_q_target(self, *, rate: float) -> QTargetEMA['FlowIQLModel']:
        """Copy exactly the complete Q path, without actor or V readouts."""
        return QTargetEMA(self, factory=lambda: FlowIQLModel(self.policy.policy_config),
                          module_paths=Q_MODULE_PATHS, parameter_names=('policy.start_action',),
                          rate=rate)

    def optimizer_output_heads(self) -> tuple[nn.Module, ...]:
        return (*self.policy.optimizer_output_heads(), self.q_head.q1[-1], self.q_head.q2[-1])

    def predict_v(self, features: DecisionFeatures) -> Tensor:
        result: Tensor = self.policy.value_head(features.states)
        return result

    def shared_gradient_norm(self) -> Tensor:
        """Report the backbone gradient, excluding task-specific readouts."""
        gradients = [parameter.grad.detach().float().norm()
                     for name, parameter in self.policy.named_parameters()
                     if parameter.grad is not None
                     and not name.startswith(('flow_head.', 'value_head.', 'q_action_encoder.'))]
        return torch.stack(gradients).norm() if gradients else torch.zeros(())

    def set_stage(self, stage: str) -> None:
        self.requires_grad_(stage != 'mc')
        if stage == 'mc':
            self.q_head.requires_grad_(True)
            self.policy.value_head.requires_grad_(True)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(True)
        elif stage == 'bc':
            self.q_head.requires_grad_(False)
            self.policy.value_head.requires_grad_(False)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(False)
        elif stage != 'joint':
            raise ValueError('unknown Flow/IQL stage')
        self.train()
