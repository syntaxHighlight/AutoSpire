"""One MLX online Scene/Trace for Flow, pre-action V and complete-action twin Q."""

from collections.abc import Sequence
from typing import TypeAlias, cast

import mlx.core as mx
from mlx.nn.layers.base import Module

from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError
from policy.iql import (
    QTargetEMA,
    TwinQHead,
    TwinQPrediction,
    iql_losses,
    mc_losses,
    parameter_arrays,
)
from policy.mlx_bounded import Tape, flow_losses, trajectory
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import configure_execution, execution_for
from policy.mlx_model import MLXPolicy, PreparedArrayTrajectory, TrajectoryFeatures
from policy.mlx_trajectory_inputs import FlowGroupInputs

SupervisionArrays: TypeAlias = tuple[mx.array, ...]
ObjectiveArrays: TypeAlias = mx.array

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

    def features_prepared(self, prepared: PreparedArrayTrajectory, *, chunk_size: int | None = 64,
                          recompute: bool = True) -> TrajectoryFeatures:
        """Consume a prefetched batch through the configured eager/compiled path."""
        return self.policy.trajectory_features_prepared(prepared, chunk_size=chunk_size,
                                                         recompute=recompute)

    def predict_q(self, features: TrajectoryFeatures) -> TwinQPrediction:
        actions = []
        for step in features.steps:
            if step.action is None:
                raise ProtocolError('complete-action Q requires every action, including the tail')
            actions.append(step.action)
        encoded = features.complete_actions
        if encoded is None:
            encoded = self.policy.action_features_batch([item.scene for item in features.decisions],
                actions, [item.layout for item in features.decisions])
        current = self.policy.q_action_encoder(encoded)
        return self.q_head(mx.stack([item.state for item in features.decisions]), current)

    def predict_v(self, features: TrajectoryFeatures) -> mx.array:
        return self.policy.predict_v(features.decisions)

    @staticmethod
    def critic_losses_arrays(q1: mx.array, q2: mx.array, values: mx.array,
                             valid_decisions: mx.array, supervision: SupervisionArrays
                             ) -> tuple[mx.array, mx.array, mx.array]:
        """Shared BC/MC/IQL scalar arithmetic, also used by the staged VJP path."""
        (rewards, next_indices, td_valid, terminated, has_successor, returns, mc_valid,
         lengths, target_q1, target_q2, denominators, options, stage) = supervision
        mc = mc_losses(q1, q2, values, returns, valid=mc_valid & valid_decisions,
            trajectory_lengths=lengths, count=denominators[1])
        iql = iql_losses(q1, q2, values, rewards=rewards, next_values=values[next_indices],
            target_q1=target_q1, target_q2=target_q2, td_valid=td_valid & valid_decisions,
            terminated=terminated, has_successor=has_successor, tau=options[0], gamma=options[1],
            temperature=options[2], advantage_min=options[3], advantage_max=options[4],
            count=denominators[1])
        weights = mx.where(stage == 2, iql.advantage_weights, 1.)
        q_sum = mx.where(stage == 0, 0., mx.where(stage == 1, mc.q.loss_sum, iql.q.loss_sum))
        v_sum = mx.where(stage == 0, 0., mx.where(stage == 1, mc.v.loss_sum, iql.v.loss_sum))
        loss = (options[5] * q_sum + options[6] * v_sum) / mx.maximum(denominators[1], 1.)
        difference = mx.where(iql.valid, mx.minimum(q1, q2) - iql.td_targets, 0.)
        statistics = mx.stack([q_sum, v_sum, mx.sum(weights * valid_decisions),
            mx.sum((~iql.valid) & valid_decisions), difference.square().sum(), difference.sum()])
        return loss, statistics, weights

    def bounded_target_q(self, prepared: PreparedArrayTrajectory) -> tuple[mx.array, mx.array]:
        tape = Tape(self, training=False)
        features = trajectory(tape, self.policy, prepared, prefix='policy.')
        current = self.policy.q_action_encoder(cast(mx.array, features.actions.value))
        prediction = self.q_head(cast(mx.array, features.states.value), current)
        return mx.stop_gradient(prediction.q1), mx.stop_gradient(prediction.q2)

    def bounded_gradient(self, prepared: PreparedArrayTrajectory,
                         groups: tuple[FlowGroupInputs, ...], supervision: SupervisionArrays, *,
                         stage: str
                         ) -> tuple[tuple[mx.array, ObjectiveArrays], dict[str, object]]:
        """One bounded forward/reverse schedule; optimizer ownership stays outside."""
        tape = Tape(self)
        features = trajectory(tape, self.policy, prepared, prefix='policy.')
        size = prepared.inputs[3][4].shape[0]
        if stage == 'bc':
            critic = tape.call(lambda: (mx.array(0.), mx.zeros((6,)), mx.ones((size,))))
            q_values = values = mx.zeros((size,))
        else:
            actions = tape.call(self.policy.q_action_encoder, features.actions,
                module=self.policy.q_action_encoder, prefix='policy.q_action_encoder.', compile=False)

            def predict(states: mx.array, actions: mx.array) -> tuple[mx.array, mx.array]:
                prediction = self.q_head(states, actions)
                return prediction.q1.astype(mx.float32), prediction.q2.astype(mx.float32)

            q = tape.call(predict, features.states, actions, module=self.q_head,
                          prefix='q_head.', compile=False)
            v = tape.call(self.policy.value_head, features.states, module=self.policy.value_head,
                          prefix='policy.value_head.', compile=False)
            q1 = tape.call(lambda value: value[0], q)
            q2 = tape.call(lambda value: value[1], q)
            critic = tape.call(self.critic_losses_arrays, q1, q2, v,
                               prepared.inputs[3][4], supervision)
            q_values = mx.minimum(*cast(tuple[mx.array, mx.array], q.value))
            values = cast(mx.array, v.value)
        weights = tape.call(lambda value: value[2], critic)
        critic_loss = tape.call(lambda value: value[0], critic)
        losses, logits = flow_losses(tape, self.policy, features, groups, prefix='policy.')

        def combined(critic: mx.array, losses: mx.array, weights: mx.array,
                     denominator: mx.array, options: mx.array) -> mx.array:
            return critic + options[7] * (losses * weights).sum() / mx.maximum(denominator[0], 1.)

        loss = tape.call(combined, critic_loss, losses, weights, supervision[10], supervision[11])
        gradients = tape.backward(loss)
        statistics = cast(tuple[mx.array, mx.array, mx.array], critic.value)[1]
        flow = cast(mx.array, losses.value)
        weighted = (flow * cast(mx.array, weights.value)).sum()
        auxiliary = mx.concatenate([mx.stack([statistics[0], statistics[1], weighted,
            flow.sum(), *statistics[2:]]), q_values, values,
            *(row.reshape(-1) for row in logits)])
        return (cast(mx.array, loss.value), auxiliary), gradients

    def make_q_target(self, *, rate: float) -> QTargetEMA['FlowIQLModel']:
        target = QTargetEMA(self, factory=lambda: FlowIQLModel(self.policy.vocabulary,
            self.policy.policy_config), module_paths=Q_MODULE_PATHS, rate=rate)
        target.target.policy.set_compute_dtype(self.policy.compute_dtype)
        target.target.policy.set_graph_options(self.policy.graph_chunk_size,
                                               self.policy.graph_recompute)
        execution = execution_for(self)
        if execution is not None:
            configure_execution(target.target, execution.mode, execution.modules)
        return target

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
        if getattr(self, '_compile_stage', None) != stage:
            execution = execution_for(self)
            if execution is not None:
                execution.invalidate()
            object.__setattr__(self, '_compile_stage', stage)
