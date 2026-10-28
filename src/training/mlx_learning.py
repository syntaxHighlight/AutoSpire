"""MLX differentiation for the existing imitation update seam; no scheduling or I/O."""

from collections.abc import Callable, Iterable, Sequence

import mlx.core as mx
from mlx.nn.utils import value_and_grad
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_map

from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.mlx_flow import ActionLayout, training_noise
from policy.mlx_model import MLXPolicy, RawDecision


def update_bc(model: MLXPolicy, optimizers: Sequence[object],
              microbatches: Iterable[Sequence[Sequence[object]]], *,
              stage_callback: Callable[[str], None] | None = None) -> dict[str, float | int]:
    if len(optimizers) != 1 or not isinstance(optimizers[0], Optimizer):
        raise ValueError('ordinary MLX BC requires one MLX optimizer with unique parameter ownership')
    optimizer = optimizers[0]
    decisions = []
    for batch in microbatches:
        for trajectory in batch:
            if len(trajectory) != 1:
                raise ValueError('ordinary MLX BC currently requires one real decision per trajectory')
            step = trajectory[0]
            observation = getattr(step, 'observation', None)
            space = getattr(step, 'space', None)
            action = getattr(step, 'action', None)
            if not isinstance(observation, Observation) or not isinstance(space, ActionSpace):
                raise ProtocolError('MLX BC requires raw public observations; array cache migration is pending')
            if not isinstance(action, tuple) or not all(isinstance(token, str) for token in action):
                raise ProtocolError('MLX BC requires a complete action label')
            decisions.append(RawDecision(observation, space, action))
    if not decisions:
        raise ValueError('MLX BC update requires at least one real decision')
    key = model.training_key
    noises = []
    for step in decisions:
        assert step.action is not None
        key, draw = mx.random.split(key)
        noises.append(training_noise(ActionLayout.from_structure(step.space.structure), step.action, draw))
    if stage_callback is not None:
        stage_callback('forward')
    loss, gradients = value_and_grad(model, lambda online: online.bc_loss(decisions, noises))(model)
    if stage_callback is not None:
        stage_callback('backward')
    flat: list[tuple[str, mx.array]] = []
    tree_flatten(gradients, destination=flat)
    leaves = [gradient for _, gradient in flat]
    finite = mx.all(mx.stack([mx.all(mx.isfinite(gradient)) for gradient in leaves]))
    norm = mx.sqrt(mx.sum(mx.stack([mx.sum(gradient.astype(mx.float32).square()) for gradient in leaves])))
    mx.eval(loss, finite, norm)
    if not bool(mx.isfinite(loss)) or not bool(finite):
        raise ValueError('nonfinite MLX BC loss or gradients')
    gradients = tree_map(lambda gradient: gradient * mx.minimum(1., 1. / (norm + 1e-6)), gradients)
    optimizer.update(model, gradients)
    mx.eval(model.parameter_arrays(), optimizer.state)
    model.commit_training_key(key)
    model.mark_updated()
    number = float(loss)
    return dict(loss=number, action_loss=number, loss_sum=number * len(decisions),
                weighted_loss_sum=number * len(decisions), action_weight_sum=len(decisions),
                effective_actions=len(decisions), updated=1, grad_norm=float(norm),
                value_loss=0., value_loss_sum=0., value_count=0, value_position_count=0)
