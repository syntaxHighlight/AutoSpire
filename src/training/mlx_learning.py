"""Full causal MLX BC differentiation at the existing imitation update seam."""

from collections.abc import Callable, Iterable, Sequence

import mlx.core as mx
from mlx.nn.utils import value_and_grad
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_map

from game.observation import ProtocolError
from policy.mlx_flow import ActionLayout, training_noise
from policy.mlx_model import MLXPolicy


def update_bc(model: MLXPolicy, optimizers: Sequence[object],
              microbatches: Iterable[Sequence[Sequence[object]]], *,
              stage_callback: Callable[[str], None] | None = None,
              chunk_size: int | None = 64, recompute: bool = True) -> dict[str, float | int]:
    if len(optimizers) != 1 or not isinstance(optimizers[0], Optimizer):
        raise ValueError('MLX BC requires one MLX optimizer with unique parameter ownership')
    optimizer = optimizers[0]
    key = model.training_key
    batches = []
    count = positions = trajectory_count = 0
    for batch in microbatches:
        if not batch:
            continue
        trajectories = model.prepare_trajectories(batch)
        noises = []
        size = 0
        for trajectory in trajectories:
            trajectory_count += 1
            positions += 2 * len(trajectory) - 1
            for step in trajectory:
                if step.action is None:
                    raise ProtocolError('MLX BC requires a complete action label, including the tail')
                key, draw = mx.random.split(key)
                noises.append(training_noise(ActionLayout.from_structure(step.space.structure), step.action, draw))
                size += 1
        batches.append((trajectories, tuple(noises), size))
        count += size
    if not count:
        raise ValueError('MLX BC update requires at least one real decision')
    accumulated = None
    loss_sum = mx.array(0.)
    for trajectories, batch_noises, size in batches:
        if stage_callback is not None:
            stage_callback('forward')
        loss, gradients = value_and_grad(model, lambda online: online.bc_trajectory_loss(
            trajectories, batch_noises, chunk_size=chunk_size, recompute=recompute))(model)
        if stage_callback is not None:
            stage_callback('backward')
        weighted = tree_map(lambda gradient: gradient * (size / count), gradients)
        accumulated = weighted if accumulated is None else tree_map(lambda a, b: a + b, accumulated, weighted)
        loss_sum = loss_sum + loss * size
        # Commit each microbatch's arrays so later forward graphs do not retain
        # its activations. No state or gradient is detached inside a trajectory.
        mx.eval(loss_sum, accumulated)
    assert accumulated is not None
    flat: list[tuple[str, mx.array]] = []
    tree_flatten(accumulated, destination=flat)
    leaves = [gradient for _, gradient in flat]
    finite = mx.all(mx.stack([mx.all(mx.isfinite(gradient)) for gradient in leaves]))
    norm = mx.sqrt(mx.sum(mx.stack([mx.sum(gradient.astype(mx.float32).square()) for gradient in leaves])))
    loss = loss_sum / count
    mx.eval(loss, finite, norm)
    if not bool(mx.isfinite(loss)) or not bool(finite):
        raise ValueError('nonfinite MLX BC loss or gradients')
    gradients = tree_map(lambda gradient: gradient * mx.minimum(1., 1. / (norm + 1e-6)), accumulated)
    optimizer.update(model, gradients)
    mx.eval(model.parameter_arrays(), optimizer.state)
    model.commit_training_key(key)
    model.mark_updated()
    number = float(loss)
    return dict(loss=number, action_loss=number, loss_sum=float(loss_sum),
                weighted_loss_sum=float(loss_sum), action_weight_sum=count,
                effective_actions=count, trace_positions=positions, trajectories=trajectory_count,
                updated=1, grad_norm=float(norm), value_loss=0., value_loss_sum=0.,
                value_count=0, value_position_count=0)
