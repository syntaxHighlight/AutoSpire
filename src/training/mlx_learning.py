"""Full causal MLX BC differentiation at the existing imitation update seam."""

from collections.abc import Callable, Iterable, Sequence

import mlx.core as mx
import numpy as np
from mlx.nn.utils import value_and_grad
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_map

from game.observation import ProtocolError
from monitoring.set_metrics import SetMetrics
from policy.action_layout import ProjectionDiagnostics
from policy.mlx_bounded import bc_gradient
from policy.mlx_execution import execution_for
from policy.mlx_flow import ActionLayout, endpoint_completion, training_noise
from policy.mlx_model import MLXPolicy
from policy.mlx_session import generate
from training.mlx_updates import apply_update


def _observe_endpoint(metrics: SetMetrics, layout: ActionLayout, action: tuple[str, ...],
                      logits: mx.array, noisy: mx.array) -> None:
    if not layout.unordered:
        return
    target = layout.semantics(action)
    states = [int(value) for value in np.asarray(endpoint_completion(logits, noisy))]
    metrics.add(frozenset(target.references), frozenset(ref for ref, selected in zip(
        layout.candidate_references, states[1:], strict=True) if selected),
        expected_cancelled=target.cancelled, predicted_cancelled=states[0] == 1)


def evaluate_bc(model: MLXPolicy, trajectories: Sequence[Sequence[object]], *,
                decoded_action_limit: int = 128, seed: int = 0) -> dict[str, float | int]:
    """Report noisy endpoints and constrained ReMDM generation with separate counts."""
    if type(decoded_action_limit) is not int or decoded_action_limit < 0:
        raise ValueError('decoded action limit must be nonnegative')
    memory = model.trajectory_features(trajectories)
    key = mx.random.key(seed)
    noises = []
    for step, features in zip(memory.steps, memory.decisions, strict=True):
        if step.action is None:
            raise ProtocolError('MLX BC evaluation requires complete labels')
        key, draw = mx.random.split(key)
        noises.append(training_noise(features.layout, step.action, draw))
    logits = model.flow_endpoint_logits_batch(memory.decisions,
        [noise.categories for noise in noises], [noise.time for noise in noises])
    endpoint_sets, decoded_sets = SetMetrics(), SetMetrics()
    decoded = correct = projected = fallbacks = repairs = visible_edits = 0
    for index, (step, features, endpoint) in enumerate(zip(memory.steps, memory.decisions, logits, strict=True)):
        assert step.action is not None
        _observe_endpoint(endpoint_sets, features.layout, step.action, endpoint, noises[index].categories)
        if index >= decoded_action_limit:
            continue
        diagnostics: list[ProjectionDiagnostics] = []
        action, _, key = generate(model, features, key, sample=False,
                                   on_projection=diagnostics.append)
        projected += diagnostics[0].projected
        fallbacks += diagnostics[0].fallback
        repairs += int(diagnostics[0].visible_edits > 0)
        visible_edits += diagnostics[0].visible_edits
        step.space.command(action, revision=step.space.revision)
        target = features.layout.semantics(step.action)
        prediction = features.layout.semantics(action)
        correct += int(target == prediction)
        decoded += 1
        if features.layout.unordered:
            decoded_sets.add(frozenset(target.references), frozenset(prediction.references),
                expected_cancelled=target.cancelled, predicted_cancelled=prediction.cancelled,
                fallback=diagnostics[0].fallback)
    result: dict[str, float | int] = dict(decisions=len(memory.steps), decoded_actions=decoded,
        projection_count=decoded, projected_action_count=projected, fallback_count=fallbacks,
        carry_over_repair_count=repairs, visible_edit_count=visible_edits)
    result.update(endpoint_sets.result('endpoint_set', include_fallback=False))
    result.update(decoded_sets.result('decoded_set'))
    # Every measured set solve uses exact cardinality projection and then the
    # public grammar. It has no fallback branch: errors propagate, and zero
    # fallback is not a count of repaired independent binary argmax outputs.
    result['decoded_set_exact_projection_count'] = decoded_sets.count
    if decoded:
        prefix = '' if decoded == len(memory.steps) else 'sampled_'
        result[f'{prefix}decoded_action_accuracy'] = correct / decoded
    return result


def update_bc(model: MLXPolicy, optimizers: Sequence[object],
              microbatches: Iterable[Sequence[Sequence[object]]], *,
              stage_callback: Callable[[str], None] | None = None,
              chunk_size: int | None = 64, recompute: bool = True) -> dict[str, float | int]:
    # Stage ownership and native optimizer state are prepared by the caller.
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
                noises.append(training_noise(model.action_layout(step), step.action, draw))
                size += 1
        batches.append((trajectories, tuple(noises), size))
        count += size
    if not count:
        raise ValueError('MLX BC update requires at least one real decision')
    accumulated = None
    loss_sum = mx.array(0.)
    endpoint_sets = SetMetrics()
    execution = execution_for(model)
    bounded_graph = execution is not None and execution.mode != 'off'
    model.set_graph_options(chunk_size, recompute)
    for trajectories, batch_noises, size in batches:
        if stage_callback is not None:
            stage_callback('forward')
        if bounded_graph:
            prepared = model.prepare_array_trajectory(trajectories)
            groups = model.prepare_array_flow(prepared, batch_noises)
            (loss, packed_endpoints), gradients = bc_gradient(model, prepared,
                tuple(group.inputs for group in groups), mx.array(size, dtype=mx.float32))
            endpoints = model.unpack_flow_arrays(groups, packed_endpoints, size)
        else:
            (loss, endpoints), gradients = value_and_grad(model, lambda online: online.bc_trajectory_objective(
                trajectories, batch_noises, chunk_size=chunk_size, recompute=recompute))(model)
        if stage_callback is not None:
            stage_callback('backward')
        weighted = tree_map(lambda gradient: gradient.astype(mx.float32) * (size / count), gradients)
        accumulated = weighted if accumulated is None else tree_map(lambda a, b: a + b, accumulated, weighted)
        loss_sum = loss_sum + loss * size
        # Commit each microbatch's arrays so later forward graphs do not retain
        # its activations. No state or gradient is detached inside a trajectory.
        mx.eval(loss_sum, accumulated, endpoints)
        for step, endpoint, noise in zip((step for rows in trajectories for step in rows),
                                         endpoints, batch_noises, strict=True):
            assert step.action is not None
            _observe_endpoint(endpoint_sets, model.action_layout(step), step.action, endpoint, noise.categories)
    assert accumulated is not None
    flat: list[tuple[str, mx.array]] = []
    tree_flatten(accumulated, destination=flat)
    leaves = [gradient for _, gradient in flat]
    norm = mx.sqrt(mx.sum(mx.stack([mx.sum(gradient.astype(mx.float32).square()) for gradient in leaves])))
    loss = loss_sum / count
    mx.eval(loss, norm)
    if not bool(mx.isfinite(loss) & mx.isfinite(norm)):
        raise ValueError('nonfinite MLX BC loss or gradients')
    gradients = tree_map(lambda gradient: gradient * mx.minimum(1., 1. / (norm + 1e-6)), accumulated)
    apply_update(model, optimizer, gradients)
    model.commit_training_key(key)
    model.mark_updated()
    number = float(loss)
    result: dict[str, float | int] = dict(loss=number, action_loss=number, loss_sum=float(loss_sum),
                weighted_loss_sum=float(loss_sum), action_weight_sum=count,
                effective_actions=count, trace_positions=positions, trajectories=trajectory_count,
                updated=1, grad_norm=float(norm), value_loss=0., value_loss_sum=0.,
                value_count=0, value_position_count=0)
    result.update(endpoint_sets.result('endpoint_set', include_fallback=False))
    # Update endpoints do not claim an unmeasured complete generation score.
    result.update(SetMetrics().result('decoded_set'))
    return result
