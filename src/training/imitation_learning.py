"""Imitation optimization and full held-out trajectory statistics.

Learning functions own graph lifetimes and supervision denominators; callers own
scheduling, persistence and presentation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, TypedDict, cast

import torch
from torch._functorch import config as aot_config

from encoding.scene_input import SceneInputAdapter
from policy.action_diagnostics import action_head_collapse_metrics
from policy.returns import trajectory_returns
from policy.scene_trace import ArrayTraceStep, PolicyStep, SceneTracePolicy

if TYPE_CHECKING:
    from mlx.optimizers.optimizers import Optimizer as MLXOptimizer

    from policy.mlx_model import MLXPolicy, RawDecision


class EvaluationResult(TypedDict):
    loss: float
    action_loss: float
    effective_actions: int
    value_loss: float
    value_count: int
    value_position_count: int
    value_metrics: dict[str, float]
    by_scene: dict[str, dict[str, float | int]]


def _supervision_counts(model: SceneTracePolicy,
                        microbatches: Sequence[list[tuple[PolicyStep, ...]]]) -> tuple[int, int]:
    """Read bounded CPU labels without encoding or retaining learned tensors."""
    actions, values = 0, 0
    for batch in microbatches:
        for trajectory in batch:
            positions = 0
            for step in trajectory:
                if step.space.terminal:
                    continue
                positions += 1
                if step.action is not None:
                    structure = step.structure or step.space.structure
                    demonstration = step.demonstration
                    if (demonstration is None or demonstration.structure is not structure or
                            demonstration.tokens != step.action):
                        demonstration = structure.align_demonstration(step.action)
                    actions += bool(demonstration.branching_positions)
            if positions:
                values += trajectory_returns(trajectory, model.vocabulary) is not None
    return actions, values


def update(model: SceneTracePolicy | MLXPolicy,
           optimizers: Sequence[torch.optim.Optimizer | MLXOptimizer],
           microbatches: Iterable[Sequence[Sequence[PolicyStep | RawDecision]]], *,
           value_loss_weight: float = 1.0, value_loss_kind: str = 'huber', precision: str = 'fp32',
           stage_callback: Callable[[str], None] | None = None,
           track_accuracy: bool = True, advantage_strength: float = 0.0,
           advantage_temperature: float = 1.0, advantage_min_weight: float = 0.2,
           advantage_max_weight: float = 5.0,
           track_collapse: bool = False) -> dict[str, float | int]:
    """Existing update seam; each runtime owns its differentiation and optimizer state."""
    if not isinstance(model, SceneTracePolicy):
        from policy.mlx_model import MLXPolicy
        from training.mlx_learning import update_bc

        if not isinstance(model, MLXPolicy):
            raise TypeError('unsupported policy model for imitation update')
        if value_loss_weight != 0 or advantage_strength != 0 or track_collapse:
            raise ValueError('ordinary MLX BC does not yet implement V/advantage/collapse tasks')
        if precision != 'fp32':
            raise ValueError('ordinary MLX BC currently requires fp32 model updates')
        return update_bc(model, optimizers, microbatches, stage_callback=stage_callback)
    torch_optimizers = []
    for optimizer in optimizers:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError('Torch policy requires Torch optimizers')
        torch_optimizers.append(optimizer)
    # Model type selects the existing input contract. The Torch encoder retains
    # validation of those records; this dispatch never converts model tensors.
    torch_batches = cast(Iterable[list[tuple[PolicyStep, ...]]], microbatches)
    return _torch_update(
        model, torch_optimizers, torch_batches, value_loss_weight=value_loss_weight,
        value_loss_kind=value_loss_kind, precision=precision, stage_callback=stage_callback,
        track_accuracy=track_accuracy, advantage_strength=advantage_strength,
        advantage_temperature=advantage_temperature, advantage_min_weight=advantage_min_weight,
        advantage_max_weight=advantage_max_weight, track_collapse=track_collapse)


def _torch_update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
           microbatches: Iterable[list[tuple[PolicyStep, ...]]], *,
           value_loss_weight: float = 1.0, value_loss_kind: str = 'huber', precision: str = 'fp32',
           stage_callback: Callable[[str], None] | None = None,
           track_accuracy: bool = True, advantage_strength: float = 0.0,
           advantage_temperature: float = 1.0, advantage_min_weight: float = 0.2,
           advantage_max_weight: float = 5.0,
           track_collapse: bool = False) -> dict[str, float | int]:
    """Independently normalise action and value tasks without keeping graphs.

    Bounded sequences expose CPU labels up front, allowing one combined backward
    per microbatch. General one-pass iterables keep separate value gradients
    until both task denominators are known. Neither path retains encoded graphs
    across microbatches.

    Optional diagnostic callbacks mark stage boundaries; callers own timing and
    device synchronization. Normal training does not synchronize these stages.
    """
    if not math.isfinite(value_loss_weight) or value_loss_weight < 0:
        raise ValueError('value loss weight must be finite and nonnegative')
    if value_loss_kind not in ('huber', 'mse'):
        raise ValueError('value loss kind must be huber or mse')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('precision must be fp32 or bf16')
    denominators = (_supervision_counts(model, microbatches)
                    if isinstance(microbatches, Sequence) and advantage_strength == 0 else None)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    value_gradients: list[torch.Tensor | None] = (
        [None] * len(parameters) if denominators is None else [])
    numerators = torch.zeros(3, device=model.device)
    accuracy_counts = torch.zeros(4, dtype=torch.int64, device=model.device)
    collapse_counts = torch.zeros((2, 6), device=model.device) if track_collapse else None
    total, count, value_total, value_count, value_positions = 0.0, 0, 0.0, 0, 0
    weighted_total, weight_sum = 0.0, 0.0
    for batch in microbatches:
        if stage_callback is not None:
            stage_callback('forward')
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16,
                            enabled=precision == 'bf16'):
            result = model.supervise(
                model.encode(batch), value_loss_kind=value_loss_kind,
                advantage_strength=advantage_strength,
                advantage_temperature=advantage_temperature,
                advantage_min_weight=advantage_min_weight,
                advantage_max_weight=advantage_max_weight)
        if track_accuracy:
            accuracy_counts.add_(result.teacher_forced_accuracy_counts)
        if collapse_counts is not None:
            collapse_counts.add_(result.action_head_collapse_counts)
        if stage_callback is not None:
            stage_callback('backward')
        has_value = result.value_count > 0 and result.value_loss_sum is not None
        train_value = has_value and value_loss_weight > 0
        if denominators is not None:
            count += result.action_count
            value_count += result.value_count
            value_positions += result.value_position_count
            combined = None
            if result.action_count:
                numerators[0].add_(result.unweighted_loss_sum.detach())
                numerators[2].add_(result.loss_sum.detach())
                combined = result.loss_sum / max(denominators[0], 1)
            if has_value and result.value_loss_sum is not None:
                numerators[1].add_(result.value_loss_sum.detach())
                if train_value:
                    value_term = result.value_loss_sum * (value_loss_weight / max(denominators[1], 1))
                    combined = value_term if combined is None else combined + value_term
                    del value_term
            if combined is not None:
                expected = combined.detach().clone()
                torch.autograd.backward(combined)
                # Keep the MPS corruption guard with one post-backward device
                # read instead of synchronising each task before and after it.
                if not bool(combined.detach().eq(expected)):
                    raise RuntimeError('loss changed during backward; device computation failed')
                del combined, expected
            del result, batch
            continue
        if has_value and result.value_loss_sum is not None:
            value_numerator = float(result.value_loss_sum.detach())
            value_total += value_numerator
            value_count += result.value_count
            value_positions += result.value_position_count
            if train_value:
                # Shared Scene/Action regions are captured without donation.
                # AOT also checks the live setting during retained backward,
                # so scope its workaround here and restore it for the final
                # action/query backward (which does not retain the graph).
                with aot_config.patch(donated_buffer=False):
                    gradients = torch.autograd.grad(result.value_loss_sum, parameters,
                                                    retain_graph=bool(result.action_count),
                                                    allow_unused=True)
                for index, gradient in enumerate(gradients):
                    if gradient is not None:
                        existing = value_gradients[index]
                        if existing is None:
                            value_gradients[index] = gradient.detach()
                        else:
                            existing.add_(gradient)
                if float(result.value_loss_sum.detach()) != value_numerator:
                    raise RuntimeError('value loss changed during backward; device computation failed')
                del gradients
        if result.action_count:
            numerator = float(result.loss_sum.detach())
            torch.autograd.backward(result.loss_sum)
            # Some MPS command-buffer failures log an error and corrupt inputs.
            if float(result.loss_sum.detach()) != numerator:
                raise RuntimeError('loss changed during backward; device computation failed')
            weighted_total += numerator
            total += float(result.unweighted_loss_sum.detach())
            weight_sum += float(result.action_weight_sum)
            count += result.action_count
        del result, batch
    if stage_callback is not None:
        stage_callback('reduction')
    if denominators is not None:
        if (count, value_count) != denominators:
            raise RuntimeError('CPU supervision counts disagree with encoded training labels')
        total, value_total, weighted_total = numerators.cpu().tolist()
        weight_sum = float(count)
    action_loss = total / max(count, 1)
    policy_loss = weighted_total / max(weight_sum, 1e-12)
    value_loss = value_total / max(value_count, 1)
    details: dict[str, float | int] = dict(
        loss=policy_loss + value_loss_weight * value_loss, loss_sum=total,
        weighted_policy_loss=policy_loss, weighted_loss_sum=weighted_total,
        action_weight_sum=weight_sum, advantage_strength=advantage_strength,
        action_loss=action_loss, effective_actions=count, value_loss=value_loss,
        value_loss_sum=value_total, value_count=value_count, value_position_count=value_positions,
        updated=0, grad_norm=0.0)
    if track_accuracy:
        correct_choices, choices, correct_actions, actions = accuracy_counts.cpu().tolist()
        details.update(correct_choices=correct_choices, choices=choices,
                       correct_actions=correct_actions, accuracy_actions=actions)
        if choices:
            details['teacher_forced_choice_accuracy'] = correct_choices / choices
        if actions:
            details['teacher_forced_action_accuracy'] = correct_actions / actions
    if not count and not (value_count and value_loss_weight > 0):
        if stage_callback is not None:
            stage_callback('complete')
        return details
    if denominators is None:
        for parameter, value_gradient in zip(parameters, value_gradients, strict=True):
            if parameter.grad is not None:
                parameter.grad.div_(max(weight_sum, 1e-12))
            if value_gradient is not None:
                value_gradient.mul_(value_loss_weight / value_count)
                if parameter.grad is None:
                    parameter.grad = value_gradient
                else:
                    parameter.grad.add_(value_gradient)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if stage_callback is not None:
        stage_callback('optimizer')
    for optimizer in optimizers:
        optimizer.step()
    details.update(updated=1, grad_norm=float(norm))
    if collapse_counts is not None:
        details.update(action_head_collapse_metrics(collapse_counts))
    if stage_callback is not None:
        stage_callback('complete')
    return details


@torch.no_grad()
def evaluate(model: SceneTracePolicy, trajectories: Iterable[tuple[PolicyStep, ...]], *,
             use_cache: bool = True, value_loss_weight: float = 1.0,
             value_loss_kind: str = 'huber', precision: str = 'fp32',
             on_progress: Callable[[int], None] | None = None) -> EvaluationResult:
    """Evaluate streamed trajectories, reporting their completed count after each one."""
    if not math.isfinite(value_loss_weight) or value_loss_weight < 0:
        raise ValueError('value loss weight must be finite and nonnegative')
    if value_loss_kind not in ('huber', 'mse'):
        raise ValueError('value loss kind must be huber or mse')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('precision must be fp32 or bf16')
    model.eval()
    by_scene: dict[str, dict[str, float | int]] = defaultdict(
        lambda: dict(actions=0, correct=0, choices=0, correct_choices=0, loss_sum=0.0,
                     effective_actions=0))
    total, count, value_total, value_count, value_positions = 0.0, 0, 0.0, 0, 0
    value_statistics = dict(decision_huber=0.0, decision_mae=0.0, decision_mse=0.0)
    value_moment_count = 0
    value_moments = {kind: {f'{quantity}_{statistic}': 0.0
                           for quantity in ('prediction', 'target', 'residual')
                           for statistic in ('mean', 'm2')}
                     for kind in ('decision',)}
    completed = 0
    for trajectory in trajectories:
        if trajectory and all(step.space.terminal for step in trajectory):
            del trajectory
            completed += 1
            if on_progress is not None:
                on_progress(completed)
            continue
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16,
                            enabled=precision == 'bf16'):
            memory = model.encode([trajectory])
            result = model.supervise(memory, value_loss_kind=value_loss_kind)
        count += result.action_count
        if result.value_loss_sum is not None:
            value_count += result.value_count
            value_positions += result.value_position_count
            prediction_statistics = []
            for predictions, targets in zip(result.value_predictions, result.return_targets, strict=True):
                moments: list[torch.Tensor] = []
                predicted = predictions.float()
                truth = targets.float()
                residual = predicted - truth
                prediction_variance, prediction_mean = torch.var_mean(predicted, correction=0)
                target_variance, target_mean = torch.var_mean(truth, correction=0)
                residual_variance, residual_mean = torch.var_mean(residual, correction=0)
                moments.extend((torch.nn.functional.smooth_l1_loss(predicted, truth),
                                residual.abs().mean(), residual.square().mean(),
                                prediction_mean, prediction_variance, target_mean, target_variance,
                                residual_mean, residual_variance))
                prediction_statistics.append(torch.stack(moments))
            flattened = (torch.stack(prediction_statistics).flatten() if prediction_statistics else
                         result.value_loss_sum.new_empty((0,)))
            prediction_values = torch.cat((result.value_loss_sum.reshape(1),
                                           flattened)).cpu().tolist()
            value_total += prediction_values[0]
            for start in range(1, len(prediction_values), 9):
                value_moment_count += 1
                for offset, kind in enumerate(('decision',)):
                    moment_row = prediction_values[start + 9 * offset:start + 9 * (offset + 1)]
                    for metric, value in zip(('huber', 'mae', 'mse'), moment_row[:3], strict=True):
                        value_statistics[f'{kind}_{metric}'] += value
                    for column, quantity in ((3, 'prediction'), (5, 'target'), (7, 'residual')):
                        # Merge central moments with equal mass per trajectory.
                        # Each incoming variance already averages its positions.
                        current = value_moments[kind]
                        delta = moment_row[column] - current[f'{quantity}_mean']
                        current[f'{quantity}_mean'] += delta / value_moment_count
                        current[f'{quantity}_m2'] += moment_row[column + 1] + delta * delta * (
                            value_moment_count - 1) / value_moment_count
            del prediction_statistics, prediction_values, flattened
        # Encoding already adapted each observation; reuse its scene metadata.
        # The fallback preserves manually constructed legacy TraceMemory values.
        kinds = (tuple(memory.scene_types[i] if i >= 0 else 'game_over'
                       for i in memory.scene_indices[0])
                 if memory.scene_types is not None else
                 tuple(step.array_scene.scene_type if isinstance(step, ArrayTraceStep) else
                       SceneInputAdapter().encode(step.observation).scene_type
                       for step in trajectory))
        scene_kinds = tuple(dict.fromkeys(kinds[t] for t, step in enumerate(trajectory)
                                         if not step.space.terminal))
        scene_indices = {kind: index for index, kind in enumerate(scene_kinds)}
        rows, groups = [], []
        effective_actions: set[int] = set()
        for row, (_, t, _) in enumerate(result.choices):
            if result.branching[row]:
                metrics = by_scene[kinds[t]]
                metrics['choices'] += 1
                rows.append(row)
                groups.append(scene_indices[kinds[t]])
                effective_actions.add(t)
        # All choice losses/correctness stay on device until grouped statistics
        # and the total loss can be read together. Forced choices contribute
        # neither to the choice count nor the effective-action denominator.
        statistics = result.choice_log_probs.new_zeros((len(scene_kinds), 2), dtype=torch.float32)
        if rows:
            indices = torch.tensor(rows, dtype=torch.long, device=result.targets.device)
            group_indices = torch.tensor(groups, dtype=torch.long, device=result.targets.device)
            losses = -result.choice_log_probs.index_select(0, indices)
            correct = result.choice_correct.index_select(0, indices)
            statistics.index_add_(0, group_indices,
                                  torch.stack((losses, correct), dim=1).to(torch.float32))
        values = torch.cat((result.loss_sum.reshape(1), statistics.flatten())).cpu().tolist()
        total += values[0]
        for index, kind in enumerate(scene_kinds):
            metrics = by_scene[kind]
            metrics['loss_sum'] += values[1 + 2 * index]
            metrics['correct_choices'] += int(values[2 + 2 * index])
        # Decode against demonstrated history. The policy rolls back each
        # predicted suffix before committing the demonstration to its cache.
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16,
                            enabled=precision == 'bf16'):
            decoded_actions = model.act_trajectory(memory, use_cache=use_cache)
        for t, step in enumerate(trajectory):
            if step.space.terminal:
                continue
            metrics = by_scene[kinds[t]]
            metrics['actions'] += 1
            metrics['effective_actions'] += int(t in effective_actions)
            decoded = decoded_actions[t]
            step.space.command(decoded, revision=step.space.revision)
            metrics['correct'] += int(decoded == step.action)
        # Release device memory before asking a streamed source for its next
        # trajectory. No encoded history or supervision survives this boundary.
        del memory, result, statistics, trajectory, step
        if rows:
            del losses, correct, indices, group_indices
        completed += 1
        if on_progress is not None:
            on_progress(completed)
    value_metrics = {key: value/max(value_count, 1) for key, value in value_statistics.items()}
    for kind, accumulated in value_moments.items():
        variances = {quantity: max(0.0, accumulated[f'{quantity}_m2'] / max(value_moment_count, 1))
                     for quantity in ('prediction', 'target', 'residual')}
        target_spread = variances['target']
        # R2 uses the mean of this evaluated target distribution as its center;
        # it is a diagnostic comparison, not a constant fitted on training data.
        # For zero target variance, a zero numerator scores 1 and any other
        # numerator scores 0. No labelled trajectories report zero throughout.
        explained_variance = r2 = 0.0
        if value_moment_count:
            explained_variance = (1 - variances['residual'] / target_spread
                                  if target_spread else float(variances['residual'] == 0))
            mse = value_metrics[f'{kind}_mse']
            r2 = 1 - mse / target_spread if target_spread else float(mse == 0)
        value_metrics.update({
            f'{kind}_prediction_mean': accumulated['prediction_mean'],
            f'{kind}_target_mean': accumulated['target_mean'],
            f'{kind}_prediction_std': math.sqrt(variances['prediction']),
            f'{kind}_target_std': math.sqrt(target_spread),
            f'{kind}_bias': accumulated['residual_mean'],
            f'{kind}_explained_variance': explained_variance,
            f'{kind}_r2': r2,
        })
    return dict(loss=total/max(count, 1) + value_loss_weight*value_total/max(value_count, 1),
                action_loss=total/max(count, 1), effective_actions=count,
                value_loss=value_total/max(value_count, 1), value_count=value_count,
                value_position_count=value_positions,
                value_metrics=value_metrics, by_scene=dict(by_scene))


