"""Full-trajectory imitation updates, evaluation and resumable checkpoints."""

import argparse
import math
import random
import resource
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch._functorch import config as aot_config

from encoding.scene_input import SceneInputAdapter
from monitoring.terminal import TrainingUI
from policy.action_diagnostics import action_head_collapse_metrics
from policy.contracts import schema_fingerprint
from policy.returns import BOSS_REWARD, FLOOR_REWARD, VICTORY_REWARD, trajectory_returns
from policy.scene_trace import ArrayTraceStep, PolicyStep, SceneTracePolicy
from training.batching import plan_epoch, trajectory_length
from training.checkpoints import (
    atomic_save_checkpoint,
    save_epoch_snapshot,
    save_evaluation_snapshot,
)
from training.data.dataset import TraceDataset
from training.data.loading import load_microbatches
from training.monitoring import (
    log_evaluation_progress,
    log_evaluation_summary,
    log_monitoring_guide,
    log_training_metrics,
)
from training.optimizers import build_optimizers, build_schedulers
from training.process_memory import current_process_memory

# Bump these manually when persisted state or training semantics become incompatible.
_CHECKPOINT_VERSION = 'scene-trace-training-v9'
_WORKFLOW_VERSION = 'progress-return-advantage-v1'
_COLLAPSE_EVERY_UPDATES = 20


class _CollapseOptions(TypedDict, total=False):
    track_collapse: bool


def sample_action_head_collapse(successful_updates: int) -> bool:
    """Sample the next successful update; retries keep the same learning clock."""
    return (successful_updates + 1) % _COLLAPSE_EVERY_UPDATES == 0


def _training_signature(signature: Mapping[str, object]) -> dict[str, object]:
    """Exclude execution choices from older checkpoint compatibility records."""
    runtime = {'scene_attention', 'compile_query_head', 'compile_targets', 'activation_checkpointing',
               'evaluation_engine'}
    result = {key: value for key, value in signature.items()
              if key not in runtime and not key.startswith('eval_')}
    # Earlier checkpoints used Huber before the runtime loss selector existed.
    result.setdefault('value_loss_kind', 'huber')
    trace_heads = result.get('trace_heads', 8)
    inherited_heads = result.get('heads', 4) if trace_heads is None else trace_heads
    if result.get('action_heads', 0) in (0, inherited_heads):
        result.pop('action_heads', None)
    batching = result.get('batching')
    if isinstance(batching, dict) and batching.get('accumulation_tokens', 0):
        # The token target supersedes the inactive fixed microbatch count.
        result.pop('accumulation_steps', None)
    return result


def _model_configuration(config: Mapping[str, object]) -> dict[str, object]:
    """Normalize additive compatibility fields without changing model identity."""
    result = dict(config)
    if result.get('trace_backend', 'sdpa') == 'sdpa':
        # Original v6 SDPA configurations predate the optional recurrent backend.
        for name, default in (('trace_backend', 'sdpa'), ('gdn2_heads', 8),
                              ('gdn2_key_dimension', 32), ('gdn2_value_dimension', 32),
                              ('gdn2_chunk_size', 32)):
            result.setdefault(name, default)
    trace_heads = result.get('trace_heads', 8)
    inherited_heads = result.get('heads', 4) if trace_heads is None else trace_heads
    if result.get('action_heads', 0) in (0, inherited_heads):
        result.pop('action_heads', None)
    return result


def evaluation_boundaries(update_count: int, rounds_per_epoch: int) -> tuple[int, ...]:
    """Space evaluations over complete update groups, including the final group.

    A short epoch cannot evaluate more often than its number of update boundaries.
    Integer arithmetic rounds each requested fraction up without floating point drift.
    """
    if update_count < 0 or rounds_per_epoch < 1:
        raise ValueError('update count must be nonnegative and rounds per epoch positive')
    rounds = min(update_count, rounds_per_epoch)
    return tuple((index * update_count + rounds - 1) // rounds
                 for index in range(1, rounds + 1))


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


def advantage_strength(args: argparse.Namespace, *, epoch: int, update_index: int,
                       update_count: int) -> float:
    """Derive the warmup/ramp phase from the persisted epoch/update boundary."""
    if not args.advantage_enabled:
        return 0.0
    progress = epoch + update_index / max(update_count, 1)
    elapsed = progress - args.advantage_warmup_epochs
    if elapsed < 0:
        return 0.0
    if args.advantage_ramp_epochs == 0:
        return 1.0
    return min(1.0, float(elapsed / args.advantage_ramp_epochs))


def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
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
             value_loss_kind: str = 'huber', precision: str = 'fp32') -> dict[str, Any]:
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
    value_statistics = dict(scene_huber=0.0, action_huber=0.0, scene_mae=0.0,
                            action_mae=0.0, scene_mse=0.0, action_mse=0.0)
    value_moment_count = 0
    value_moments = {kind: {f'{quantity}_{statistic}': 0.0
                           for quantity in ('prediction', 'target', 'residual')
                           for statistic in ('mean', 'm2')}
                     for kind in ('scene', 'action')}
    for trajectory in trajectories:
        if trajectory and all(step.space.terminal for step in trajectory):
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
                for offset in range(2):
                    predicted = predictions[offset::2].float()
                    truth = targets[offset::2].float()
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
            for start in range(1, len(prediction_values), 18):
                value_moment_count += 1
                for offset, kind in enumerate(('scene', 'action')):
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


def _atomic_checkpoint(path: Path, state: dict[str, Any]) -> None:
    atomic_save_checkpoint(path, state)


def _resources(device: str) -> dict[str, float]:
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = {'resources/process_peak_rss_bytes': float(rss if sys.platform == 'darwin' else rss*1024)}
    values.update({f'resources/process_{key}': float(value)
                   for key, value in current_process_memory().items()})
    if device == 'mps':
        values['resources/mps_allocated_bytes'] = float(torch.mps.current_allocated_memory())
        values['resources/mps_driver_bytes'] = float(torch.mps.driver_allocated_memory())
    elif device == 'cuda':
        values['resources/cuda_allocated_bytes'] = float(torch.cuda.memory_allocated())
    return values


def _resource_summary(metrics: dict[str, float]) -> dict[str, str]:
    labels = {
        'resources/process_peak_rss_bytes': '主进程峰值 RSS GiB',
        'resources/process_current_rss_bytes': '主进程当前 RSS GiB',
        'resources/process_physical_footprint_bytes': '主进程 footprint GiB',
        'resources/mps_allocated_bytes': 'MPS 张量分配 GiB',
        'resources/mps_driver_bytes': 'MPS 驱动分配 GiB',
    }
    values = {label: f'{metrics[key]/2**30:.2f}' for key, label in labels.items() if key in metrics}
    # TrainingUI keeps previous named metrics. Clear stale "current" readings
    # explicitly if a later native sample is unavailable.
    for key in ('resources/process_current_rss_bytes', 'resources/process_physical_footprint_bytes'):
        values.setdefault(labels[key], '不可用')
    return values


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    from monitoring.tracking import TrackingRun, atomic_json, dashboard_url
    from training.config import effective_compile_targets, resolved_config
    from training.game_evaluation import prepare_engine, run_games
    from training.model_setup import configure_model_runtime, model_config, parameter_report
    from training.runtime import mps_environment

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    config = model_config(args, inputs.vocabulary)
    value_loss_kind = getattr(args, 'value_loss_kind', 'huber')
    if value_loss_kind not in ('huber', 'mse'):
        raise ValueError('value loss kind must be huber or mse')
    args.value_loss_kind = value_loss_kind
    compile_targets = effective_compile_targets(args)
    signature = {k: v for k, v in vars(args).items() if k in (
        'architecture', 'dimension', 'heads', 'trace_heads', 'scene_layers', 'trace_layers',
        'summary_tokens', 'scene_ffn_dimension', 'trace_ffn_dimension',
        'identity_embedding_dim', 'category_embedding_dim', 'number_embedding_dim',
        'attribute_dimension',
        'action_head_dimension', 'action_heads', 'value_head_dimension',
        'max_entities', 'max_action_tokens', 'max_trace_tokens', 'optimizer', 'lr', 'muon_lr',
        'muon_momentum', 'muon_adjust_lr_fn', 'weight_decay', 'batch_size', 'accumulation_steps',
        'seed', 'lr_schedule', 'warmup_ratio', 'min_lr_ratio',
        'device', 'scene_loops', 'trace_loops', 'value_loss_weight', 'value_loss_kind', 'precision',
        'advantage_enabled', 'advantage_warmup_epochs', 'advantage_ramp_epochs',
        'advantage_temperature', 'advantage_min_weight', 'advantage_max_weight',
    )}
    # Preserve v6 SDPA signatures; unused GDN-2 options do not change that model.
    if config.trace_backend == 'gdn2':
        signature.update({name: getattr(config, name) for name in (
            'trace_backend', 'gdn2_heads', 'gdn2_key_dimension', 'gdn2_value_dimension',
            'gdn2_chunk_size',
        )})
    # The full training set and independent loss denominators are checkpoint semantics.
    signature['workflow'] = _WORKFLOW_VERSION
    if inputs.partition is not None:
        signature['dataset_split'] = inputs.partition['fingerprint']
    elif inputs.validation:
        signature['dataset_split'] = dict(train=inputs.train, validation=inputs.validation)
    signature['model_architecture'] = 'scene-trace-v15'
    signature['return_objective'] = dict(floor_reward=FLOOR_REWARD, boss_reward=BOSS_REWARD,
                                       victory_reward=VICTORY_REWARD, discount=1.0,
                                       loss='smooth-l1' if value_loss_kind == 'huber' else 'half-mse',
                                       incomplete='masked')
    dynamic_batches = bool(args.bucket_size or args.batch_tokens or args.accumulation_tokens)
    if dynamic_batches:
        signature['batching'] = dict(version=1, bucket_size=args.bucket_size,
                                    batch_tokens=args.batch_tokens,
                                    accumulation_tokens=args.accumulation_tokens)
    signature['trace_backbone'] = config.trace_metadata()
    signature['schema'] = schema_fingerprint()
    signature['vocabulary'] = inputs.vocabulary.fingerprint()
    if args.lr_schedule != 'constant':
        signature['epochs'] = args.epochs
    signature = _training_signature(signature)
    output: Path = args.output
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    resume = None
    if args.resume:
        resume = torch.load(checkpoint if args.resume == 'latest' else Path(args.resume),
                            weights_only=True, map_location='cpu')
        if resume['signature'].get('workflow') != _WORKFLOW_VERSION:
            raise ValueError('incompatible training workflow checkpoint; '
                             'start a new run using all admitted trajectories and game evaluation')
        if resume.get('phase') not in ('training', 'games', 'finalize'):
            raise ValueError('invalid training checkpoint phase')
    if resume is not None:
        saved_model = resume['report']['config']
        # These structural fields were not recorded in older hand-written signatures.
        # Missing fields mean the original SceneTraceConfig defaults, not a wildcard.
        changed_structure = any(saved_model.get(name, default) != getattr(config, name)
                                for name, default in (('trace_width', 0),
                                                      ('field_dimension', 0),
                                                      ('crystal_channels', 4)))
        saved_trace_heads = saved_model.get('trace_heads', 8)
        saved_action_heads = (saved_model.get('action_heads', 0)
                              or (saved_model.get('heads', 4) if saved_trace_heads is None
                                  else saved_trace_heads))
        changed_structure |= saved_action_heads != config.effective_action_heads
        if (_training_signature(resume['signature']) != signature
                or resume['fingerprint'] != inputs.fingerprint
                or resume['version'] != _CHECKPOINT_VERSION or changed_structure):
            raise ValueError('incompatible trace training checkpoint or changed data')
        if args.epochs < resume['epoch']:
            raise ValueError('epochs is smaller than completed checkpoint epochs')
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'bootstrap-metrics.json')):
        raise ValueError('output already contains training artifacts')
    # A finalized epoch already has its evaluation; committing it needs no engine.
    first_pending_epoch = (1 if resume is None else
                           resume['epoch'] + 1 + int(resume['phase'] == 'finalize'))
    next_evaluation = ((first_pending_epoch + args.eval_every_epochs - 1)
                       // args.eval_every_epochs * args.eval_every_epochs)
    needs_evaluation = args.eval_enabled and next_evaluation <= args.epochs
    engine_identity = prepare_engine(args) if needs_evaluation else ''
    lengths = dict.fromkeys(inputs.train, 1)
    if dynamic_batches:
        ui.stage('读取训练轨迹长度索引' if inputs.trace_lengths is not None else
                 '统计训练轨迹的 Trace token 长度', len(inputs.train))
        for completed, index in enumerate(inputs.train, 1):
            lengths[index] = (inputs.trace_lengths[index] if inputs.trace_lengths is not None else
                              trajectory_length(inputs.trajectories[index]))
            if lengths[index] > args.max_trace_tokens:
                raise ValueError(f'trajectory {index}: {lengths[index]} Trace tokens exceed '
                                 f'max_trace_tokens={args.max_trace_tokens}; history was not truncated')
            ui.update(completed=completed)

    def epoch_plan(number: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return plan_epoch(inputs.train, lengths, seed=args.seed + number,
                          batch_size=args.batch_size, bucket_size=args.bucket_size,
                          batch_tokens=args.batch_tokens, accumulation_steps=args.accumulation_steps,
                          accumulation_tokens=args.accumulation_tokens)

    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(exist_ok=True)
    # Preserve the historical signature file while recording every user-editable option separately.
    atomic_json(output / 'resolved-config.json', signature)
    atomic_json(output / 'run-config.json', resolved_config(args))
    if inputs.partition is not None:
        atomic_json(output / 'dataset-split.json', inputs.partition)
    atomic_json(output / 'runtime-environment.json', {'mps': mps_environment()})
    model = SceneTracePolicy(config).to(args.device)
    configure_model_runtime(model, args)
    optimizers = build_optimizers(model, args)
    parameters = parameter_report(model, optimizers)
    atomic_json(output / 'parameters.json', parameters)
    ui.configure(output=output, experiment=output.name, device=args.device,
                 parameters=parameters['total_parameters'], scene_width=config.dimension,
                 trace_width=config.trace_dimension,
                 dashboard=(dashboard_url(args.dashboard_host, args.dashboard_port)
                            if args.trackio and args.live_dashboard else ''))
    total_steps = (sum(len(epoch_plan(number)) for number in range(args.epochs))
                   if args.lr_schedule != 'constant' else 0)
    schedulers = build_schedulers(optimizers, args, total_steps)
    report: dict[str, Any] = dict(architecture='scene-trace-v15', fingerprint=inputs.fingerprint,
                                config=config.to_dict(), precision=args.precision,
                                compile_query_head='query_head' in compile_targets,
                                compile_targets=compile_targets,
                                epochs=[], train_runs=len(inputs.train),
                                trace_backbone=config.trace_metadata(), parameters=parameters,
                                limitations=[
                                    'Native execution continuity is not source-state equivalence',
                                    'Training imitation loss does not establish win rate',
                                    'Return predictions describe demonstration continuation, '
                                    'not optimal autonomous-policy values'])
    if inputs.validation:
        report['validation_runs'] = len(inputs.validation)
    epoch, position, total, count, updates, global_updates = 0, 0, 0.0, 0, 0, 0
    value_total, value_count, value_positions = 0.0, 0, 0
    weighted_total, weight_sum = 0.0, 0.0
    skipped_updates, epoch_seconds = 0, 0.0
    phase = 'training'
    games: dict[str, Any] | None = None
    evaluation_rounds: list[dict[str, Any]] = []
    evaluation_round: int | None = None
    if resume:
        model.load_state_dict(resume['model'])
        for optimizer, state in zip(optimizers, resume['optimizers'], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, resume['schedulers'], strict=True):
            scheduler.load_state_dict(state)
        epoch, position = resume['epoch'], resume['position']
        total, count, updates = resume['total'], resume['count'], resume['updates']
        value_total, value_count = resume['value_total'], resume['value_count']
        value_positions = resume['value_positions']
        weighted_total, weight_sum = resume['weighted_total'], resume['weight_sum']
        global_updates = resume['global_updates']
        skipped_updates = resume['skipped_updates']
        epoch_seconds = resume['epoch_seconds']
        phase, games = resume['phase'], resume['games']
        evaluation_rounds = resume.get('evaluation_rounds', [])
        evaluation_round = resume.get('evaluation_round')
        if phase == 'games' and 'evaluation_round' not in resume:
            # Earlier checkpoints had a single epoch-end round and its legacy
            # journal path. Keep that identity even if new settings request more rounds.
            evaluation_round = 1
        report = resume['report']
        torch.set_rng_state(resume['rng'])
        random.setstate(resume['python_rng'])
        if args.device == 'mps':
            torch.mps.set_rng_state(resume['device_rng'])
        elif args.device == 'cuda':
            torch.cuda.set_rng_state_all(resume['device_rng'])
    # Report the current effective options after restoring a checkpoint report.
    report['compile_targets'] = compile_targets
    report['compile_query_head'] = 'query_head' in compile_targets
    report['scene_attention'] = args.scene_attention
    report['return_objective'] = signature['return_objective']
    report['value_loss_kind'] = value_loss_kind

    def save() -> None:
        _atomic_checkpoint(checkpoint, dict(version=_CHECKPOINT_VERSION, signature=signature,
            fingerprint=inputs.fingerprint, model=model.state_dict(),
            optimizers=[o.state_dict() for o in optimizers], schedulers=[s.state_dict() for s in schedulers],
            epoch=epoch, position=position, total=total, count=count, updates=updates,
            weighted_total=weighted_total, weight_sum=weight_sum,
            value_total=value_total, value_count=value_count, value_positions=value_positions,
            global_updates=global_updates, skipped_updates=skipped_updates, phase=phase,
            epoch_seconds=epoch_seconds, games=games, evaluation_rounds=evaluation_rounds,
            evaluation_round=evaluation_round,
            report=report,
            rng=torch.get_rng_state(), python_rng=random.getstate(),
            device_rng=(torch.mps.get_rng_state() if args.device == 'mps'
                else torch.cuda.get_rng_state_all() if args.device == 'cuda' else None)))
        ui.summary({'最近完整检查点': checkpoint, '已保存更新步': global_updates})

    tracking = TrackingRun(output, enabled=args.trackio, project=args.trackio_project,
                           name=output.name, directory=args.trackio_directory,
                           config={'configuration': resolved_config(args), 'parameters': parameters},
                           resume=bool(args.resume), warning=ui.log)
    log_monitoring_guide(tracking)

    def run_round(round_index: int) -> None:
        nonlocal phase, games, epoch_seconds, evaluation_round
        phase = 'games'
        evaluation_round = round_index
        save()
        save_evaluation_snapshot(checkpoint, epoch=epoch+1, round_index=round_index,
                                 global_step=global_updates)
        started = time.perf_counter()
        games = run_games(args, model, ui, epoch=epoch+1, round_index=round_index,
                          global_step=global_updates, engine_identity=engine_identity,
                          on_progress=lambda report, ascension: log_evaluation_progress(
                              tracking, report, step=global_updates, epoch=epoch+1,
                              round_index=round_index, ascension=ascension))
        epoch_seconds += time.perf_counter()-started
        log_evaluation_summary(tracking, games['metrics'], suite=games['suite'],
                               step=global_updates, epoch=epoch+1, round_index=round_index,
                               complete=games['complete'], ascension=games.get('ascension'))
        evaluation_rounds.append(dict(games, position=position))
        evaluation_round = None
        phase = 'finalize' if position == len(inputs.train) else 'training'
        save()

    writer = None
    outcome = 'failed'
    try:
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(output / 'tensorboard'))
        if resume is None:
            save()
        while epoch < args.epochs:
            model.train()
            plan = epoch_plan(epoch)
            boundaries = [0]
            for group in plan:
                boundaries.append(boundaries[-1] + sum(len(batch) for batch in group))
            scheduled = ({boundaries[boundary]: index for index, boundary in enumerate(
                evaluation_boundaries(len(plan), args.eval_rounds_per_epoch), 1)}
                if args.eval_enabled and (epoch+1) % args.eval_every_epochs == 0 else {})

            def pending_round() -> int | None:
                if any(result['position'] == position for result in evaluation_rounds):
                    return None
                if not args.eval_enabled or (epoch+1) % args.eval_every_epochs:
                    return None
                if phase == 'games' and evaluation_round is not None:
                    return evaluation_round
                index = scheduled.get(position)
                previous = max((int(result['round']) for result in evaluation_rounds), default=0)
                return max(index, previous + 1) if index is not None else None

            # Mid-epoch checkpoints can precede or interrupt an evaluation. Complete
            # that boundary before consuming another training microbatch on resume.
            if position < len(inputs.train) and phase in ('training', 'games'):
                round_index = pending_round()
                if round_index is not None:
                    run_round(round_index)
                phase = 'training'
            if phase == 'training':
                if position not in boundaries:
                    raise ValueError('checkpoint position is not an optimizer-update boundary')
                ui.stage(f'训练 · epoch {epoch + 1}/{args.epochs}', len(inputs.train), position)
                remaining = plan[boundaries.index(position):]
                microbatches = tuple(batch for group in remaining for batch in group)
                with load_microbatches(
                    inputs.trajectories, microbatches, workers=args.data_workers,
                    prefetch_factor=args.prefetch_factor, seed=args.seed + epoch,
                    data_jit=args.data_jit, backend=args.data_backend,
                ) as microbatch_stream:
                    for selected in remaining:
                        ui.defer_interrupt = True
                        started = time.perf_counter()
                        # Hold this update and only the configured microbatch prefetch;
                        # encoding and GPU graph lifetime remain per microbatch.
                        batches = tuple(next(microbatch_stream) for _ in selected)
                        strength = advantage_strength(
                            args, epoch=epoch, update_index=boundaries.index(position),
                            update_count=len(plan))
                        collapse_options: _CollapseOptions = (
                            {'track_collapse': True}
                            if sample_action_head_collapse(global_updates) else {})
                        if (args.value_loss_weight == 1 and value_loss_kind == 'huber'
                                and args.precision == 'fp32'
                                and not args.advantage_enabled):
                            details = update(model, optimizers, batches, **collapse_options)
                        else:
                            details = update(
                                model, optimizers, batches, value_loss_weight=args.value_loss_weight,
                                value_loss_kind=value_loss_kind,
                                precision=args.precision, advantage_strength=strength,
                                advantage_temperature=args.advantage_temperature,
                                advantage_min_weight=args.advantage_min_weight,
                                advantage_max_weight=args.advantage_max_weight, **collapse_options)
                        del batches
                        elapsed = time.perf_counter()-started
                        epoch_seconds += elapsed
                        total += details['loss_sum']
                        weighted_total += details.get('weighted_loss_sum', details['loss_sum'])
                        weight_sum += details.get('action_weight_sum', details['effective_actions'])
                        count += int(details['effective_actions'])
                        value_total += details['value_loss_sum']
                        value_count += int(details['value_count'])
                        value_positions += int(details['value_position_count'])
                        updates += int(details['updated'])
                        global_updates += int(details['updated'])
                        skipped_updates += int(not details['updated'])
                        position += sum(len(batch) for batch in selected)
                        if details['updated']:
                            for scheduler in schedulers:
                                scheduler.step()
                        metrics = {'train/loss': float(details['loss']),
                                   'train/action_loss': float(details['action_loss']),
                                   'train/value_loss': float(details['value_loss']),
                                   'train/weighted_policy_loss': float(details.get(
                                       'weighted_policy_loss', details['action_loss'])),
                                   'train/advantage_strength': strength,
                                   'train/mean_action_weight': float(details.get(
                                       'action_weight_sum', details['effective_actions']))
                                       / max(int(details['effective_actions']), 1),
                                   'train/effective_actions': float(details['effective_actions']),
                                   'train/value_trajectories': float(details['value_count']),
                                   'train/value_positions': float(details['value_position_count']),
                                   'train/grad_norm': float(details['grad_norm']),
                                   'train/effective_actions_per_second': details['effective_actions']/max(elapsed, 1e-9),
                                   'train/update_seconds': elapsed, 'train/epoch': float(epoch+1),
                                   'train/skipped_updates': float(skipped_updates), **_resources(args.device)}
                        metrics['train/microbatches'] = float(len(selected))
                        metrics.update({name: float(value) for name, value in details.items()
                                        if name.startswith('collapse/')})
                        metrics['train/trajectories'] = float(sum(len(batch) for batch in selected))
                        for name in ('teacher_forced_choice_accuracy', 'teacher_forced_action_accuracy'):
                            if name in details:
                                metrics[f'train/{name}'] = float(details[name])
                        for name in ('choices', 'accuracy_actions'):
                            if name in details:
                                metrics[f'train/{name}'] = float(details[name])
                        if dynamic_batches:
                            tokens = sum(lengths[i] for batch in selected for i in batch)
                            padded = sum(len(batch) * max(lengths[i] for i in batch)
                                         for batch in selected)
                            metrics.update({'train/trace_tokens': float(tokens),
                                            'train/padded_trace_tokens': float(padded),
                                            'train/padding_fraction': 1 - tokens / padded})
                        for optimizer in optimizers:
                            metrics[f'optimizer/{type(optimizer).__name__}/lr'] = optimizer.param_groups[0]['lr']
                        log_training_metrics(tracking, metrics, step=global_updates,
                                             updated=bool(details['updated']))
                        if details['updated']:
                            if writer is not None:
                                for key, value in metrics.items():
                                    writer.add_scalar(key, value, global_updates)
                        ui.summary({'更新步': global_updates, '训练损失': f'{details["loss"]:.5f}',
                                    '动作 CE': f'{details["action_loss"]:.5f}',
                                    '价值损失': f'{details["value_loss"]:.5f}',
                                    '有效动作/秒': f'{metrics["train/effective_actions_per_second"]:.2f}',
                                    '更新耗时/秒': f'{elapsed:.2f}',
                                    **_resource_summary(metrics)})
                        ui.summary({label: (f'{details[name]:.1%}' if name in details
                                            else '无非强制选择') for name, label in (
                            ('teacher_forced_choice_accuracy', '教师强制选择准确率'),
                            ('teacher_forced_action_accuracy', '教师强制完整动作准确率'))})
                        ui.update(completed=position)
                        if ui.stop_requested or (args.checkpoint_every_steps and
                                                  global_updates % args.checkpoint_every_steps == 0):
                            save()
                        if ui.stop_requested:
                            outcome = 'interrupted'
                            ui.stage('已保存并停止')
                            return 130
                        ui.defer_interrupt = False
                        round_index = pending_round()
                        if round_index is not None and position < len(inputs.train):
                            run_round(round_index)
                            ui.stage(f'训练 · epoch {epoch + 1}/{args.epochs}',
                                     len(inputs.train), position)
                phase = 'games'
                save()  # Game evaluation always begins from an intact training checkpoint.
            if phase == 'games':
                round_index = pending_round()
                if round_index is not None:
                    run_round(round_index)
                phase = 'finalize'
                save()
            if phase != 'finalize':
                raise ValueError('invalid training checkpoint phase')
            held_out: dict[str, Any] | None = None
            if inputs.validation:
                ui.stage(f'验证 · epoch {epoch + 1}/{args.epochs}', len(inputs.validation))
                validation_started = time.perf_counter()
                held_out = evaluate(model, (inputs.trajectories[index] for index in inputs.validation),
                                    value_loss_weight=args.value_loss_weight,
                                    value_loss_kind=value_loss_kind, precision=args.precision)
                epoch_seconds += time.perf_counter() - validation_started
                scenes = list(held_out['by_scene'].values())
                choices = sum(row['choices'] for row in scenes)
                actions = sum(row['actions'] for row in scenes)
                validation_metrics = {f'validation/{key}': float(held_out[key]) for key in (
                    'loss', 'action_loss', 'value_loss', 'value_count', 'effective_actions')}
                validation_metrics.update({f'validation/value/{key}': float(value)
                                           for key, value in held_out['value_metrics'].items()})
                if choices:
                    validation_metrics['validation/teacher_forced_choice_accuracy'] = (
                        sum(row['correct_choices'] for row in scenes) / choices)
                if actions:
                    validation_metrics['validation/decoded_action_accuracy'] = (
                        sum(row['correct'] for row in scenes) / actions)
                tracking.log(validation_metrics, step=global_updates)
                if writer is not None:
                    for key, value in validation_metrics.items():
                        writer.add_scalar(key, value, global_updates)
                ui.summary({'验证动作 CE': f'{held_out["action_loss"]:.5f}',
                            '验证价值损失': f'{held_out["value_loss"]:.5f}'})
            report['epochs'].append(dict(epoch=epoch+1,
                loss=weighted_total/max(weight_sum, 1e-12)
                     + args.value_loss_weight*value_total/max(value_count, 1),
                weighted_policy_loss=weighted_total/max(weight_sum, 1e-12),
                action_weight_sum=weight_sum,
                action_loss=total/max(count, 1), value_loss=value_total/max(value_count, 1),
                value_count=value_count, value_position_count=value_positions,
                effective_actions=count, optimizer_updates=updates, global_updates=global_updates,
                autonomous_evaluation=games, autonomous_evaluations=evaluation_rounds,
                seconds=epoch_seconds,
                **_resources(args.device),
                **({'validation': held_out} if held_out is not None else {})))
            epoch += 1
            position, total, count, updates, epoch_seconds = 0, 0.0, 0, 0, 0.0
            value_total, value_count, value_positions = 0.0, 0, 0
            weighted_total, weight_sum = 0.0, 0.0
            phase, games = 'training', None
            evaluation_rounds = []
            evaluation_round = None
            save()
            if args.checkpoint_every_epoch:
                save_epoch_snapshot(checkpoint, epoch, keep_last=args.checkpoint_keep_last)
            atomic_json(output / 'bootstrap-metrics.json', report)
        # A crash may have saved the completed epoch before its JSON report.
        # Reconcile it even when a completed resume has no further epochs to run.
        atomic_json(output / 'bootstrap-metrics.json', report)
        model.save_pretrained(output / 'model')
        outcome = 'completed'
        ui.stage('Scene/Trace 训练完成')
        return 0
    except KeyboardInterrupt:
        outcome = 'interrupted'
        ui.stage('已中断；从最近完整检查点恢复')
        raise
    except Exception as error:
        ui.stage('运行失败；完整检查点已保留')
        ui.log(f'{type(error).__name__}: {error}')
        raise
    finally:
        ui.defer_interrupt = False
        tracking.finish(outcome)
        if writer is not None:
            writer.close()


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    from monitoring.tracking import TrackingRun
    from training.game_evaluation import prepare_engine, run_games
    from training.model_setup import configure_model_runtime, model_config

    checkpoint = args.checkpoint or args.output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state.get('version') != _CHECKPOINT_VERSION or state['fingerprint'] != inputs.fingerprint:
        raise ValueError('incompatible checkpoint or changed evaluation source binding')
    # Evaluation follows the saved training objective, including legacy Huber
    # checkpoints that predate the selector; current configuration cannot relabel it.
    saved_loss_kind = state['signature'].get('value_loss_kind', 'huber')
    if saved_loss_kind not in ('huber', 'mse'):
        raise ValueError('checkpoint value loss kind must be huber or mse')
    args.value_loss_kind = saved_loss_kind
    config = model_config(args, inputs.vocabulary)
    saved_config = _model_configuration(state['report']['config'])
    if (_model_configuration(config.to_dict()) != saved_config
            or state['signature']['schema'] != schema_fingerprint()
            or state['signature']['trace_backbone'] != config.trace_metadata()):
        raise ValueError('evaluation model configuration differs from checkpoint')
    torch.set_num_threads(args.threads)
    model = SceneTracePolicy(config).to(args.device)
    configure_model_runtime(model, args)
    model.load_state_dict(state['model'])
    ui.configure(output=args.output, experiment=args.output.name, device=args.device,
                 scene_width=config.dimension, trace_width=config.trace_dimension)
    # A checkpoint saved before epoch-finalization still belongs to the current epoch.
    epoch = state['epoch'] + int(state['phase'] != 'training' or state['position'] > 0)
    completed_rounds = state.get('evaluation_rounds', [])
    epoch_snapshot = state['phase'] == 'training' and state['position'] == 0
    if epoch_snapshot and state['report']['epochs']:
        completed_rounds = state['report']['epochs'][-1].get('autonomous_evaluations', [])
    pending_index = state.get('evaluation_round')
    if pending_index is not None:
        round_index = int(pending_index)
    elif state['phase'] == 'games' and 'evaluation_round' not in state:
        round_index = 1
    elif completed_rounds:
        latest = completed_rounds[-1]
        same_boundary = epoch_snapshot or latest['position'] == state['position']
        round_index = int(latest['round']) + int(
            not same_boundary or latest['global_step'] != state['global_updates'])
    else:
        round_index = 1
    engine_identity = prepare_engine(args)
    tracking = TrackingRun(args.output, enabled=args.trackio, project=args.trackio_project,
                           directory=args.trackio_directory, resume=True, warning=ui.log)
    outcome = 'failed'
    try:
        games = run_games(args, model, ui, epoch=epoch, round_index=round_index,
                          global_step=state['global_updates'], engine_identity=engine_identity,
                          on_progress=lambda report, ascension: log_evaluation_progress(
                              tracking, report, step=state['global_updates'], epoch=epoch,
                              round_index=round_index, ascension=ascension))
        log_evaluation_summary(tracking, games['metrics'], suite=games['suite'],
                               step=state['global_updates'], epoch=epoch,
                               round_index=round_index,
                               complete=games['complete'], ascension=games.get('ascension'))
        outcome = 'completed'
    except KeyboardInterrupt:
        outcome = 'interrupted'
        raise
    finally:
        tracking.finish(outcome)
    ui.stage('自主游玩评估完成')
    return 0
