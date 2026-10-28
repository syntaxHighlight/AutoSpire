"""Imitation training metric presentation and held-out evaluation adapter."""

import argparse
from collections.abc import Sequence

import torch

from training.evaluation_workflow import DevelopmentResult
from training.imitation_learning import EvaluationResult
from training.resources import resource_metrics


def update_metrics(details: dict[str, float | int], args: argparse.Namespace, *,
                   elapsed: float, strength: float, epoch: int, skipped_updates: int,
                   selected: Sequence[Sequence[int]], lengths: dict[int, int],
                   optimizers: Sequence[torch.optim.Optimizer]) -> dict[str, float]:
    dynamic_batches = bool(args.bucket_size or args.batch_tokens or args.accumulation_tokens)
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
               'train/skipped_updates': float(skipped_updates), **resource_metrics(args.device)}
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
    return metrics


def development_result(held_out: EvaluationResult) -> DevelopmentResult:
    """Keep full-set decoded actions (including forced actions) as the denominator."""
    scenes = list(held_out['by_scene'].values())
    choices = sum(row['choices'] for row in scenes)
    actions = sum(row['actions'] for row in scenes)
    correct_actions = sum(row['correct'] for row in scenes)
    metrics = {name: float(held_out[name]) for name in (
        'loss', 'action_loss', 'value_loss', 'value_count', 'effective_actions')}
    metrics.update({f'value/{name}': float(value)
                    for name, value in held_out['value_metrics'].items()})
    metrics.update(decoded_actions=float(actions), correct_actions=float(correct_actions),
                   decisions=float(actions))
    if choices:
        metrics['teacher_forced_choice_accuracy'] = (
            sum(row['correct_choices'] for row in scenes) / choices)
    if actions:
        metrics['decoded_action_accuracy'] = correct_actions / actions
    return DevelopmentResult(metrics=metrics, report=dict(held_out))
