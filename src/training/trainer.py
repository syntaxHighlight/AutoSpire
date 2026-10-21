"""Full-trajectory imitation updates, evaluation and resumable checkpoints."""

import argparse
import math
import random
import resource
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from encoding.scene_input import SceneInputAdapter
from monitoring.terminal import TrainingUI
from policy.contracts import schema_fingerprint
from policy.scene_trace import ArrayTraceStep, PolicyStep, SceneTracePolicy
from policy.value import terminal_result
from training.batching import plan_epoch, trajectory_length
from training.data.dataset import TraceDataset
from training.optimizers import build_optimizers, build_schedulers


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
            if trajectory and positions and trajectory[-1].space.terminal:
                terminal = trajectory[-1]
                evidence = terminal_result(terminal.array_scene if isinstance(
                    terminal, ArrayTraceStep) else terminal.observation, model.vocabulary)
                values += evidence is not None
    return actions, values


def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
           microbatches: Iterable[list[tuple[PolicyStep, ...]]], *,
           value_loss_weight: float = 1.0, precision: str = 'fp32') -> dict[str, float | int]:
    """Independently normalise action and value tasks without keeping graphs.

    Bounded sequences expose CPU labels up front, allowing one combined backward
    per microbatch. General one-pass iterables keep separate value gradients
    until both task denominators are known. Neither path retains encoded graphs
    across microbatches.
    """
    if not math.isfinite(value_loss_weight) or value_loss_weight < 0:
        raise ValueError('value loss weight must be finite and nonnegative')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('precision must be fp32 or bf16')
    denominators = (_supervision_counts(model, microbatches)
                    if isinstance(microbatches, Sequence) else None)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    value_gradients: list[torch.Tensor | None] = (
        [None] * len(parameters) if denominators is None else [])
    numerators = torch.zeros(2, device=model.device)
    total, count, value_total, value_count, value_positions = 0.0, 0, 0.0, 0, 0
    for batch in microbatches:
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16,
                            enabled=precision == 'bf16'):
            result = model.supervise(model.encode(batch))
        has_value = result.value_count > 0 and result.value_loss_sum is not None
        train_value = has_value and value_loss_weight > 0
        if denominators is not None:
            count += result.action_count
            value_count += result.value_count
            value_positions += result.value_position_count
            combined = None
            if result.action_count:
                numerators[0].add_(result.loss_sum.detach())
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
                # Value never reads query logits. Retain only the shared backbone
                # here, then run compiled-query backward without retain_graph;
                # Inductor's donated buffers require that final backward mode.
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
            total += numerator
            count += result.action_count
        del result, batch
    if denominators is not None:
        if (count, value_count) != denominators:
            raise RuntimeError('CPU supervision counts disagree with encoded training labels')
        total, value_total = numerators.cpu().tolist()
    action_loss = total / max(count, 1)
    value_loss = value_total / max(value_count, 1)
    details: dict[str, float | int] = dict(
        loss=action_loss + value_loss_weight * value_loss, loss_sum=total,
        action_loss=action_loss, effective_actions=count, value_loss=value_loss,
        value_loss_sum=value_total, value_count=value_count, value_position_count=value_positions,
        updated=0, grad_norm=0.0)
    if not count and not (value_count and value_loss_weight > 0):
        return details
    if denominators is None:
        for parameter, value_gradient in zip(parameters, value_gradients, strict=True):
            if parameter.grad is not None:
                parameter.grad.div_(max(count, 1))
            if value_gradient is not None:
                value_gradient.mul_(value_loss_weight / value_count)
                if parameter.grad is None:
                    parameter.grad = value_gradient
                else:
                    parameter.grad.add_(value_gradient)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    for optimizer in optimizers:
        optimizer.step()
    details.update(updated=1, grad_norm=float(norm))
    return details


@torch.no_grad()
def evaluate(model: SceneTracePolicy, trajectories: Iterable[tuple[PolicyStep, ...]], *,
             use_cache: bool = True, value_loss_weight: float = 1.0,
             precision: str = 'fp32') -> dict[str, Any]:
    if not math.isfinite(value_loss_weight) or value_loss_weight < 0:
        raise ValueError('value loss weight must be finite and nonnegative')
    if precision not in ('fp32', 'bf16'):
        raise ValueError('precision must be fp32 or bf16')
    model.eval()
    by_scene: dict[str, dict[str, float | int]] = defaultdict(
        lambda: dict(actions=0, correct=0, choices=0, correct_choices=0, loss_sum=0.0,
                     effective_actions=0))
    total, count, value_total, value_count, value_positions = 0.0, 0, 0.0, 0, 0
    value_statistics = dict(scene_loss=0.0, action_loss=0.0, scene_accuracy=0.0,
                            action_accuracy=0.0, scene_brier=0.0, action_brier=0.0,
                            scene_probability_mean=0.0, action_probability_mean=0.0,
                            scene_probability_variance=0.0, action_probability_variance=0.0)
    for trajectory in trajectories:
        if trajectory and all(step.space.terminal for step in trajectory):
            continue
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16,
                            enabled=precision == 'bf16'):
            memory = model.encode([trajectory])
            result = model.supervise(memory)
        count += result.action_count
        if result.value_loss_sum is not None:
            value_count += result.value_count
            value_positions += result.value_position_count
            prediction_statistics = result.value_loss_sum.new_zeros((10,), dtype=torch.float32)
            for prediction_logits, target in zip(result.value_logits, result.value_targets, strict=True):
                for offset in range(2):
                    position_logits = prediction_logits[offset::2].float()
                    truth = torch.full_like(position_logits, target)
                    probabilities = position_logits.sigmoid()
                    probability_means = probabilities.mean(dim=-1)
                    probability_variances = probabilities.var(dim=-1, correction=0)
                    prediction_statistics[offset] += (
                        torch.nn.functional.binary_cross_entropy_with_logits(position_logits, truth))
                    prediction_statistics[2 + offset] += (
                        ((probability_means >= 0.5) == bool(target)).float().mean())
                    prediction_statistics[4 + offset] += (
                        (probability_means - target).square().mean())
                    prediction_statistics[6 + offset] += probability_means.mean()
                    prediction_statistics[8 + offset] += probability_variances.mean()
            prediction_values = torch.cat((result.value_loss_sum.reshape(1),
                                           prediction_statistics)).cpu().tolist()
            value_total += prediction_values[0]
            for index, key in enumerate(value_statistics):
                value_statistics[key] += prediction_values[index + 1]
            del prediction_statistics, prediction_values
            if result.value_logits:
                del prediction_logits, position_logits, truth, probabilities
                del probability_means, probability_variances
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
            if len(result.scores.tokens[row]) > 1:
                metrics = by_scene[kinds[t]]
                metrics['choices'] += 1
                rows.append(row)
                groups.append(scene_indices[kinds[t]])
                effective_actions.add(t)
        # All choice losses/correctness stay on device until grouped statistics
        # and the total loss can be read together. Forced choices contribute
        # neither to the choice count nor the effective-action denominator.
        statistics = result.scores.logits.new_zeros((len(scene_kinds), 2), dtype=torch.float32)
        if rows:
            indices = torch.tensor(rows, dtype=torch.long, device=result.targets.device)
            group_indices = torch.tensor(groups, dtype=torch.long, device=result.targets.device)
            logits = result.scores.logits.index_select(0, indices).float()
            targets = result.targets.index_select(0, indices)
            losses = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
            correct = logits.argmax(dim=1).eq(targets)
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
            del logits, targets, losses, correct, indices, group_indices
    return dict(loss=total/max(count, 1) + value_loss_weight*value_total/max(value_count, 1),
                action_loss=total/max(count, 1), effective_actions=count,
                value_loss=value_total/max(value_count, 1), value_count=value_count,
                value_position_count=value_positions,
                value_metrics={key: value/max(value_count, 1)
                               for key, value in value_statistics.items()}, by_scene=dict(by_scene))


def _atomic_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def _resources(device: str) -> dict[str, float]:
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = {'resources/process_peak_rss_bytes': float(rss if sys.platform == 'darwin' else rss*1024)}
    if device == 'mps':
        values['resources/mps_allocated_bytes'] = float(torch.mps.current_allocated_memory())
        values['resources/mps_driver_bytes'] = float(torch.mps.driver_allocated_memory())
    elif device == 'cuda':
        values['resources/cuda_allocated_bytes'] = float(torch.cuda.memory_allocated())
    return values


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    from monitoring.tracking import TrackingRun, atomic_json
    from training.config import resolved_config
    from training.game_evaluation import prepare_engine, run_games
    from training.model_setup import model_config, parameter_report

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    config = model_config(args, inputs.vocabulary)
    signature = {k: v for k, v in vars(args).items() if k in (
        'architecture', 'dimension', 'heads', 'trace_heads', 'scene_layers', 'trace_layers',
        'summary_tokens', 'scene_ffn_dimension', 'trace_ffn_dimension',
        'max_entities', 'max_action_tokens', 'max_trace_tokens', 'optimizer', 'lr', 'muon_lr',
        'muon_momentum', 'muon_adjust_lr_fn', 'weight_decay', 'batch_size', 'accumulation_steps',
        'seed', 'lr_schedule', 'warmup_ratio', 'min_lr_ratio',
        'device', 'scene_loops', 'trace_loops', 'eval_enabled', 'eval_every_epochs',
        'eval_games', 'eval_ascension', 'eval_seed', 'eval_max_actions', 'eval_timeout',
        'eval_request_timeout', 'value_loss_weight', 'activation_checkpointing', 'precision', 'compile_query_head',
    )}
    # Preserve v6 SDPA signatures; unused GDN-2 options do not change that model.
    if config.trace_backend == 'gdn2':
        signature.update({name: getattr(config, name) for name in (
            'trace_backend', 'gdn2_heads', 'gdn2_key_dimension', 'gdn2_value_dimension',
            'gdn2_chunk_size',
        )})
    # Source partitions and both independent loss denominators are checkpoint semantics.
    signature['workflow'] = 'source-holdout-policy-value-v1'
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
    output: Path = args.output
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    resume = None
    if args.resume:
        resume = torch.load(checkpoint if args.resume == 'latest' else Path(args.resume),
                            weights_only=True, map_location='cpu')
        if resume['signature'].get('workflow') != 'source-holdout-policy-value-v1':
            raise ValueError('incompatible training workflow checkpoint; '
                             'start a new run with independent source validation and game evaluation')
        if resume.get('phase') not in ('training', 'games', 'finalize'):
            raise ValueError('invalid training checkpoint phase')
    engine_identity = prepare_engine(args) if args.eval_enabled else ''
    if args.eval_enabled:
        signature['evaluation_engine'] = engine_identity
    if resume is not None:
        if (resume['signature'] != signature or resume['fingerprint'] != inputs.fingerprint
                or resume['version'] != 'scene-trace-training-v6'):
            raise ValueError('incompatible trace training checkpoint or changed data')
        if args.epochs < resume['epoch']:
            raise ValueError('epochs is smaller than completed checkpoint epochs')
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'bootstrap-metrics.json')):
        raise ValueError('output already contains training artifacts')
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
    model = SceneTracePolicy(config).to(args.device)
    model.set_activation_checkpointing(args.activation_checkpointing)
    model.set_query_compilation(args.compile_query_head)
    optimizers = build_optimizers(model, args)
    parameters = parameter_report(model, optimizers)
    atomic_json(output / 'parameters.json', parameters)
    ui.configure(output=output, experiment=output.name, device=args.device,
                 parameters=parameters['total_parameters'], scene_width=config.dimension,
                 trace_width=config.trace_dimension,
                 dashboard=(f'http://127.0.0.1:{args.dashboard_port}'
                            if args.trackio and args.live_dashboard else ''))
    total_steps = (sum(len(epoch_plan(number)) for number in range(args.epochs))
                   if args.lr_schedule != 'constant' else 0)
    schedulers = build_schedulers(optimizers, args, total_steps)
    report: dict[str, Any] = dict(architecture='scene-trace-v6', fingerprint=inputs.fingerprint,
                                config=config.to_dict(), precision=args.precision,
                                compile_query_head=args.compile_query_head, epochs=[], train_runs=len(inputs.train),
                                trace_backbone=config.trace_metadata(), parameters=parameters,
                                limitations=[
                                    'Native execution continuity is not source-state equivalence',
                                    'Training imitation loss does not establish win rate',
                                    'Terminal probabilities describe demonstration outcomes, '
                                    'not future autonomous-policy values'])
    epoch, position, total, count, updates, global_updates = 0, 0, 0.0, 0, 0, 0
    value_total, value_count, value_positions = 0.0, 0, 0
    validation: dict[str, Any] | None = None
    if inputs.validation:
        report['validation_runs'] = len(inputs.validation)
    skipped_updates, epoch_seconds = 0, 0.0
    phase = 'training'
    games: dict[str, Any] | None = None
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
        validation = resume.get('validation')
        global_updates = resume['global_updates']
        skipped_updates = resume['skipped_updates']
        epoch_seconds = resume['epoch_seconds']
        phase, games = resume['phase'], resume['games']
        report = resume['report']
        torch.set_rng_state(resume['rng'])
        random.setstate(resume['python_rng'])
        if args.device == 'mps':
            torch.mps.set_rng_state(resume['device_rng'])
        elif args.device == 'cuda':
            torch.cuda.set_rng_state_all(resume['device_rng'])

    def save() -> None:
        _atomic_checkpoint(checkpoint, dict(version='scene-trace-training-v6', signature=signature,
            fingerprint=inputs.fingerprint, model=model.state_dict(),
            optimizers=[o.state_dict() for o in optimizers], schedulers=[s.state_dict() for s in schedulers],
            epoch=epoch, position=position, total=total, count=count, updates=updates,
            value_total=value_total, value_count=value_count, value_positions=value_positions,
            **({'validation': validation} if inputs.validation else {}),
            global_updates=global_updates, skipped_updates=skipped_updates, phase=phase,
            epoch_seconds=epoch_seconds, games=games, report=report,
            rng=torch.get_rng_state(), python_rng=random.getstate(),
            device_rng=(torch.mps.get_rng_state() if args.device == 'mps'
                else torch.cuda.get_rng_state_all() if args.device == 'cuda' else None)))
        ui.summary({'最近完整检查点': checkpoint, '已保存更新步': global_updates})

    tracking = TrackingRun(output, enabled=args.trackio, project=args.trackio_project,
                           name=output.name, directory=args.trackio_directory,
                           config={'configuration': resolved_config(args), 'parameters': parameters},
                           resume=bool(args.resume), warning=ui.log)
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
            if phase == 'training':
                boundaries = [0]
                for group in plan:
                    boundaries.append(boundaries[-1] + sum(len(batch) for batch in group))
                if position not in boundaries:
                    raise ValueError('checkpoint position is not an optimizer-update boundary')
                ui.stage(f'训练 · epoch {epoch + 1}/{args.epochs}', len(inputs.train), position)
                for selected in plan[boundaries.index(position):]:
                    ui.defer_interrupt = True
                    started = time.perf_counter()
                    # Only this bounded optimizer update is held in CPU memory;
                    # encoding and GPU graph lifetime remain per microbatch.
                    batches = tuple([inputs.trajectories[i] for i in batch] for batch in selected)
                    details = (update(model, optimizers, batches)
                               if args.value_loss_weight == 1 and args.precision == 'fp32' else
                               update(model, optimizers, batches,
                                      value_loss_weight=args.value_loss_weight,
                                      precision=args.precision))
                    del batches
                    elapsed = time.perf_counter()-started
                    epoch_seconds += elapsed
                    total += details['loss_sum']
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
                               'train/effective_actions': float(details['effective_actions']),
                               'train/value_trajectories': float(details['value_count']),
                               'train/value_positions': float(details['value_position_count']),
                               'train/grad_norm': float(details['grad_norm']),
                               'train/effective_actions_per_second': details['effective_actions']/max(elapsed, 1e-9),
                               'train/update_seconds': elapsed, 'train/epoch': float(epoch+1),
                               'train/skipped_updates': float(skipped_updates), **_resources(args.device)}
                    metrics['train/microbatches'] = float(len(selected))
                    metrics['train/trajectories'] = float(sum(len(batch) for batch in selected))
                    if dynamic_batches:
                        tokens = sum(lengths[i] for batch in selected for i in batch)
                        padded = sum(len(batch) * max(lengths[i] for i in batch)
                                     for batch in selected)
                        metrics.update({'train/trace_tokens': float(tokens),
                                        'train/padded_trace_tokens': float(padded),
                                        'train/padding_fraction': 1 - tokens / padded})
                    for optimizer in optimizers:
                        metrics[f'optimizer/{type(optimizer).__name__}/lr'] = optimizer.param_groups[0]['lr']
                    if details['updated']:
                        tracking.log(metrics, step=global_updates)
                        if writer is not None:
                            for key, value in metrics.items():
                                writer.add_scalar(key, value, global_updates)
                    ui.summary({'更新步': global_updates, '训练损失': f'{details["loss"]:.5f}',
                                '动作 CE': f'{details["action_loss"]:.5f}',
                                '价值 BCE': f'{details["value_loss"]:.5f}',
                                '有效动作/秒': f'{metrics["train/effective_actions_per_second"]:.2f}',
                                '更新耗时/秒': f'{elapsed:.2f}',
                                '进程峰值 GiB': f'{metrics["resources/process_peak_rss_bytes"]/2**30:.2f}',
                                **({'MPS 当前分配 GiB': f'{metrics["resources/mps_allocated_bytes"]/2**30:.2f}'}
                                   if args.device == 'mps' else {})})
                    ui.update(completed=position)
                    if ui.stop_requested or (args.checkpoint_every_steps and
                                              global_updates % args.checkpoint_every_steps == 0):
                        save()
                    if ui.stop_requested:
                        outcome = 'interrupted'
                        ui.stage('已保存并停止')
                        return 130
                    ui.defer_interrupt = False
                phase = 'games'
                save()  # Game evaluation always begins from an intact training checkpoint.
            if phase == 'games':
                if inputs.validation:
                    ui.stage(f'独立来源验证 · epoch {epoch + 1}', len(inputs.validation))
                    validation = evaluate(model, (inputs.trajectories[i] for i in inputs.validation),
                                          value_loss_weight=args.value_loss_weight,
                                          precision=args.precision)
                    validation_summary: dict[str, object] = {
                        '验证动作 CE': f'{validation["action_loss"]:.5f}'}
                    if validation['value_count']:
                        value_metrics = validation['value_metrics']
                        validation_summary.update({
                            '验证价值 BCE': f'{validation["value_loss"]:.5f}',
                            'Scene 胜率均值': f'{value_metrics["scene_probability_mean"]:.5f}',
                            'Action 胜率均值': f'{value_metrics["action_probability_mean"]:.5f}',
                            'Scene 四输出分歧（方差）':
                                f'{value_metrics["scene_probability_variance"]:.6f}',
                            'Action 四输出分歧（方差）':
                                f'{value_metrics["action_probability_variance"]:.6f}',
                        })
                    else:
                        validation_summary['验证价值'] = '无价值标签'
                    ui.summary(validation_summary)
                    tracking.log({**{f'validation/{key}': value for key, value in validation.items()
                                     if isinstance(value, (int, float))},
                                  **{f'validation/value/{key}': value for key, value in
                                     validation['value_metrics'].items()}}, step=global_updates)
                if args.eval_enabled and (epoch+1) % args.eval_every_epochs == 0:
                    started = time.perf_counter()
                    games = run_games(args, model, ui, epoch=epoch+1, engine_identity=engine_identity)
                    epoch_seconds += time.perf_counter()-started
                    tracking.log({f'evaluation/{games["suite"][:12]}/{key}': value
                                  for key, value in games['metrics'].items()},
                                 step=global_updates)
                phase = 'finalize'
                save()
            if phase != 'finalize':
                raise ValueError('invalid training checkpoint phase')
            report['epochs'].append(dict(epoch=epoch+1,
                loss=total/max(count, 1) + args.value_loss_weight*value_total/max(value_count, 1),
                action_loss=total/max(count, 1), value_loss=value_total/max(value_count, 1),
                value_count=value_count, value_position_count=value_positions,
                **({'validation': validation} if inputs.validation else {}),
                effective_actions=count, optimizer_updates=updates, global_updates=global_updates,
                autonomous_evaluation=games, seconds=epoch_seconds,
                **_resources(args.device)))
            epoch += 1
            position, total, count, updates, epoch_seconds = 0, 0.0, 0, 0, 0.0
            value_total, value_count, value_positions, validation = 0.0, 0, 0, None
            phase, games = 'training', None
            save()
            if args.checkpoint_every_epoch:
                _atomic_checkpoint(output / 'checkpoints' / f'trace-epoch-{epoch:04d}.pt',
                                   torch.load(checkpoint, weights_only=True, map_location='cpu'))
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
    from training.model_setup import model_config

    checkpoint = args.checkpoint or args.output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state.get('version') != 'scene-trace-training-v6' or state['fingerprint'] != inputs.fingerprint:
        raise ValueError('incompatible checkpoint or changed evaluation source binding')
    config = model_config(args, inputs.vocabulary)
    saved_config = dict(state['report']['config'])
    if saved_config.get('trace_backend', 'sdpa') == 'sdpa':
        # Original v6 SDPA configurations predate the optional recurrent backend.
        for name, default in (('trace_backend', 'sdpa'), ('gdn2_heads', 8),
                              ('gdn2_key_dimension', 32), ('gdn2_value_dimension', 32),
                              ('gdn2_chunk_size', 32)):
            saved_config.setdefault(name, default)
    if (config.to_dict() != saved_config
            or state['signature']['schema'] != schema_fingerprint()
            or state['signature']['trace_backbone'] != config.trace_metadata()):
        raise ValueError('evaluation model configuration differs from checkpoint')
    torch.set_num_threads(args.threads)
    model = SceneTracePolicy(config).to(args.device)
    model.set_activation_checkpointing(args.activation_checkpointing)
    model.set_query_compilation(args.compile_query_head)
    model.load_state_dict(state['model'])
    ui.configure(output=args.output, experiment=args.output.name, device=args.device,
                 scene_width=config.dimension, trace_width=config.trace_dimension)
    # A checkpoint saved before epoch-finalization still belongs to the current epoch.
    epoch = state['epoch'] + int(state['phase'] != 'training' or state['position'] > 0)
    games = run_games(args, model, ui, epoch=epoch, engine_identity=prepare_engine(args))
    tracking = TrackingRun(args.output, enabled=args.trackio, project=args.trackio_project,
                           directory=args.trackio_directory, resume=True, warning=ui.log)
    tracking.log({f'evaluation/{games["suite"][:12]}/{key}': value
                  for key, value in games['metrics'].items()},
                 step=state['global_updates'])
    tracking.finish('completed')
    ui.stage('自主游玩评估完成')
    return 0
