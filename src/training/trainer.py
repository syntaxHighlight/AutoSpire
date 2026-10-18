"""Full-trajectory imitation updates, evaluation and resumable checkpoints."""

import argparse
import json
import random
import resource
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from encoding.scene_input import SceneInputAdapter
from monitoring.terminal import TrainingUI
from policy.contracts import schema_fingerprint
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from policy.trace_backbone import trace_backbone_config
from training.data.dataset import TraceDataset
from training.optimizers import build_optimizers, build_schedulers


def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
           microbatches: Iterable[list[tuple[TraceStep, ...]]]) -> dict[str, float | int]:
    """Accumulate unnormalised sums, then normalise once by complete actions."""
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    total, count = 0.0, 0
    for batch in microbatches:
        result = model.supervise(model.encode(batch))
        if result.action_count:
            numerator = float(result.loss_sum.detach())
            torch.autograd.backward(result.loss_sum)
            # Some MPS command-buffer failures only log an error and corrupt
            # outputs. A backward pass must never modify its input loss.
            if float(result.loss_sum.detach()) != numerator:
                raise RuntimeError('loss changed during backward; device computation failed')
            total += numerator
            count += result.action_count
        # Release the completed microbatch before advancing a lazy loader.
        del result, batch
    if not count:
        return dict(loss=0.0, loss_sum=0.0, effective_actions=0, updated=0, grad_norm=0.0)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(count)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    for optimizer in optimizers:
        optimizer.step()
    return dict(loss=total/count, loss_sum=total, effective_actions=count,
                updated=1, grad_norm=float(norm))


@torch.no_grad()
def evaluate(model: SceneTracePolicy, trajectories: Iterable[tuple[TraceStep, ...]], *,
             use_cache: bool = True) -> dict[str, Any]:
    model.eval()
    by_scene: dict[str, dict[str, float | int]] = defaultdict(
        lambda: dict(actions=0, correct=0, choices=0, correct_choices=0, loss_sum=0.0,
                     effective_actions=0))
    total, count = 0.0, 0
    for trajectory in trajectories:
        memory = model.encode([trajectory])
        result = model.supervise(memory)
        count += result.action_count
        # Encoding already adapted each observation; reuse its scene metadata.
        # The fallback preserves manually constructed legacy TraceMemory values.
        kinds = (tuple(memory.scene_types[i] for i in memory.scene_indices[0])
                 if memory.scene_types is not None else
                 tuple(SceneInputAdapter().encode(step.observation).scene_type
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
            logits = result.scores.logits.index_select(0, indices)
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
    return dict(loss=total/max(count, 1), effective_actions=count, by_scene=dict(by_scene))


def _atomic_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    config = SceneTraceConfig(inputs.vocabulary, args.dimension, args.heads, args.scene_layers,
                              args.trace_layers, args.summary_tokens, args.max_entities,
                              args.max_action_tokens, args.max_trace_tokens,
                              scene_loops=args.scene_loops, trace_loops=args.trace_loops)
    signature = {k: v for k, v in vars(args).items() if k in (
        'architecture', 'dimension', 'heads', 'scene_layers', 'trace_layers', 'summary_tokens',
        'max_entities', 'max_action_tokens', 'max_trace_tokens', 'optimizer', 'lr', 'muon_lr',
        'muon_momentum', 'muon_adjust_lr_fn', 'weight_decay', 'batch_size', 'accumulation_steps',
        'seed', 'split_seed', 'validation_fraction', 'lr_schedule', 'warmup_ratio', 'min_lr_ratio',
        'device', 'scene_loops', 'trace_loops',
    )}
    signature['trace_backbone'] = trace_backbone_config()
    signature['schema'] = schema_fingerprint()
    if args.lr_schedule != 'constant':
        signature['epochs'] = args.epochs
    output: Path = args.output
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    resume = None
    if args.resume:
        resume = torch.load(checkpoint if args.resume == 'latest' else Path(args.resume),
                            weights_only=True, map_location='cpu')
        if (resume['signature'] != signature or resume['fingerprint'] != inputs.fingerprint
                or resume['version'] != 'scene-trace-training-v4'):
            raise ValueError('incompatible trace training checkpoint or changed data')
        if args.epochs < resume['epoch']:
            raise ValueError('epochs is smaller than completed checkpoint epochs')
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'bootstrap-metrics.json')):
        raise ValueError('output already contains training artifacts')
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(exist_ok=True)
    (output / 'resolved-config.json').write_text(json.dumps(signature, indent=2) + '\n')
    model = SceneTracePolicy(config).to(args.device)
    optimizers = build_optimizers(model, args)
    updates_per_epoch = (len(inputs.train) + args.batch_size*args.accumulation_steps-1) // (
        args.batch_size*args.accumulation_steps)
    schedulers = build_schedulers(optimizers, args, updates_per_epoch*args.epochs)
    report: dict[str, Any] = dict(architecture='scene-trace-v4', fingerprint=inputs.fingerprint,
                                config=config.to_dict(), epochs=[], train_runs=len(inputs.train),
                                trace_backbone=trace_backbone_config(),
                                validation_runs=len(inputs.validation), limitations=[
                                    'Native execution continuity is not source-state equivalence',
                                    'Offline imitation accuracy does not establish win rate'])
    epoch, position, total, count, updates = 0, 0, 0.0, 0, 0
    if resume:
        model.load_state_dict(resume['model'])
        for optimizer, state in zip(optimizers, resume['optimizers'], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, resume['schedulers'], strict=True):
            scheduler.load_state_dict(state)
        epoch, position = resume['epoch'], resume['position']
        total, count, updates = resume['total'], resume['count'], resume['updates']
        report = resume['report']
        torch.set_rng_state(resume['rng'])
        if args.device == 'mps':
            torch.mps.set_rng_state(resume['device_rng'])
        elif args.device == 'cuda':
            torch.cuda.set_rng_state_all(resume['device_rng'])

    def save() -> None:
        _atomic_checkpoint(checkpoint, dict(version='scene-trace-training-v4', signature=signature,
            fingerprint=inputs.fingerprint, model=model.state_dict(),
            optimizers=[o.state_dict() for o in optimizers], schedulers=[s.state_dict() for s in schedulers],
            epoch=epoch, position=position, total=total, count=count, updates=updates, report=report,
            rng=torch.get_rng_state(), device_rng=(torch.mps.get_rng_state() if args.device == 'mps'
                else torch.cuda.get_rng_state_all() if args.device == 'cuda' else None)))

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / 'tensorboard'))
    try:
        while epoch < args.epochs:
            started = time.perf_counter()
            model.train()
            order = list(inputs.train)
            random.Random(args.seed + epoch).shuffle(order)
            ui.stage(f'Scene/Trace {epoch + 1}/{args.epochs}', len(order), position)
            while position < len(order):
                ui.defer_interrupt = True
                selected = order[position:position+args.batch_size*args.accumulation_steps]
                batches = ([inputs.trajectories[i] for i in selected[start:start+args.batch_size]]
                           for start in range(0, len(selected), args.batch_size))
                details = update(model, optimizers, batches)
                total += details['loss_sum']
                count += int(details['effective_actions'])
                updates += int(details['updated'])
                position += len(selected)
                if details['updated']:
                    for scheduler in schedulers:
                        scheduler.step()
                if writer is not None:
                    writer.add_scalar('train/action_ce', details['loss'], epoch*updates_per_epoch+updates)
                ui.update(completed=position)
                if ui.stop_requested or (args.checkpoint_every_steps and updates % args.checkpoint_every_steps == 0):
                    save()
                if ui.stop_requested:
                    return 130
                ui.defer_interrupt = False
            validation = evaluate(model, (inputs.trajectories[i] for i in inputs.validation))
            report['epochs'].append(dict(epoch=epoch+1, loss=total/max(count, 1),
                effective_actions=count, optimizer_updates=updates, validation=validation,
                seconds=time.perf_counter()-started,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mps_driver_allocated_bytes=(torch.mps.driver_allocated_memory() if args.device == 'mps' else None)))
            epoch += 1
            position, total, count, updates = 0, 0.0, 0, 0
            if args.checkpoint_every_epoch:
                save()
            (output / 'bootstrap-metrics.json').write_text(json.dumps(report, indent=2)+'\n')
        model.save_pretrained(output / 'model')
        ui.stage('Scene/Trace 训练完成')
        return 0
    finally:
        ui.defer_interrupt = False
        if writer is not None:
            writer.close()
