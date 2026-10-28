"""Full-trajectory imitation updates, evaluation and resumable checkpoints."""

import argparse
import random
import time
from pathlib import Path
from typing import Any, TypedDict

import torch

from monitoring.terminal import TrainingUI
from policy.scene_trace import SceneTracePolicy
from training.batching import plan_epoch, trajectory_length
from training.checkpoints import (
    atomic_save_checkpoint,
    save_epoch_snapshot,
    save_evaluation_snapshot,
)
from training.data.dataset import TraceDataset
from training.data.loading import load_microbatches
from training.evaluation_workflow import (
    DevelopmentResult,
    publish_development,
    run_checkpoint_evaluation,
    run_game_evaluation,
)
from training.imitation_checkpoint import (
    _CHECKPOINT_VERSION as _CHECKPOINT_VERSION,
)
from training.imitation_checkpoint import (
    _model_configuration as _model_configuration,
)
from training.imitation_checkpoint import (
    _training_signature as _training_signature,
)
from training.imitation_checkpoint import (
    encode_checkpoint,
    evaluation_position,
    load_evaluation,
    load_training,
    restore_training,
    training_signature,
)
from training.imitation_learning import evaluate as evaluate
from training.imitation_learning import update as update
from training.imitation_metrics import development_result, update_metrics
from training.monitoring import log_monitoring_guide, log_training_metrics
from training.optimizers import build_optimizers, build_schedulers
from training.resources import resource_metrics as _resources
from training.resources import resource_summary as _resource_summary
from training.run_session import RunSession

_COLLAPSE_EVERY_UPDATES = 20


class _CollapseOptions(TypedDict, total=False):
    track_collapse: bool


def sample_action_head_collapse(successful_updates: int) -> bool:
    """Sample the next successful update; retries keep the same learning clock."""
    return (successful_updates + 1) % _COLLAPSE_EVERY_UPDATES == 0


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


def _atomic_checkpoint(path: Path, state: dict[str, Any]) -> None:
    atomic_save_checkpoint(path, state)


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    from monitoring.tracking import atomic_json, dashboard_url
    from training.config import effective_compile_targets, resolved_config
    from training.game_evaluation import prepare_engine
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
    signature = training_signature(args, inputs, config, value_loss_kind)
    output: Path = args.output
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    resume = load_training(args, inputs, config, signature)
    dynamic_batches = bool(args.bucket_size or args.batch_tokens or args.accumulation_tokens)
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
    report: dict[str, Any] = dict(architecture='scene-trace-v16', fingerprint=inputs.fingerprint,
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
    progress = restore_training(resume, model, optimizers, schedulers, device=args.device)
    if resume:
        report = resume['report']
    # Report the current effective options after restoring a checkpoint report.
    report['compile_targets'] = compile_targets
    report['compile_query_head'] = 'query_head' in compile_targets
    report['scene_attention'] = args.scene_attention
    report['return_objective'] = signature['return_objective']
    report['value_loss_kind'] = value_loss_kind

    def save() -> None:
        _atomic_checkpoint(checkpoint, encode_checkpoint(
            model=model, optimizers=optimizers, schedulers=schedulers, signature=signature,
            fingerprint=inputs.fingerprint, progress=progress, report=report, device=args.device))
        ui.summary({'最近完整检查点': checkpoint, '已保存更新步': progress.global_updates})

    def run_round(round_index: int) -> None:
        progress.phase = 'games'
        progress.evaluation_round = round_index
        save()
        save_evaluation_snapshot(checkpoint, epoch=progress.epoch+1, round_index=round_index,
                                 global_step=progress.global_updates)
        started = time.perf_counter()
        progress.games = run_game_evaluation(
            args, model, ui, session, epoch=progress.epoch+1, round_index=round_index,
            global_step=progress.global_updates, engine_identity=engine_identity)
        progress.epoch_seconds += time.perf_counter()-started
        progress.evaluation_rounds.append(dict(progress.games, position=progress.position))
        progress.evaluation_round = None
        progress.phase = 'finalize' if progress.position == len(inputs.train) else 'training'
        save()

    with RunSession(
        args, ui, output=output,
        config={'configuration': resolved_config(args), 'parameters': parameters},
        guide=log_monitoring_guide,
    ) as session:
        try:
            if resume is None:
                save()
            while progress.epoch < args.epochs:
                model.train()
                plan = epoch_plan(progress.epoch)
                boundaries = [0]
                for group in plan:
                    boundaries.append(boundaries[-1] + sum(len(batch) for batch in group))
                scheduled = ({boundaries[boundary]: index for index, boundary in enumerate(
                    evaluation_boundaries(len(plan), args.eval_rounds_per_epoch), 1)}
                    if args.eval_enabled and (progress.epoch+1) % args.eval_every_epochs == 0 else {})

                def pending_round() -> int | None:
                    if any(result['position'] == progress.position for result in progress.evaluation_rounds):
                        return None
                    if not args.eval_enabled or (progress.epoch+1) % args.eval_every_epochs:
                        return None
                    if progress.phase == 'games' and progress.evaluation_round is not None:
                        return progress.evaluation_round
                    index = scheduled.get(progress.position)
                    previous = max((int(result['round']) for result in progress.evaluation_rounds), default=0)
                    return max(index, previous + 1) if index is not None else None

                # Mid-epoch checkpoints can precede or interrupt an evaluation. Complete
                # that boundary before consuming another training microbatch on resume.
                if progress.position < len(inputs.train) and progress.phase in ('training', 'games'):
                    round_index = pending_round()
                    if round_index is not None:
                        run_round(round_index)
                    progress.phase = 'training'
                if progress.phase == 'training':
                    if progress.position not in boundaries:
                        raise ValueError('checkpoint position is not an optimizer-update boundary')
                    ui.stage(f'训练 · epoch {progress.epoch + 1}/{args.epochs}', len(inputs.train), progress.position)
                    remaining = plan[boundaries.index(progress.position):]
                    microbatches = tuple(batch for group in remaining for batch in group)
                    with load_microbatches(
                        inputs.trajectories, microbatches, workers=args.data_workers,
                        prefetch_factor=args.prefetch_factor, seed=args.seed + progress.epoch,
                        data_jit=args.data_jit, backend=args.data_backend,
                    ) as microbatch_stream:
                        for selected in remaining:
                            ui.defer_interrupt = True
                            started = time.perf_counter()
                            # Hold this update and only the configured microbatch prefetch;
                            # encoding and GPU graph lifetime remain per microbatch.
                            batches = tuple(next(microbatch_stream) for _ in selected)
                            strength = advantage_strength(
                                args, epoch=progress.epoch, update_index=boundaries.index(progress.position),
                                update_count=len(plan))
                            collapse_options: _CollapseOptions = (
                                {'track_collapse': True}
                                if sample_action_head_collapse(progress.global_updates) else {})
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
                            progress.epoch_seconds += elapsed
                            progress.total += details['loss_sum']
                            progress.weighted_total += details.get('weighted_loss_sum', details['loss_sum'])
                            progress.weight_sum += details.get('action_weight_sum', details['effective_actions'])
                            progress.count += int(details['effective_actions'])
                            progress.value_total += details['value_loss_sum']
                            progress.value_count += int(details['value_count'])
                            progress.value_positions += int(details['value_position_count'])
                            progress.updates += int(details['updated'])
                            progress.global_updates += int(details['updated'])
                            progress.skipped_updates += int(not details['updated'])
                            progress.position += sum(len(batch) for batch in selected)
                            if details['updated']:
                                for scheduler in schedulers:
                                    scheduler.step()
                            metrics = update_metrics(
                                details, args, elapsed=elapsed, strength=strength,
                                epoch=progress.epoch, skipped_updates=progress.skipped_updates,
                                selected=selected, lengths=lengths, optimizers=optimizers)
                            log_training_metrics(session.tracking, metrics, step=progress.global_updates,
                                                 updated=bool(details['updated']))
                            if details['updated']:
                                session.write_scalars(metrics, progress.global_updates)
                            ui.summary({'更新步': progress.global_updates, '训练损失': f'{details["loss"]:.5f}',
                                        '动作 CE': f'{details["action_loss"]:.5f}',
                                        '价值损失': f'{details["value_loss"]:.5f}',
                                        '有效动作/秒': f'{metrics["train/effective_actions_per_second"]:.2f}',
                                        '更新耗时/秒': f'{elapsed:.2f}',
                                        **_resource_summary(metrics)})
                            ui.summary({label: (f'{details[name]:.1%}' if name in details
                                                else '无非强制选择') for name, label in (
                                ('teacher_forced_choice_accuracy', '教师强制选择准确率'),
                                ('teacher_forced_action_accuracy', '教师强制完整动作准确率'))})
                            ui.update(completed=progress.position)
                            if ui.stop_requested or (args.checkpoint_every_steps and
                                                      progress.global_updates % args.checkpoint_every_steps == 0):
                                save()
                            if ui.stop_requested:
                                session.outcome = 'interrupted'
                                ui.stage('已保存并停止')
                                return 130
                            ui.defer_interrupt = False
                            round_index = pending_round()
                            if round_index is not None and progress.position < len(inputs.train):
                                run_round(round_index)
                                ui.stage(f'训练 · epoch {progress.epoch + 1}/{args.epochs}',
                                         len(inputs.train), progress.position)
                    progress.phase = 'games'
                    save()  # Game evaluation always begins from an intact training checkpoint.
                if progress.phase == 'games':
                    round_index = pending_round()
                    if round_index is not None:
                        run_round(round_index)
                    progress.phase = 'finalize'
                    save()
                if progress.phase != 'finalize':
                    raise ValueError('invalid training checkpoint phase')
                held_out = None
                if inputs.validation:
                    ui.stage(f'验证 · epoch {progress.epoch + 1}/{args.epochs}', len(inputs.validation))
                    validation_started = time.perf_counter()
                    held_out = evaluate(model, (inputs.trajectories[index] for index in inputs.validation),
                                        value_loss_weight=args.value_loss_weight,
                                        value_loss_kind=value_loss_kind, precision=args.precision)
                    progress.epoch_seconds += time.perf_counter() - validation_started
                    publish_development(
                        session, development_result(held_out), step=progress.global_updates,
                        epoch=progress.epoch+1,
                        identity=f'epoch-{progress.epoch+1:04d}-step-{progress.global_updates:08d}',
                        output=output)
                    ui.summary({'验证动作 CE': f'{held_out["action_loss"]:.5f}',
                                '验证价值损失': f'{held_out["value_loss"]:.5f}'})
                report['epochs'].append(dict(epoch=progress.epoch+1,
                    loss=progress.weighted_total/max(progress.weight_sum, 1e-12)
                         + args.value_loss_weight*progress.value_total/max(progress.value_count, 1),
                    weighted_policy_loss=progress.weighted_total/max(progress.weight_sum, 1e-12),
                    action_weight_sum=progress.weight_sum,
                    action_loss=progress.total/max(progress.count, 1), value_loss=progress.value_total/max(progress.value_count, 1),
                    value_count=progress.value_count, value_position_count=progress.value_positions,
                    effective_actions=progress.count, optimizer_updates=progress.updates, global_updates=progress.global_updates,
                    autonomous_evaluation=progress.games, autonomous_evaluations=progress.evaluation_rounds,
                    seconds=progress.epoch_seconds,
                    **_resources(args.device),
                    **({'validation': held_out} if held_out is not None else {})))
                progress.epoch += 1
                progress.position, progress.total, progress.count, progress.updates, progress.epoch_seconds = 0, 0.0, 0, 0, 0.0
                progress.value_total, progress.value_count, progress.value_positions = 0.0, 0, 0
                progress.weighted_total, progress.weight_sum = 0.0, 0.0
                progress.phase, progress.games = 'training', None
                progress.evaluation_rounds = []
                progress.evaluation_round = None
                save()
                if args.checkpoint_every_epoch:
                    save_epoch_snapshot(checkpoint, progress.epoch, keep_last=args.checkpoint_keep_last)
                atomic_json(output / 'bootstrap-metrics.json', report)
            # A crash may have saved the completed epoch before its JSON report.
            # Reconcile it even when a completed resume has no further epochs to run.
            atomic_json(output / 'bootstrap-metrics.json', report)
            model.save_pretrained(output / 'model')
            session.outcome = 'completed'
            ui.stage('Scene/Trace 训练完成')
            return 0
        except KeyboardInterrupt:
            session.outcome = 'interrupted'
            ui.stage('已中断；从最近完整检查点恢复')
            raise
        except Exception as error:
            ui.stage('运行失败；完整检查点已保留')
            ui.log(f'{type(error).__name__}: {error}')
            raise


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI) -> int:
    from training.model_setup import configure_model_runtime, model_config

    checkpoint = args.checkpoint or args.output / 'checkpoints' / 'trace-latest.pt'
    config = model_config(args, inputs.vocabulary)
    state = load_evaluation(args, inputs, config, checkpoint)
    torch.set_num_threads(args.threads)
    model = SceneTracePolicy(config).to(args.device)
    configure_model_runtime(model, args)
    model.load_state_dict(state['model'])
    epoch, round_index = evaluation_position(state)

    def development() -> DevelopmentResult:
        held_out = evaluate(model, (inputs.trajectories[index] for index in inputs.validation),
                            value_loss_weight=args.value_loss_weight,
                            value_loss_kind=args.value_loss_kind, precision=args.precision)
        return development_result(held_out)

    return run_checkpoint_evaluation(
        args, ui, policy=model, checkpoint=checkpoint, global_step=state['global_updates'],
        epoch=epoch, round_index=round_index,
        development=development if inputs.validation else None,
        development_binding=dict(dataset=inputs.fingerprint, validation=inputs.validation))
