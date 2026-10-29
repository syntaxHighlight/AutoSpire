"""Coordinate identity-bound BC -> MC -> joint Flow/IQL training stages.

Learning and checkpoint state have dedicated modules; this entry point binds the
data and coordinates stage execution, runtime protection, reporting, and export.
"""

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

from monitoring.terminal import TrainingUI
from monitoring.tracking import atomic_json
from policy.flow_iql import Q_MODULE_PATHS as Q_MODULE_PATHS
from policy.flow_iql import FlowIQLModel
from policy.host_preparation import HostBatchPreparer, HostPreparationConfig
from policy.iql import QTargetEMA
from training.batching import plan_epoch
from training.checkpoints import save_epoch_snapshot
from training.config import resolved_config
from training.data.dataset import TraceDataset
from training.data.host_batch import HostTrainingBatch, prepare_host_batch
from training.data.loading import load_microbatches
from training.evaluation_workflow import publish_development, run_game_evaluation
from training.flow_iql_checkpoint import (
    CHECKPOINT_NAME,
    STAGES,
    WORKFLOW_VERSION,
    Progress,
    _signature,
    load_checkpoint,
    restore_training_state,
    save_training_state,
    validate_resume,
)
from training.flow_iql_data import bind_data, dry_run, preflight
from training.flow_iql_learning import (
    BoundData,
    make_target,
    update,
)
from training.flow_iql_validation import development_result, evaluate, evaluate_checkpoint
from training.memory_guard import MemoryGuard, MemoryLimitExceeded
from training.memory_protection import MemoryProtection
from training.memory_restart import MEMORY_RESTART_EXIT, write_retry_record
from training.model_setup import configure_model_runtime, model_config, parameter_report
from training.monitoring import compilation_metrics, log_flow_monitoring_guide
from training.optimizers import build_optimizers, build_schedulers, optimizer_groups
from training.resources import resource_metrics
from training.run_session import RunSession
from training.runtime import initialize_runtime

# Keep the workflow's original public imports while implementation lives in its
# learning and checkpoint modules.
__all__ = [
    'BoundData', 'FlowIQLModel', 'Progress', 'Q_MODULE_PATHS', 'STAGES', 'WORKFLOW_VERSION',
    'bind_data', 'dry_run', 'evaluate', 'evaluate_checkpoint', 'make_target', 'preflight',
    'train', 'update',
]


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
          run_hashes: Sequence[str] | None = None, stop_after_updates: int | None = None,
          memory_guard: MemoryGuard | None = None) -> int:
    """Run one identity-bound workflow; optional bounded stops save update boundaries."""
    if stop_after_updates is not None and stop_after_updates < 1:
        raise ValueError('bounded update limit must be positive')
    if not Path(args.transition_sidecar).exists() and not args.dry_run:
        from training.data.transition_export import export_prepared_transitions

        label = '导出并认证原生转移 sidecar · 轨迹'
        ui.stage(label)

        def transition_progress(completed: int, total: int) -> None:
            if completed == 0:
                ui.stage(label, total)
            else:
                ui.update(completed=completed)

        export_prepared_transitions(args.dataset, Path(args.transition_sidecar),
                                    on_progress=transition_progress)
    data = bind_data(args, inputs, run_hashes=run_hashes)
    summary = preflight(args, inputs, data)
    if args.dry_run:
        ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    cohort = inputs.train
    if args.smoke and args.mc_epochs:
        closed = next(index for index in cohort if data.certificates[index].mc_returns is not None)
        cohort = tuple(dict.fromkeys((closed, *cohort)))[:2]
    epochs = (1, min(args.mc_epochs, 1), 1) if args.smoke else (args.bc_epochs, args.mc_epochs, args.joint_epochs)
    output = args.output / 'smoke' if args.smoke else args.output
    checkpoint = output / 'checkpoints' / CHECKPOINT_NAME
    signature = _signature(args, inputs, data, cohort)
    state: dict[str, object] | None = None
    if args.resume:
        state = load_checkpoint(checkpoint if args.resume == 'latest' else Path(args.resume))
        validate_resume(state, signature, output)
        if state.get('phase') == 'complete':
            ui.log('Flow/IQL workflow already complete; use --evaluate for a separate game evaluation')
            return 0
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'flow-iql-report.json')):
        raise ValueError('output already contains training artifacts; choose resume or a new output')
    runtime = initialize_runtime(args)
    random.seed(args.seed)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)

    def epoch_plan(stage_index: int, epoch: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
        indices = tuple(index for index in cohort if stage_index != 1
                        or data.certificates[index].mc_returns is not None)
        plan = plan_epoch(indices, data.lengths, seed=args.seed + stage_index * 10000 + epoch,
                          batch_size=args.batch_size, bucket_size=args.bucket_size,
                          batch_tokens=args.batch_tokens, accumulation_steps=args.accumulation_steps,
                          accumulation_tokens=args.accumulation_tokens)
        return plan[:1] if args.smoke else plan

    total_steps = sum(len(epoch_plan(stage_index, epoch)) for stage_index in range(3)
                      for epoch in range(epochs[stage_index]))
    optimizers = build_optimizers(model, args, output_heads=model.optimizer_output_heads(),
                                  total_steps=total_steps)
    schedulers = build_schedulers(optimizers, args, total_steps)
    progress = Progress()
    ema: QTargetEMA[FlowIQLModel] | None = None
    if state is not None:
        progress, ema = restore_training_state(
            state, model, optimizers, schedulers, args=args)
        # Release the loaded CPU parameter/optimizer copy before running updates.
        state = None
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'run-config.json', resolved_config(args))
    atomic_json(output / 'preflight.json', summary)
    ui.configure(output=output, experiment=output.name, device=args.device,
                 parameters=parameter_report(model, optimizers)['total_parameters'])

    def save() -> None:
        save_training_state(checkpoint, signature, progress, model, optimizers, schedulers,
                            ema=ema)
        atomic_json(output / 'flow-iql-progress.json', dict(
            workflow=WORKFLOW_VERSION, stage=progress.stage, phase=progress.phase,
            epoch=progress.epoch, update_index=progress.update_index,
            global_updates=progress.global_updates, completed_stages=progress.completed_stages,
            latest_update=progress.history[-1] if progress.history else None))

    preparer = HostBatchPreparer(inputs.vocabulary, HostPreparationConfig(
        max_decisions=args.max_decisions, scene_batch_size=args.scene_batch_size,
        scene_entity_slots=args.scene_entity_slots))

    def prepare_batch(indices: list[int]) -> HostTrainingBatch:
        started = time.perf_counter()
        batch = prepare_host_batch(preparer, [inputs.trajectories[index] for index in indices],
                                   tuple(data.certificates[index] for index in indices))
        return HostTrainingBatch(batch.trajectory, batch.certificates,
                                 time.perf_counter() - started)

    with RunSession(
        args, ui, output=output,
        config={'configuration': resolved_config(args), 'preflight': summary, 'runtime': runtime},
        guide=log_flow_monitoring_guide,
    ) as session:
        tracking = session.tracking
        invocation_updates = 0
        update_in_progress = False
        protection = MemoryProtection(args, ui, output, guard=memory_guard)

        def check_memory(boundary: str) -> None:
            protection.check(progress.global_updates, boundary, tracking=tracking)

        try:
            if not checkpoint.exists():
                save()
            check_memory('startup')
            while progress.stage_index < 3:
                stage_index = progress.stage_index
                stage = progress.stage
                model.set_stage(stage)
                if epochs[stage_index]:
                    for optimizer in optimizers:
                        optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]  # Native MLX tree API.
                counts = parameter_report(model, optimizers, target=None if ema is None else ema.target)
                atomic_json(output / 'parameter-report.json', counts)
                ui.configure(parameters=counts['total_parameters'], trainable_parameters=counts['trainable_parameters'],
                             target_parameters=counts['target_parameters'])
                if progress.epoch > epochs[stage_index]:
                    raise ValueError('checkpoint epoch exceeds configured stage')
                while progress.epoch < epochs[stage_index]:
                    plan = epoch_plan(stage_index, progress.epoch)
                    if progress.update_index > len(plan):
                        raise ValueError('checkpoint update position exceeds epoch plan')
                    ui.stage(f'Flow/IQL · {stage} · epoch {progress.epoch + 1} · 更新',
                             len(plan), progress.update_index)
                    # Capture the resume position once; later commits mutate progress.
                    # Retain only this epoch's plan, with prefetch spanning its updates.
                    remaining = tuple(microbatch for selected in plan[progress.update_index:]
                                      for microbatch in selected)
                    with load_microbatches(
                        range(len(inputs.trajectories)), remaining, prepare=prepare_batch,
                        workers=args.data_workers, prefetch_factor=args.prefetch_factor,
                        data_jit=args.data_jit,
                    ) as loaded:
                        for update_index in range(progress.update_index, len(plan)):
                            check_memory('before_update')
                            selected = plan[update_index]
                            started = time.perf_counter()
                            batches = [next(loaded) for _ in selected]
                            waited = time.perf_counter() - started
                            ui.defer_interrupt = True
                            update_in_progress = True
                            compile_before = compilation_metrics(
                                model, target=None if ema is None else ema.target)
                            details = update(model, optimizers, batches, stage=stage, args=args,
                                             ema=ema)
                            progress.global_updates += 1
                            invocation_updates += 1
                            progress.update_index = update_index + 1
                            update_in_progress = False
                            details['seconds'] = time.perf_counter() - started
                            details['data_wait_seconds'] = waited
                            details['host_prepare_seconds'] = sum(batch.preparation_seconds for batch in batches)
                            del batches
                            progress.history.append(dict(stage=stage, epoch=progress.epoch,
                                                         update=progress.global_updates, **details))
                            training_metrics: dict[str, float] = {f'{stage}/{name}': value for name, value in details.items()
                                                if not name.startswith('denoising_endpoint_')
                                                or name.endswith('_accuracy')}
                            if stage == 'bc':
                                for name in ('q_sum', 'v_sum', 'q_count', 'v_count', 'q_loss', 'v_loss'):
                                    training_metrics.pop(f'{stage}/{name}', None)
                            for group in optimizer_groups(model, optimizers):
                                group_name, group_rate = group['name'], group['learning_rate']
                                if not isinstance(group_name, str) or not isinstance(group_rate, float):
                                    raise ValueError('invalid optimizer monitoring group')
                                training_metrics[f'optimizer/{group_name}/lr'] = group_rate
                            tracking.log(training_metrics, step=progress.global_updates)
                            session.write_scalars(training_metrics, progress.global_updates)
                            tracking.log_system({
                                'progress/updates': progress.global_updates,
                                'progress/epoch': sum(epochs[:stage_index]) + progress.epoch + 1,
                                'performance/update_seconds': details['seconds'],
                                'performance/effective_actions_per_second':
                                    (details['flow_count'] if stage != 'mc' else
                                     sum(len(data.certificates[index].transitions) for microbatch in selected for index in microbatch))
                                    / max(details['seconds'], 1e-9),
                                'data/decisions': sum(len(data.certificates[index].transitions)
                                                      for microbatch in selected for index in microbatch),
                                'data/trace_positions': details['trace_positions'],
                                'data/trajectories': details['trajectories'],
                                **compilation_metrics(
                                    model, target=None if ema is None else ema.target,
                                    previous=compile_before),
                                **resource_metrics(args.device),
                            })
                            summary_metrics: dict[str, object] = {
                                '阶段': stage, '更新步': progress.global_updates,
                                '决策数': sum(len(data.certificates[index].transitions)
                                              for microbatch in selected for index in microbatch),
                                'Trace 位置': details['trace_positions'],
                                '轨迹数': details['trajectories']}
                            if stage != 'mc':
                                summary_metrics['Flow endpoint loss'] = details['flow_loss']
                            if stage != 'bc':
                                summary_metrics.update({'Q loss': details['q_loss'], 'V loss': details['v_loss']})
                            ui.summary(summary_metrics)
                            ui.update(completed=progress.update_index)
                            check_memory('after_update')
                            stop = ui.stop_requested or (stop_after_updates is not None
                                                          and invocation_updates >= stop_after_updates)
                            if stop or (args.checkpoint_every_steps and
                                        progress.global_updates % args.checkpoint_every_steps == 0):
                                save()
                            ui.defer_interrupt = False
                            if stop:
                                session.outcome = 'interrupted'
                                return 130
                    progress.epoch += 1
                    progress.update_index = 0
                    if args.checkpoint_every_epoch:
                        save()
                        save_epoch_snapshot(checkpoint, sum(epochs[:stage_index]) + progress.epoch,
                                            keep_last=args.checkpoint_keep_last)
                if inputs.validation and epochs[stage_index]:
                    ui.stage(f'开发验证 · {stage} · 轨迹', len(inputs.validation))
                    check_memory('before_development')
                    validation = evaluate(model, args, inputs, data, check_memory=check_memory,
                                          on_progress=ui.update)
                    progress.validations.append(dict(stage=stage, **validation))
                    atomic_json(output / f'{stage}-development.json', validation)
                    publish_development(
                        session, development_result(validation, trained_values=stage != 'bc'),
                        step=progress.global_updates, epoch=sum(epochs[:stage_index + 1]),
                        identity=f'flow-{stage}-step-{progress.global_updates}', output=output)
                update_in_progress = True
                if stage == 'mc':
                    ema = make_target(model, args)
                    configure_model_runtime(ema.target, args)
                progress.completed_stages.append(stage)
                progress.stage_index += 1
                progress.epoch = progress.update_index = 0
                update_in_progress = False
                save()
                model.policy.save_pretrained(output / 'stages' / stage)
                check_memory('after_stage')
            # Export is independently loadable without wrapper/Q state. Evaluation
            # resumes its frozen seed journal; it never restarts completed training.
            model.policy.save_pretrained(output / 'model')
            needs_evaluation = progress.phase != 'complete'
            progress.phase = 'evaluation'
            save()
            if needs_evaluation and args.eval_enabled and not args.smoke:
                result = run_game_evaluation(
                    args, model.policy, ui, session, epoch=sum(epochs),
                    global_step=progress.global_updates, check_memory=check_memory)
                atomic_json(output / 'flow-iql-evaluation.json', result)
            atomic_json(output / 'flow-iql-report.json', dict(
                workflow=WORKFLOW_VERSION, completed_stages=progress.completed_stages,
                global_updates=progress.global_updates, updates=progress.history,
                development=progress.validations,
                limitations=['Shared-backbone Flow/IQL is a project adaptation, not an exact paper reproduction',
                             'Low TD residual and demonstration accuracy do not establish autonomous game quality']))
            progress.phase = 'complete'
            save()
            ui.stage('Flow/IQL 完成')
            session.outcome = 'completed'
            return 0
        except MemoryLimitExceeded as error:
            if not update_in_progress:
                save()
            if progress.phase == 'training' and not ui.stop_requested and not update_in_progress:
                write_retry_record(checkpoint, phase=progress.phase, stage_index=progress.stage_index,
                                   epoch=progress.epoch, update_index=progress.update_index,
                                   global_updates=progress.global_updates)
            if update_in_progress:
                recovery = 'Update failed; resume from the last complete checkpoint.'
            elif progress.phase == 'training':
                recovery = 'Memory supervisor may resume in a fresh process.'
            else:
                recovery = 'Game evaluation is not automatically retried; resume with --evaluate.'
            protection.log(f'{error}; retained complete checkpoint. {recovery}')
            session.outcome = 'interrupted'
            return 130 if ui.stop_requested else MEMORY_RESTART_EXIT
        except (KeyboardInterrupt, Exception):
            # A failed native update may have mutated optimizer or model state.
            # Keep the last complete disk checkpoint rather than saving it.
            if not update_in_progress:
                save()
            raise
        finally:
            ui.defer_interrupt = False
