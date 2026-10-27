"""Coordinate identity-bound BC -> MC -> joint Flow/IQL training stages.

Learning and checkpoint state have dedicated modules; this entry point binds the
data and coordinates stage execution, runtime protection, reporting, and export.
"""

import argparse
import hashlib
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun, atomic_json
from policy.iql import QTargetEMA
from training.batching import plan_epoch
from training.checkpoints import save_epoch_snapshot
from training.config import resolved_config
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.data.loading import load_microbatches
from training.data.transitions import load_transition_sidecar
from training.flow_iql_checkpoint import (
    STAGES,
    WORKFLOW_VERSION,
    Progress,
    _integer,
    _mapping,
    _signature,
    load_checkpoint,
    restore_training_state,
    save_training_state,
    validate_resume,
)
from training.flow_iql_learning import (
    Q_MODULE_PATHS,
    BoundData,
    FlowIQLModel,
    evaluate,
    make_target,
    update,
)
from training.memory_guard import MemoryGuard, MemoryGuardEvent, MemoryLimitExceeded
from training.memory_restart import MEMORY_RESTART_EXIT, write_retry_record
from training.model_setup import configure_model_runtime, model_config
from training.optimizers import build_optimizers, build_schedulers

# Keep the workflow's original public imports while implementation lives in its
# learning and checkpoint modules.
__all__ = [
    'BoundData', 'FlowIQLModel', 'Progress', 'Q_MODULE_PATHS', 'STAGES', 'WORKFLOW_VERSION',
    'bind_data', 'dry_run', 'evaluate', 'evaluate_checkpoint', 'make_target', 'preflight',
    'train', 'update',
]


def bind_data(args: argparse.Namespace, inputs: TraceDataset, *,
              run_hashes: Sequence[str] | None = None) -> BoundData:
    path = Path(args.transition_sidecar)
    certificates = load_transition_sidecar(path, dataset_fingerprint=inputs.fingerprint)
    if run_hashes is None:
        if not isinstance(inputs.trajectories, CachedTrajectories):
            raise ValueError('Flow/IQL requires explicit source identities for uncached trajectories')
        run_hashes = tuple(entry.run_hash for entry in inputs.trajectories.entries)
    if len(run_hashes) != len(inputs.trajectories) or len(set(run_hashes)) != len(run_hashes):
        raise ValueError('transition source mapping differs from dataset')
    missing = set(run_hashes) - certificates.keys()
    if missing:
        raise ValueError(f'transition sidecar is missing {len(missing)} required sources')
    bound = tuple(certificates[run_hash] for run_hash in run_hashes)
    lengths = {index: len(certificate.transitions) for index, certificate in enumerate(bound)}
    if inputs.trace_lengths is not None and any(
        inputs.trace_lengths[index] != count for index, count in lengths.items()
    ):
        raise ValueError('transition decision counts differ from prepared Trace lengths')
    if any(not 0 < count <= args.max_trace_tokens for count in lengths.values()):
        raise ValueError('invalid or oversized trajectory; history was not truncated')
    if not inputs.train or not any(bound[index].mc_returns is not None for index in inputs.train):
        raise ValueError('training sources contain no certified closed MC trajectory')
    if not any(transition.td_valid for index in inputs.train for transition in bound[index].transitions):
        raise ValueError('training sources contain no certified TD transitions')
    return BoundData(bound, hashlib.sha256(path.read_bytes()).hexdigest(), lengths)


def preflight(args: argparse.Namespace, inputs: TraceDataset, data: BoundData) -> dict[str, object]:
    model_config(args, inputs.vocabulary)  # Validate structure without allocating a model.
    return dict(workflow=WORKFLOW_VERSION, dataset=inputs.fingerprint, sidecar=data.sidecar_identity,
                train_trajectories=len(inputs.train), dev_trajectories=len(inputs.validation),
                bc_decisions=sum(data.lengths[index] for index in inputs.train),
                td_decisions=sum(t.td_valid for index in inputs.train
                                 for t in data.certificates[index].transitions),
                mc_trajectories=sum(data.certificates[index].mc_returns is not None
                                    for index in inputs.train),
                stages=dict(bc=args.bc_epochs, mc=args.mc_epochs, joint=args.joint_epochs),
                smoke=bool(args.smoke))


def dry_run(args: argparse.Namespace, ui: TrainingUI) -> int:
    """Read prepared metadata without scanning/rewriting trajectory array blobs."""
    from training.data.splitting import partition_manifest, partition_runs
    from training.preprocessing.loading import load_dataset_metadata

    prepared = load_dataset_metadata(args.dataset)
    rows, entries = prepared.rows, prepared.entries
    vocabulary, fingerprint = prepared.vocabulary, prepared.fingerprint
    if args.catalog:
        catalog = json.loads(Path(args.catalog).read_text())
        if vocabulary.with_catalog(catalog).fingerprint() != vocabulary.fingerprint():
            raise ValueError('prepared catalog differs from configured vocabulary')
    train_indices, dev_indices = partition_runs(rows, validation_fraction=args.validation_fraction,
                                               seed=args.split_seed)
    inputs = TraceDataset(CachedTrajectories(args.dataset, entries), train_indices, dev_indices,
                          vocabulary, fingerprint, partition=partition_manifest(
                              rows, train_indices, dev_indices,
                              validation_fraction=args.validation_fraction, seed=args.split_seed))
    model_config(args, vocabulary)
    if Path(args.transition_sidecar).exists():
        summary = preflight(args, inputs, bind_data(args, inputs))
        summary['needs_transition_preparation'] = False
    else:
        summary = dict(workflow=WORKFLOW_VERSION, dataset=fingerprint,
                       train_trajectories=len(train_indices), dev_trajectories=len(dev_indices),
                       needs_transition_preparation=True, certified_td_decisions=None,
                       certified_mc_trajectories=None,
                       planned_stages=['transition_certification', 'bc', 'mc', 'joint', 'export', 'evaluation'],
                       note='TD/MC counts remain unknown until the normal entry point certifies transitions')
    ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _configured_memory_guard(args: argparse.Namespace) -> MemoryGuard:
    return MemoryGuard(soft_gib=args.memory_guard_soft_gib, hard_gib=args.memory_guard_hard_gib,
                       cleanup_cooldown_updates=args.memory_guard_cleanup_cooldown_updates,
                       device=args.device)


def _memory_guard_log(ui: TrainingUI, message: str) -> None:
    try:
        ui.log(message)
    except OSError:
        # Console/status storage may also be unavailable; protection takes priority.
        pass


def _record_memory_event(event: MemoryGuardEvent, output: Path, ui: TrainingUI) -> None:
    record = json.dumps(event.to_dict(), ensure_ascii=False)
    _memory_guard_log(ui, 'Memory guard: ' + record)
    try:
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'memory-guard.jsonl').open('a') as stream:
            stream.write(record + '\n')
    except OSError as error:
        # Event logging is best effort; hard-stop checkpoint failures still propagate.
        _memory_guard_log(ui, f'Memory guard event log unavailable: {error}')


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
          run_hashes: Sequence[str] | None = None, stop_after_updates: int | None = None,
          memory_guard: MemoryGuard | None = None) -> int:
    """Run one identity-bound workflow; optional bounded stops save update boundaries."""
    if stop_after_updates is not None and stop_after_updates < 1:
        raise ValueError('bounded update limit must be positive')
    if not Path(args.transition_sidecar).exists() and not args.dry_run:
        from training.data.transition_export import export_prepared_transitions

        ui.stage('导出并认证原生转移 sidecar')
        export_prepared_transitions(args.dataset, Path(args.transition_sidecar))
    data = bind_data(args, inputs, run_hashes=run_hashes)
    summary = preflight(args, inputs, data)
    if args.dry_run:
        ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    cohort = inputs.train
    if args.smoke:
        closed = next(index for index in cohort if data.certificates[index].mc_returns is not None)
        cohort = tuple(dict.fromkeys((closed, *cohort)))[:2]
    epochs = (1, 1, 1) if args.smoke else (args.bc_epochs, args.mc_epochs, args.joint_epochs)
    output = args.output / 'smoke' if args.smoke else args.output
    checkpoint = output / 'checkpoints' / 'flow-iql-latest.pt'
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
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    model = FlowIQLModel(model_config(args, inputs.vocabulary)).to(args.device)
    configure_model_runtime(model.policy, args)
    assert model.policy.flow_head is not None
    optimizers = build_optimizers(model, args, output_heads=(
        model.policy.action_head.score_query, model.policy.action_head.score_key,
        model.policy.value_head.output, model.policy.flow_head.output,
        model.q_head.q1[-1], model.q_head.q2[-1]))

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
    schedulers = build_schedulers(optimizers, args, total_steps)
    progress = Progress()
    ema: QTargetEMA[FlowIQLModel] | None = None
    if state is not None:
        progress, ema = restore_training_state(
            state, model, optimizers, schedulers, args=args, generator=generator)
        # Release the loaded CPU parameter/optimizer copy before running updates.
        state = None
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'run-config.json', resolved_config(args))
    atomic_json(output / 'preflight.json', summary)
    ui.configure(output=output, experiment=output.name, device=args.device,
                 parameters=sum(parameter.numel() for parameter in model.parameters()))

    def save() -> None:
        save_training_state(checkpoint, signature, progress, model, optimizers, schedulers,
                            ema=ema, device=args.device, generator=generator)

    tracking = TrackingRun(output, enabled=args.trackio, project=args.trackio_project,
                           name=output.name, directory=args.trackio_directory,
                           config={'configuration': resolved_config(args), 'preflight': summary},
                           resume=bool(args.resume), warning=ui.log)
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(output / 'tensorboard'))
    outcome = 'failed'
    invocation_updates = 0
    guard = memory_guard if memory_guard is not None else _configured_memory_guard(args)

    def check_memory(boundary: str) -> None:
        event = guard.check(progress.global_updates, boundary=boundary)
        if event is not None:
            _record_memory_event(event, output, ui)
            tracking.log({f'memory_guard/{name}': value for name, value in event.to_dict().items()
                          if isinstance(value, (int, float))}, step=progress.global_updates)

    try:
        check_memory('startup')
        while progress.stage_index < 3:
            stage_index = progress.stage_index
            stage = progress.stage
            model.set_stage(stage)
            if progress.epoch > epochs[stage_index]:
                raise ValueError('checkpoint epoch exceeds configured stage')
            while progress.epoch < epochs[stage_index]:
                plan = epoch_plan(stage_index, progress.epoch)
                if progress.update_index > len(plan):
                    raise ValueError('checkpoint update position exceeds epoch plan')
                ui.stage(f'Flow/IQL · {stage} · epoch {progress.epoch + 1}',
                         len(plan), progress.update_index)
                for update_index in range(progress.update_index, len(plan)):
                    check_memory('before_update')
                    selected = plan[update_index]
                    with load_microbatches(inputs.trajectories, selected, workers=args.data_workers,
                                           backend=args.data_backend, prefetch_factor=args.prefetch_factor,
                                           seed=args.seed + progress.global_updates, data_jit=args.data_jit) as loaded:
                        batches = [(batch, tuple(data.certificates[index] for index in indices))
                                   for batch, indices in zip(loaded, selected, strict=True)]
                    started = time.perf_counter()
                    ui.defer_interrupt = True
                    details = update(model, optimizers, batches, stage=stage, args=args,
                                     generator=generator, ema=ema)
                    del batches, loaded
                    details['seconds'] = time.perf_counter() - started
                    for scheduler in schedulers:
                        scheduler.step()
                    progress.global_updates += 1
                    invocation_updates += 1
                    progress.update_index = update_index + 1
                    progress.history.append(dict(stage=stage, epoch=progress.epoch,
                                                 update=progress.global_updates, **details))
                    tracking.log({f'{stage}/{name}': value for name, value in details.items()},
                                 step=progress.global_updates)
                    if writer is not None:
                        for name, value in details.items():
                            writer.add_scalar(f'{stage}/{name}', value, progress.global_updates)
                    ui.summary({'阶段': stage, '更新步': progress.global_updates,
                                'Flow endpoint loss': details['flow_loss'],
                                'Q loss': details['q_loss'], 'V loss': details['v_loss']})
                    ui.update(completed=progress.update_index)
                    check_memory('after_update')
                    stop = ui.stop_requested or (stop_after_updates is not None
                                                  and invocation_updates >= stop_after_updates)
                    if stop or (args.checkpoint_every_steps and
                                progress.global_updates % args.checkpoint_every_steps == 0):
                        save()
                    ui.defer_interrupt = False
                    if stop:
                        outcome = 'interrupted'
                        return 130
                progress.epoch += 1
                progress.update_index = 0
                if args.checkpoint_every_epoch:
                    save()
                    save_epoch_snapshot(checkpoint, sum(epochs[:stage_index]) + progress.epoch,
                                        keep_last=args.checkpoint_keep_last)
            if inputs.validation:
                ui.stage(f'开发验证 · {stage}')
                check_memory('before_development')
                validation = evaluate(model, args, inputs, data, check_memory=check_memory)
                progress.validations.append(dict(stage=stage, **validation))
                atomic_json(output / f'{stage}-development.json', validation)
                for group, metrics in _mapping(validation['groups']).items():
                    tracking.log({f'development/{stage}/{group}/{name}': value
                                  for name, value in _mapping(metrics).items()
                                  if isinstance(value, (float, int))}, step=progress.global_updates)
            progress.completed_stages.append(stage)
            if stage == 'mc':
                ema = make_target(model, args)
            progress.stage_index += 1
            progress.epoch = progress.update_index = 0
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
            from training.game_evaluation import prepare_engine, run_games

            check_memory('before_game_evaluation')
            if guard.hard_bytes:
                _memory_guard_log(ui, 'Memory guard samples the main process at game evaluation '
                                  'entry and persisted progress; in-game peaks and worker process '
                                  'memory are outside these checks')
            engine_identity = prepare_engine(args)
            result = run_games(args, model.policy, ui, epoch=sum(epochs),
                               engine_identity=engine_identity, global_step=progress.global_updates,
                               on_progress=lambda _report, _ascension:
                                   check_memory('game_evaluation_progress'))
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
        outcome = 'completed'
        return 0
    except MemoryLimitExceeded as error:
        save()
        _record_memory_event(error.event, output, ui)
        if progress.phase == 'training' and not ui.stop_requested:
            write_retry_record(checkpoint, phase=progress.phase, stage_index=progress.stage_index,
                               epoch=progress.epoch, update_index=progress.update_index,
                               global_updates=progress.global_updates)
        _memory_guard_log(ui, f'{error}; saved latest checkpoint. ' + (
            'Memory supervisor may resume in a fresh process.' if progress.phase == 'training'
            else 'Game evaluation is not automatically retried; resume with --evaluate.'))
        outcome = 'interrupted'
        return 130 if ui.stop_requested else MEMORY_RESTART_EXIT
    finally:
        ui.defer_interrupt = False
        tracking.finish(outcome)
        if writer is not None:
            writer.close()


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
                        memory_guard: MemoryGuard | None = None) -> int:
    from training.game_evaluation import prepare_engine, run_games

    path = args.checkpoint or args.output / 'checkpoints' / 'flow-iql-latest.pt'
    state = load_checkpoint(path)
    signature = _mapping(state.get('signature'))
    config = model_config(args, inputs.vocabulary)
    if (state.get('version') != WORKFLOW_VERSION or signature.get('dataset') != inputs.fingerprint
            or signature.get('model') != config.to_dict()):
        raise ValueError('incompatible Flow/IQL evaluation checkpoint or data/model identity')
    model = FlowIQLModel(config).to(args.device)
    model.load_state_dict(_mapping(state['model']))
    configure_model_runtime(model.policy, args)
    global_updates = _integer(state['global_updates'])
    del state
    guard = memory_guard if memory_guard is not None else _configured_memory_guard(args)

    def check_memory(boundary: str) -> None:
        event = guard.check(global_updates, boundary=boundary)
        if event is not None:
            _record_memory_event(event, args.output, ui)

    try:
        check_memory('before_game_evaluation')
        if guard.hard_bytes:
            _memory_guard_log(ui, 'Memory guard samples the main process at game evaluation entry '
                                 'and persisted progress; in-game peaks and worker process memory '
                                 'are outside these checks')
        result = run_games(args, model.policy, ui,
                           epoch=args.bc_epochs + args.mc_epochs + args.joint_epochs,
                           engine_identity=prepare_engine(args), global_step=global_updates,
                           on_progress=lambda _report, _ascension:
                               check_memory('game_evaluation_progress'))
    except MemoryLimitExceeded as error:
        _record_memory_event(error.event, args.output, ui)
        _memory_guard_log(ui, f'{error}; evaluation stopped, training checkpoint preserved')
        return 130
    atomic_json(args.output / 'flow-iql-evaluation.json', result)
    return 0
