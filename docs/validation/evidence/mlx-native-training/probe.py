"""Bounded real-data ticket 12 evidence; each invocation needs a fresh result path.

Performance uses full production dimensions, one cold/warmup, two measured updates,
and one separate memory update. MC comparison uses a disclosed 16/32/16 model,
real closed train44/dev55, BC1 then MC1+joint2 versus joint3, and both existing
verification paths. Work/checkpoint files stay in the explicit temporary workdir.
For an old checkout, point PYTHONPATH at its src and pass --baseline.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten

import training.config as config_module
from monitoring.terminal import TrainingUI
from policy.flow_iql import FlowIQLModel
from training.config import parse_args
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.data.loading import load_microbatches
from training.data.transitions import CertifiedTrajectory, load_transition_sidecar
from training.flow_iql_checkpoint import (
    STAGES,
    Progress,
    _signature,
    load_checkpoint,
    restore_training_state,
    save_training_state,
)
from training.flow_iql_learning import BoundData, make_target, update
from training.flow_iql_validation import evaluate_checkpoint
from training.model_setup import configure_model_runtime, model_config, parameter_report
from training.optimizers import LearningRateSchedule, build_optimizers, build_schedulers
from training.preprocessing.loading import load_dataset
from training.process_memory import current_process_memory
from training.resource_measurement import measure_memory, time_updates
from training.runtime import initialize_runtime

SOURCE_ROOT = Path(config_module.__file__).resolve().parents[2]
KNOWN = {3205: ('b42c42c5977a89fc', 44), 1289: ('48f30ab8014c1539', 1394),
         4142: ('eac0a9b9ef5496f5', 1617), 3735: ('d46e16e15b9f28ae', 55)}


def arguments(options: argparse.Namespace, *, tiny: bool = False) -> argparse.Namespace:
    settings = {
        'data.dataset': str(options.dataset.resolve()),
        'data.transitions': str((options.dataset / 'transitions-v1.json').resolve()),
        'output.directory': str(options.workdir.resolve()),
        'runtime.device': 'gpu', 'runtime.precision': options.precision,
        'optimizer.name': options.optimizer, 'logging.trackio': 'false',
        'logging.tensorboard': 'false', 'logging.live_dashboard': 'false',
        'training.loader.jit': 'off', 'training.stages.bc_epochs': '1',
        'training.stages.mc_epochs': '1', 'training.stages.joint_epochs': '1',
        'evaluation.games_per_character': '1', 'evaluation.engine_workers': '1',
        'evaluation.inference_batch_size': '1', 'evaluation.max_engine_steps': '3',
        'evaluation.timeout_seconds': '60', 'evaluation.offline_action_limit': '55',
        'evaluation.engine': str((SOURCE_ROOT / 'vendor/sts2-cli').resolve()),
        'evaluation.dotnet': str((SOURCE_ROOT / '.local/runtime/dotnet/dotnet').resolve()),
    }
    if options.engine is not None:
        settings['evaluation.engine'] = str(options.engine.resolve())
    if options.dotnet is not None:
        settings['evaluation.dotnet'] = str(options.dotnet.resolve())
    if tiny:
        settings.update({
            'model.scene.width': '16', 'model.scene.heads': '2',
            'model.scene.summary_queries': '2', 'model.scene.query_layers': '1',
            'model.trace.width': '32', 'model.trace.layers': '1', 'model.trace.repeats': '1',
            'model.flow.width': '16', 'model.flow.heads': '2', 'model.flow.layers': '1',
            'model.flow.steps': '2', 'model.flow.beam_width': '2',
        })
    argv = ['--config', str(SOURCE_ROOT / 'configs/train/flow-iql.yaml')]
    for key, value in settings.items():
        argv.extend(('--set', f'{key}={value}'))
    return parse_args(argv)


def sources(options: argparse.Namespace, report: dict[str, object]
            ) -> tuple[TraceDataset, BoundData]:
    begin = time.perf_counter()
    inputs = load_dataset(options.dataset)
    report['metadata_load_seconds'] = time.perf_counter() - begin
    if not isinstance(inputs.trajectories, CachedTrajectories):
        raise TypeError('probe requires prepared cached trajectories')
    begin = time.perf_counter()
    path = options.dataset / 'transitions-v1.json'
    certificates = load_transition_sidecar(path, dataset_fingerprint=inputs.fingerprint)
    bound = tuple(certificates[entry.run_hash] for entry in inputs.trajectories.entries)
    report['sidecar_read_validate_seconds'] = time.perf_counter() - begin
    sidecar_identity = checkpoint_digest(path)
    report['source'] = dict(dataset=inputs.fingerprint, vocabulary=inputs.vocabulary.fingerprint(),
        sidecar_sha256=sidecar_identity,
        trajectories=len(bound), closed_mc_trajectories=sum(c.mc_returns is not None for c in bound),
        decisions=sum(len(c.transitions) for c in bound),
        closed_mc_decisions=sum(len(c.transitions) for c in bound if c.mc_returns is not None),
        td_valid=sum(t.td_valid for c in bound for t in c.transitions))
    del certificates
    gc.collect()
    lengths = {index: 2 * len(c.transitions) - 1 for index, c in enumerate(bound)}
    return inputs, BoundData(bound, sidecar_identity, lengths)


def certificate_report(index: int, certificate: CertifiedTrajectory) -> dict[str, object]:
    expected = KNOWN.get(index)
    if expected is not None and expected != (certificate.run_hash, len(certificate.transitions)):
        raise ValueError('known real source index changed; re-audit the cohort')
    return dict(index=index, run_hash=certificate.run_hash, seed_hash=certificate.seed_hash,
                decisions=len(certificate.transitions), positions=2 * len(certificate.transitions) - 1,
                mc_closed=certificate.mc_returns is not None,
                td_valid=sum(t.td_valid for t in certificate.transitions),
                terminated=sum(t.terminated for t in certificate.transitions),
                evidence=sorted({t.evidence for t in certificate.transitions}),
                metadata=certificate.metadata)


def optimizer_setup(model: FlowIQLModel, args: argparse.Namespace, *, baseline: bool,
                    total_steps: int) -> tuple[list[Optimizer], list[LearningRateSchedule]]:
    optimizers = (build_optimizers(model, args, output_heads=model.optimizer_output_heads())
                  if baseline else build_optimizers(model, args,
                      output_heads=model.optimizer_output_heads(), total_steps=total_steps))
    schedules = build_schedulers(optimizers, args, total_steps)
    return optimizers, schedules


def enter_stage(model: FlowIQLModel, optimizers: list[Optimizer], stage: str, *, baseline: bool) -> None:
    model.set_stage(stage)
    if not baseline:
        optimizers[0].init(model.trainable_parameters())  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        mx.eval(optimizers[0].state)


def boundary() -> None:
    if current_process_memory()['physical_footprint_bytes'] > 12 * 1024**3:
        raise RuntimeError('12 GiB footprint bound exceeded at safe update boundary')


def performance(options: argparse.Namespace, report: dict[str, object]) -> None:
    args = arguments(options)
    report['runtime'] = initialize_runtime(args)
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    inputs, data = sources(options, report)
    certificate = data.certificates[options.index]
    report['trajectory'] = certificate_report(options.index, certificate)
    begin = time.perf_counter()
    trajectory = inputs.trajectories[options.index]
    report['trajectory_read_seconds'] = time.perf_counter() - begin
    # Certificates for the remaining corpus need not live through the update.
    del data
    gc.collect()
    begin = time.perf_counter()
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    optimizers, _ = optimizer_setup(model, args, baseline=options.baseline, total_steps=4)
    enter_stage(model, optimizers, options.stage, baseline=options.baseline)
    ema = make_target(model, args) if options.stage == 'joint' else None
    if ema is not None:
        configure_model_runtime(ema.target, args)
    mx.eval(model.parameter_arrays())
    report['setup_seconds'] = time.perf_counter() - begin
    report['config'] = asdict(model.policy.policy_config)
    report['parameters'] = parameter_report(model, optimizers,
                                            target=None if ema is None else ema.target)
    report['memory_before'] = current_process_memory()

    def run() -> dict[str, float | int]:
        boundary()
        metrics = update(model, optimizers, [([trajectory], (certificate,))],
                         stage=options.stage, args=args, ema=ema)
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError('nonfinite complete-update metric')
        return metrics

    timing, details = time_updates(run, device='gpu', warmup=1, steps=2)
    report.update(timing=timing, last_details=details,
                  memory=measure_memory(run, device='gpu', interval_ms=10.), updates=4,
                  ema_updates=None if ema is None else ema.update_count,
                  memory_after=current_process_memory())


def checkpoint_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def parameter_delta(before: dict[str, mx.array], after: dict[str, mx.array]) -> dict[str, object]:
    """Separate tiny-model diagnostics; never included in performance samples."""
    if before.keys() != after.keys():
        raise ValueError('parameter paths changed during one update')
    differences = [after[name].astype(mx.float32) - value.astype(mx.float32)
                   for name, value in before.items()]
    changed = mx.stack([(delta != 0).sum() for delta in differences])
    squares = mx.stack([delta.square().sum() for delta in differences])
    maxima = mx.stack([mx.max(mx.abs(delta)) for delta in differences])
    finite = mx.stack([mx.all(mx.isfinite(value)) for value in after.values()])
    mx.eval(changed, squares, maxima, finite)
    if not bool(mx.all(finite)):
        raise ValueError('diagnostic found nonfinite updated parameters')
    return dict(tensors=len(before), changed_tensors=int((changed > 0).sum()),
                scalars=sum(value.size for value in before.values()),
                changed_scalars=int(changed.sum()), l2=float(mx.sqrt(squares.sum())),
                max_absolute=float(maxima.max()), all_finite=True,
                dtypes=sorted({str(value.dtype) for value in after.values()}))


def optimizer_finite(optimizer: Optimizer) -> dict[str, object]:
    leaves: list[tuple[str, mx.array]] = []
    tree_flatten(optimizer.state, destination=leaves)
    finite = mx.stack([mx.all(mx.isfinite(value)) for _, value in leaves])
    mx.eval(finite)
    if not bool(mx.all(finite)):
        raise ValueError('diagnostic found nonfinite optimizer state')
    return dict(array_leaves=len(leaves), all_finite=True,
                floating_dtypes=sorted({str(value.dtype) for _, value in leaves
                                       if mx.issubdtype(value.dtype, mx.floating)}))


def mc_comparison(options: argparse.Namespace, report: dict[str, object]) -> None:
    if options.baseline:
        raise ValueError('MC comparison is a current-code experiment; baseline is performance only')
    args = arguments(options, tiny=True)
    from training.game_evaluation import prepare_engine

    report['native_engine_identity'] = prepare_engine(args)
    dll = Path(args.eval_engine) / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    report['native_engine_dll'] = str(dll.resolve(strict=True))
    report['native_engine_dll_sha256'] = checkpoint_digest(dll)
    report['runtime'] = initialize_runtime(args)
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    full, original_data = sources(options, report)
    train_index, dev_index = 3205, 3735
    certificates = tuple(original_data.certificates[i] for i in (train_index, dev_index))
    report['train'] = certificate_report(train_index, certificates[0])
    report['dev'] = certificate_report(dev_index, certificates[1])
    if certificates[0].mc_returns is None or certificates[0].seed_hash == certificates[1].seed_hash:
        raise ValueError('experiment needs a real closed train and independent development seed')
    inputs = TraceDataset(tuple(full.trajectories[i] for i in (train_index, dev_index)), (0,), (1,),
                          full.vocabulary, full.fingerprint,
                          trace_lengths=tuple(2 * len(c.transitions) - 1 for c in certificates),
                          partition={'bounded_real_indices': [train_index, dev_index],
                                     'distinct_seed_hashes': True})
    data = BoundData(certificates, original_data.sidecar_identity,
                     {i: 2 * len(c.transitions) - 1 for i, c in enumerate(certificates)})
    del full, original_data
    gc.collect()
    batches = [([inputs.trajectories[0]], (certificates[0],))]
    options.workdir.mkdir(parents=True, exist_ok=False)
    common = options.workdir / 'common-bc.safetensors'
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    optimizers, schedules = optimizer_setup(model, args, baseline=False, total_steps=4)
    enter_stage(model, optimizers, 'bc', baseline=False)
    before_bc = model.parameter_arrays()
    begin = time.perf_counter()
    bc_metrics = update(model, optimizers, batches, stage='bc', args=args, ema=None)
    mx.synchronize()
    report['bc_seconds'] = time.perf_counter() - begin
    report['bc_metrics'] = bc_metrics
    report['bc_parameter_delta'] = parameter_delta(before_bc, model.parameter_arrays())
    report['bc_optimizer_check'] = optimizer_finite(optimizers[0])
    del before_bc
    report['config'] = asdict(model.policy.policy_config)
    progress = Progress(epoch=1, update_index=1, global_updates=1)
    signature = _signature(args, inputs, data, inputs.train)
    save_training_state(common, signature, progress, model, optimizers, schedules, ema=None)
    report['common_bc_sha256'] = checkpoint_digest(common)
    report['common_bc_checkpoint'] = str(common.resolve())
    del model, optimizers, schedules
    gc.collect()
    arms: dict[str, object] = {}
    report['arms'] = arms
    for arm, stages in [('mc', ('mc', 'joint', 'joint')),
                        ('no_mc', ('joint', 'joint', 'joint'))]:
        arm_args = argparse.Namespace(**vars(args))
        arm_args.output = options.workdir / arm
        arm_args.output.mkdir()
        arm_args.mc_epochs = 1 if arm == 'mc' else 0
        model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
        configure_model_runtime(model, arm_args)
        optimizers, schedules = optimizer_setup(model, arm_args, baseline=False, total_steps=4)
        common_state = load_checkpoint(common)
        _, ema = restore_training_state(common_state, model, optimizers, schedules, args=arm_args)
        del common_state
        if ema is not None or checkpoint_digest(common) != report['common_bc_sha256']:
            raise ValueError('common BC checkpoint changed')
        history: list[dict[str, object]] = []
        current_stage = ''
        begin = time.perf_counter()
        for slot, stage in enumerate(stages):
            if stage != current_stage:
                enter_stage(model, optimizers, stage, baseline=False)
                if stage == 'joint':
                    ema = make_target(model, arm_args)
                    configure_model_runtime(ema.target, arm_args)
                current_stage = stage
            # Identical explicit random key at each global post-BC budget slot.
            model.policy.commit_training_key(mx.random.key(args.seed + 2000000 + slot))
            before_online = model.parameter_arrays()
            before_target = None if ema is None else ema.parameter_arrays()
            mx.synchronize()
            started = time.perf_counter()
            details = update(model, optimizers, batches, stage=stage, args=arm_args, ema=ema)
            mx.synchronize()
            update_seconds = time.perf_counter() - started
            diagnostic_started = time.perf_counter()
            diagnostics = dict(online_parameter_delta=parameter_delta(before_online, model.parameter_arrays()),
                               optimizer_check=optimizer_finite(optimizers[0]),
                               ema_parameter_delta=(None if before_target is None or ema is None else
                                                    parameter_delta(before_target, ema.parameter_arrays())))
            del before_online, before_target
            history.append(dict(stage=stage, budget_slot=slot, seconds=update_seconds,
                                diagnostic_seconds=time.perf_counter() - diagnostic_started,
                                flow_key_seed=args.seed + 2000000 + slot, **diagnostics, **details))
        train_seconds = time.perf_counter() - begin
        final = arm_args.output / 'final.safetensors'
        final_progress = Progress(stage_index=3, global_updates=4, completed_stages=list(STAGES),
                                  phase='complete', history=history)
        save_training_state(final, _signature(arm_args, inputs, data, inputs.train),
                            final_progress, model, optimizers, schedules, ema=ema)
        row: dict[str, object] = dict(stages=stages, history=history, post_bc_updates=3,
            post_bc_decisions=3 * len(certificates[0].transitions), post_bc_wall_seconds=train_seconds,
            ema_updates=None if ema is None else ema.update_count,
            checkpoint_sha256=checkpoint_digest(final), parameters=parameter_report(model, optimizers,
                target=None if ema is None else ema.target))
        arms[arm] = row
        del model, optimizers, schedules, ema
        gc.collect()
        arm_args.checkpoint = final
        started = time.perf_counter()
        code = evaluate_checkpoint(arm_args, inputs, TrainingUI(),
                                   run_hashes=tuple(c.run_hash for c in certificates))
        row['evaluation_wall_seconds'] = time.perf_counter() - started
        if code != 0:
            raise RuntimeError(f'{arm} existing checkpoint evaluation returned {code}')
        evaluation = json.loads((arm_args.output / 'checkpoint-evaluation.json').read_bytes())
        development = json.loads(Path(evaluation['development']).read_bytes())
        games = evaluation['games']
        native = json.loads(Path(games['results_path']).read_bytes())
        row.update(development=development, games=games, native_journal=native)
        if not games['complete'] or games['metrics'].get('engine_error', 0) != 0:
            raise RuntimeError(f'{arm} bounded native suite incomplete or contains engine errors')
        if development['metrics'].get('decisions') != 55 or development['metrics'].get('decoded_actions') != 55:
            raise RuntimeError(f'{arm} development did not decode all 55 real decisions')
    report['limitations'] = [
        'Real sources and actual parameter/optimizer updates; deliberately tiny model and single BC step.',
        'Equal post-BC optimizer-update and decision budgets; MC1+joint2 versus joint3, not equal joint counts.',
        'Both arms start from identical BC model, optimizer, native schedule and saved RNG state.',
        'Explicit per-budget-slot Flow keys; MC consumes no Flow noise, so joint slots differ by treatment.',
        'Development decodes every one of 55 held-out decisions; only one held-out trajectory.',
        'Native suite is five characters, one seed each, three native actions; expected budget timeouts.',
        'Tiny per-update parameter/EMA/optimizer scans are separate diagnostic seconds; post-BC wall time includes them.',
        'No separate optimizer/cast/EMA timer; performance updates include these operations, but exclude dataset I/O.',
        'Neither bounded native suite nor tiny experiment estimates completed-game win rate or optimal MC use.',
    ]


def diagnostic(options: argparse.Namespace, report: dict[str, object]) -> None:
    """One short real update with process-local, restored timing wrappers."""
    if options.baseline or options.index != 3205 or options.precision != 'bf16':
        raise ValueError('diagnostic requires current BF16 code and real short index 3205')
    import training.flow_iql_learning as learning
    from policy.iql import finite_many, validate_iql_options
    from policy.mlx_precision import ComputeLinear
    from training.mlx_updates import apply_update

    args = arguments(options)
    report['runtime'] = initialize_runtime(args)
    mx.set_memory_limit(12 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    inputs, data = sources(options, report)
    certificate = data.certificates[3205]
    report['trajectory'] = certificate_report(3205, certificate)
    del data
    gc.collect()
    # This is the actual ordered loader. No GPU update overlaps its consumption.
    mx.synchronize()
    loader_started = time.perf_counter()
    with load_microbatches(inputs.trajectories, ((3205,),), workers=args.data_workers,
                           backend=args.data_backend, prefetch_factor=args.prefetch_factor,
                           seed=args.seed, data_jit=args.data_jit) as loaded:
        entered = time.perf_counter()
        batch = next(loaded)
        obtained = time.perf_counter()
        try:
            next(loaded)
        except StopIteration:
            pass
        else:
            raise ValueError('one-trajectory loader unexpectedly supplied another batch')
        exhausted = time.perf_counter()
    report['loader'] = dict(backend=args.data_backend, workers=args.data_workers,
        prefetch_factor=args.prefetch_factor, data_jit=args.data_jit,
        context_enter_seconds=entered - loader_started,
        first_next_wait_seconds=obtained - entered,
        exhaustion_seconds=exhausted - obtained,
        context_exit_seconds=time.perf_counter() - exhausted,
        total_seconds=time.perf_counter() - loader_started,
        decisions=len(certificate.transitions), gpu_overlap=False,
        scope='One real cached trajectory through existing ordered loader; warm filesystem state is uncontrolled.')
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    optimizers, _ = optimizer_setup(model, args, baseline=False, total_steps=1)
    enter_stage(model, optimizers, options.stage, baseline=False)
    ema = make_target(model, args) if options.stage == 'joint' else None
    if ema is not None:
        configure_model_runtime(ema.target, args)
    mx.eval(model.parameter_arrays())
    mx.synchronize()
    report['config'] = asdict(model.policy.policy_config)
    report['parameters'] = parameter_report(model, optimizers,
                                            target=None if ema is None else ema.target)
    events: list[dict[str, object]] = []
    evaluated_ids: set[int] = set()
    finite_inputs: list[tuple[str, mx.array]] = []
    native_eval, native_sync = mx.eval, mx.synchronize
    native_finite = finite_many

    def measured[**P, R](name: str, function: Callable[P, R]) -> Callable[P, R]:
        def call(*values: P.args, **keywords: P.kwargs) -> R:
            started = time.perf_counter()
            try:
                return function(*values, **keywords)
            finally:
                events.append(dict(name=name, inclusive_seconds=time.perf_counter() - started))
        return call

    def observed_eval(*values: object, **keywords: object) -> None:
        started = time.perf_counter()
        native_eval(*values, **keywords)
        elapsed = time.perf_counter() - started
        leaves: list[tuple[str, mx.array]] = []
        tree_flatten(values, destination=leaves)
        arrays = [value for _, value in leaves if isinstance(value, mx.array)]
        evaluated_ids.update(id(value) for value in arrays)
        events.append(dict(name='mx.eval', inclusive_seconds=elapsed, arrays=len(arrays),
                           scalars=sum(value.size for value in arrays)))

    def observed_finite(values: Sequence[tuple[str, mx.array]]) -> None:
        ready = all(id(value) in evaluated_ids for _, value in values)
        started = time.perf_counter()
        native_finite(values)
        events.append(dict(name='finite_many', inclusive_seconds=time.perf_counter() - started,
                           labels=[name for name, _ in values],
                           input_elements=sum(value.size for _, value in values),
                           all_inputs_seen_by_completed_explicit_eval=ready,
                           scope='Includes construction/evaluation of finite flags and bool readback; input readiness is recorded separately.'))
        finite_inputs.extend(values)

    # Wrappers only affect this diagnostic process, and are always restored.
    with ExitStack() as restore:
        for owner, name, wrapper in (
            (mx, 'eval', observed_eval),
            (mx, 'synchronize', measured('mx.synchronize', native_sync)),
            (learning, '_validate_batch', measured('certificate_action_binding_validation', learning._validate_batch)),
            (learning, 'validate_iql_options', measured('static_iql_options_validation', validate_iql_options)),
            (learning, 'apply_update', measured('optimizer_and_ema_applier', apply_update)),
            (model.policy, 'prepare_trajectories', measured('online_prepare_trajectories', model.policy.prepare_trajectories)),
            (learning, 'finite_many', observed_finite),
        ):
            original = getattr(owner, name)
            setattr(owner, name, wrapper)
            restore.callback(setattr, owner, name, original)
        started = time.perf_counter()
        details = update(model, optimizers, [(batch, (certificate,))],
                         stage=options.stage, args=args, ema=ema)
        mx.synchronize()
        update_seconds = time.perf_counter() - started
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for event in events:
        event_name, seconds = event['name'], event['inclusive_seconds']
        if not isinstance(event_name, str) or not isinstance(seconds, float):
            raise TypeError('invalid diagnostic timing row')
        totals[event_name] = totals.get(event_name, 0.) + seconds
        counts[event_name] = counts.get(event_name, 0) + 1
    report['instrumented_update'] = dict(seconds=update_seconds, details=details,
        ema_updates=None if ema is None else ema.update_count, events=events,
        inclusive_seconds_by_name=totals, calls_by_name=counts,
        timing_semantics='Nested inclusive spans, NOT additive: applier includes optimizer/EMA evals; preparation occurs inside objective; eval waits include queued GPU execution. Wrapper overhead and cold pipeline work remain included.')
    if not finite_inputs or not all(math.isfinite(value) for value in details.values()):
        raise ValueError('diagnostic did not observe finite complete-update metrics')

    # Compare already-evaluated bool readback with finite-check arithmetic on
    # already-evaluated actual loss/norm scalars. Neither is a GPU kernel timer.
    flags = [mx.all(mx.isfinite(value)) for _, value in finite_inputs]
    native_eval(flags)
    ready_readback_samples: list[float] = []
    ready_input_check_samples: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        valid = all(bool(flag) for flag in flags)
        ready_readback_samples.append(time.perf_counter() - started)
        if not valid:
            raise ValueError('nonfinite actual checked scalar')
        started = time.perf_counter()
        native_finite(finite_inputs)
        ready_input_check_samples.append(time.perf_counter() - started)
    report['ready_scalar_checks'] = dict(
        labels=[name for name, _ in finite_inputs],
        already_evaluated_bool_readback_samples_seconds=ready_readback_samples,
        already_evaluated_inputs_finite_check_samples_seconds=ready_input_check_samples,
        scope='Same actual loss/norm scalars. Readback flags were evaluated before timing; finite_many creates new reduction flags and can wait for those GPU operations.')

    # This is a real trainable matrix consumed in BF16 by the compute wrapper.
    # The isolated cast timings do NOT attribute casts inside the full graph.
    layer = model.policy.scene_input
    if not isinstance(layer, ComputeLinear) or layer.compute_dtype != mx.bfloat16:
        raise ValueError('diagnostic matrix must actually use BF16 compute')
    master = model.parameter_arrays()['policy.scene_input.weight']
    trainable: list[tuple[str, mx.array]] = []
    tree_flatten(model.trainable_parameters(), destination=trainable)  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
    if not any(name == 'policy.scene_input.weight' for name, _ in trainable):
        raise ValueError('conversion reference matrix is frozen')
    native_eval(master)
    native_sync()
    cast_samples: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        converted = master.astype(mx.bfloat16)
        native_eval(converted)
        cast_samples.append(time.perf_counter() - started)

    def cast_objective(value: mx.array) -> mx.array:
        return value.astype(mx.bfloat16).astype(mx.float32).mean()

    value_gradient = mx.value_and_grad(cast_objective)
    differentiable_samples: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        loss, gradient = value_gradient(master)
        native_eval(loss, gradient)
        differentiable_samples.append(time.perf_counter() - started)
    expected = mx.full(master.shape, 1. / master.size, dtype=mx.float32)
    finite = mx.all(mx.isfinite(gradient))
    matches = mx.allclose(gradient, expected, rtol=.01, atol=0.)
    native_eval(finite, matches)
    if not bool(finite) or not bool(matches):
        raise ValueError('differentiable compute conversion lost its FP32 master gradient')
    report['isolated_conversion_reference'] = dict(parameter='policy.scene_input.weight',
        shape=list(master.shape), scalars=master.size, master_dtype=str(master.dtype),
        compute_dtype=str(layer.compute_dtype), gradient_dtype=str(gradient.dtype),
        cast_eval_samples_seconds=cast_samples,
        cast_mean_value_and_grad_eval_samples_seconds=differentiable_samples,
        finite_gradient=True, expected_gradient_matches_rtol=.01,
        scope='Actual trainable compute matrix, isolated FP32-to-BF16 astype+eval; separate differentiable BF16 cast/backcast/mean objective. Includes allocation/dispatch/wait and cold first-call work, excludes matmul. Not a decomposition or attribution of real-update conversion costs.')
    report['limitations'] = [
        'One cold short44 production-sized update; diagnostic instrumentation changes timing, so compare no speed ratios.',
        'Recorded eval/synchronize durations include host dispatch and queued accelerator work, not pure host overhead.',
        'Explicit Python mx.eval calls are observed; implicit item/bool/float synchronizations elsewhere are not exhaustively intercepted.',
        'Nested inclusive spans cannot be summed or subtracted to isolate optimizer, validation or conversion kernels.',
        'Actual loader next wait has no GPU overlap and uncontrolled filesystem cache; it does not estimate multi-update pipeline throughput.',
        'Isolated cast and differentiable-cast reference timings do not measure every cast in the full update.',
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('performance', 'mc-comparison', 'diagnostic'))
    parser.add_argument('--dataset', type=Path,
                        default=Path('.local/data/replay-traces-merged-20261026'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, default=Path('/private/tmp/autospire-ticket12-evidence'))
    parser.add_argument('--index', type=int, default=3205)
    parser.add_argument('--stage', choices=('bc', 'joint'), default='bc')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--optimizer', choices=('muon', 'adamw'), default='muon')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--code-id', default='working-tree')
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--dotnet', type=Path)
    options = parser.parse_args()
    if not options.workdir.resolve().is_relative_to(Path('/private/tmp')):
        raise ValueError('temporary workdir must live under /private/tmp')
    if options.output.exists():
        raise ValueError('choose a fresh result path')
    options.output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = dict(mode=options.mode, baseline=options.baseline,
        code_id=options.code_id, imported_source_root=str(SOURCE_ROOT), precision=options.precision,
        optimizer=options.optimizer, graph_captured=False, python=platform.python_version(), os=platform.platform(),
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    try:
        if options.mode == 'performance':
            performance(options, report)
        elif options.mode == 'mc-comparison':
            mc_comparison(options, report)
        else:
            diagnostic(options, report)
        report['device_info'] = mx.device_info()
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        options.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        print(options.output, flush=True)


if __name__ == '__main__':
    main()
