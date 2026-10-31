"""Flow development measurements and checkpoint adaptation to shared evaluation."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from monitoring.set_metrics import SetMetrics
from monitoring.terminal import TrainingUI
from policy.action_layout import ProjectionDiagnostics
from policy.contracts import schema_fingerprint
from policy.flow_iql import FlowIQLModel
from policy.mlx_config import MODEL_VERSION
from policy.mlx_flow import endpoint_completion, endpoint_loss, training_noise
from policy.mlx_session import generate_batch
from policy.parameters import parameter_metadata
from training.data.dataset import TraceDataset
from training.data.host_batch import validate_batch
from training.evaluation import evaluation_context
from training.evaluation_workflow import DevelopmentResult, run_checkpoint_evaluation
from training.flow_iql_checkpoint import (
    CHECKPOINT_NAME,
    STAGES,
    WORKFLOW_VERSION,
    _integer,
    _mapping,
    load_checkpoint,
    model_weights,
)
from training.flow_iql_data import bind_data
from training.flow_iql_learning import BoundData, make_target
from training.memory_guard import MemoryGuard
from training.model_setup import configure_model_runtime, model_config
from training.runtime import initialize_runtime


def evaluate(model: FlowIQLModel, args: argparse.Namespace, inputs: TraceDataset,
             data: BoundData, *, check_memory: Callable[[str], None] | None = None,
             on_progress: Callable[[int], None] | None = None) -> dict[str, object]:
    """Teacher-forced history, private endpoint noise and generated complete actions."""
    if type(args.eval_batch_size) is not int or args.eval_batch_size < 1:
        raise ValueError('development evaluation batch size must be positive')
    # Per-decision streams are assigned in source order, before shape grouping.
    # Neither batching nor the generated-action budget changes endpoint noise.
    endpoint_key = mx.random.key(args.seed + 1000000)
    generation_key = mx.random.key(args.seed + 2000000)
    groups: dict[str, dict[str, float]] = {}
    endpoint_sets, decoded_sets = SetMetrics(), SetMetrics()
    decoded_count = positions = candidates = candidate_entities = 0
    was_training = model.training
    try:
        with evaluation_context(model.policy):
            model.eval()
            for completed, index in enumerate(inputs.validation, start=1):
                if check_memory is not None:
                    check_memory('before_development_trajectory')
                certificate = data.certificates[index]
                batch = [inputs.trajectories[index]]
                validate_batch(batch, (certificate,))
                features = model.features(batch, chunk_size=args.gdn_chunk_size, recompute=False)
                values = np.asarray(mx.stack([model.predict_q(features).minimum.astype(mx.float32),
                                              model.predict_v(features).astype(mx.float32)]))
                if not np.isfinite(values).all():
                    raise ValueError('nonfinite development Flow/Q/V values')
                qs, vs = values.tolist()
                positions += features.physical_positions
                for offset in range(0, len(features.decisions), args.eval_batch_size):
                    decisions = features.decisions[offset:offset + args.eval_batch_size]
                    steps = features.steps[offset:offset + args.eval_batch_size]
                    transitions = certificate.transitions[offset:offset + args.eval_batch_size]
                    noises = []
                    for step, decision in zip(steps, decisions, strict=True):
                        assert step.action is not None
                        endpoint_key, draw = mx.random.split(endpoint_key)
                        noises.append(training_noise(decision.layout, step.action, draw))
                    endpoints = model.policy.flow_endpoint_logits_batch(decisions,
                        [noise.categories for noise in noises], [noise.time for noise in noises])
                    losses = mx.stack([endpoint_loss(logits, noise.target, decision.layout,
                        noisy=noise.categories, time=noise.time)
                        for logits, noise, decision in zip(endpoints, noises, decisions, strict=True)])
                    # One host transfer per metric array; no scalar GPU reads in
                    # the label loop or repeated endpoint reductions per group.
                    loss_values = np.asarray(losses).tolist()
                    if not np.isfinite(loss_values).all():
                        raise ValueError('nonfinite development Flow/Q/V values')
                    completions = np.asarray(mx.concatenate([endpoint_completion(endpoint, noise.categories)
                        for endpoint, noise in zip(endpoints, noises, strict=True)])).tolist()
                    decoded = min(len(decisions), max(0, args.eval_action_limit - decoded_count))
                    diagnostics: dict[int, ProjectionDiagnostics] = {}
                    generated: list[tuple[str, ...]] = []
                    if decoded:
                        keys = []
                        for _ in range(decoded):
                            generation_key, draw = mx.random.split(generation_key)
                            keys.append(draw)
                        generated, scores, next_keys = generate_batch(model.policy, decisions[:decoded], keys,
                            sample=False, on_indexed_projection=diagnostics.__setitem__)
                        if not np.isfinite(np.asarray(mx.stack(scores))).all():
                            raise ValueError('nonfinite generated complete-action score')
                        del keys, scores, next_keys
                        decoded_count += decoded
                    slot_offset = 0
                    for local, (transition, step, decision) in enumerate(zip(
                            transitions, steps, decisions, strict=True)):
                        position = offset + local
                        layout = decision.layout
                        candidates += sum(map(len, layout.domains))
                        candidate_entities += len(layout.candidate_references)
                        states = completions[slot_offset:slot_offset + len(layout.roles)]
                        slot_offset += len(layout.roles)
                        correct_slots = sum(actual == target for actual, target in zip(
                            states, layout.target(transition.action), strict=True))
                        if layout.unordered:
                            expected = layout.semantics(transition.action)
                            endpoint_sets.add(frozenset(expected.references), frozenset(
                                ref for ref, selected in zip(layout.candidate_references, states[1:], strict=True)
                                if selected), expected_cancelled=expected.cancelled, predicted_cancelled=states[0] == 1)
                        action = generated[local] if local < decoded else None
                        if action is not None:
                            step.space.command(action, revision=step.space.revision)
                            diagnostic = diagnostics[local]
                            if layout.unordered:
                                expected, actual = layout.semantics(transition.action), layout.semantics(action)
                                decoded_sets.add(frozenset(expected.references), frozenset(actual.references),
                                    expected_cancelled=expected.cancelled, predicted_cancelled=actual.cancelled,
                                    fallback=diagnostic.fallback)
                        labels = ('all', f'scene/{step.array_scene.scene_type}', f'length/{len(transition.action)}',
                                  f'reload/{certificate.metadata.get("source_reload", "unknown")}')
                        for label in labels:
                            row = groups.setdefault(label, dict(count=0., flow_sum=0., q_sum=0., v_sum=0.,
                                decoded=0., correct=0., fallback=0., projected=0., repairs=0., visible_edits=0., td_count=0., td_sum=0., td_squared_sum=0.,
                                endpoint_slots=0., endpoint_correct_slots=0., endpoint_actions=0., endpoint_correct_actions=0.))
                            row['count'] += 1
                            row['flow_sum'] += loss_values[local]
                            row['q_sum'] += qs[position]
                            row['v_sum'] += vs[position]
                            row['endpoint_slots'] += len(layout.roles)
                            row['endpoint_correct_slots'] += correct_slots
                            row['endpoint_actions'] += 1
                            row['endpoint_correct_actions'] += int(correct_slots == len(layout.roles))
                            if transition.td_valid:
                                assert transition.reward is not None
                                bootstrap = (0. if transition.terminated else
                                             vs[transition.next_index] if transition.next_index is not None else None)
                                if bootstrap is None:
                                    raise ValueError('qualified development transition lacks a successor')
                                residual = qs[position] - transition.reward - args.iql_gamma * bootstrap
                                row['td_count'] += 1
                                row['td_sum'] += residual
                                row['td_squared_sum'] += residual * residual
                            if action is not None:
                                row['decoded'] += 1
                                row['projected'] += diagnostic.projected
                                row['fallback'] += diagnostic.fallback
                                row['repairs'] += int(diagnostic.visible_edits > 0)
                                row['visible_edits'] += diagnostic.visible_edits
                                row['correct'] += layout.semantics(action) == layout.semantics(transition.action)
                    del decisions, steps, transitions, endpoints, noises, losses, step, decision
                del features, batch
                if check_memory is not None:
                    check_memory('after_development_trajectory')
                if on_progress is not None:
                    on_progress(completed)
        result = {}
        for label, row in groups.items():
            result[label] = dict(decisions=int(row['count']),
                unweighted_flow_loss=row['flow_sum'] / row['count'],
                q_mean=row['q_sum'] / row['count'], v_mean=row['v_sum'] / row['count'],
                decoded_actions=int(row['decoded']), correct_actions=int(row['correct']),
                complete_action_match=(row['correct'] / row['decoded'] if row['decoded'] else None),
                fallback_count=int(row['fallback']), projection_count=int(row['decoded']),
                projected_action_count=int(row['projected']), carry_over_repair_count=int(row['repairs']),
                visible_edit_count=int(row['visible_edits']), td_count=int(row['td_count']),
                td_rmse=((row['td_squared_sum'] / row['td_count']) ** .5 if row['td_count'] else None),
                td_bias=(row['td_sum'] / row['td_count'] if row['td_count'] else None),
                denoising_endpoint_slot_accuracy=row['endpoint_correct_slots'] / row['endpoint_slots'],
                denoising_endpoint_action_accuracy=row['endpoint_correct_actions'] / row['endpoint_actions'])
        return dict(groups=result, decoded_action_limit=args.eval_action_limit,
                    trace_positions=positions, trajectories=len(inputs.validation), candidate_states=candidates,
                    candidate_entities=candidate_entities, scenes=sum(len(data.certificates[index].transitions)
                        for index in inputs.validation),
                    **endpoint_sets.result('endpoint_set', include_fallback=False),
                    **decoded_sets.result('decoded_set'),
                    conditioning='demonstrated history; generated complete current action')
    finally:
        model.train(was_training)


def development_result(report: dict[str, object], *, trained_values: bool) -> DevelopmentResult:
    """Publish common action semantics while keeping Flow loss distinct from AR CE."""
    groups = _mapping(report['groups'])
    all_metrics = _mapping(groups['all']) if 'all' in groups else {}
    metrics = {name: float(value) for name, value in all_metrics.items()
               if name in ('decisions', 'decoded_actions', 'correct_actions', 'fallback_count',
                           'projection_count', 'projected_action_count', 'carry_over_repair_count', 'visible_edit_count')
               and isinstance(value, (int, float))}
    loss = all_metrics.get('unweighted_flow_loss')
    if isinstance(loss, (float, int)):
        metrics['flow_loss'] = float(loss)
    accuracy = all_metrics.get('complete_action_match')
    if metrics.get('decoded_actions', 0) == metrics.get('decisions', 0):
        if isinstance(accuracy, (float, int)):
            metrics['decoded_action_accuracy'] = float(accuracy)
    else:
        metrics['sampled_decoded_actions'] = metrics.pop('decoded_actions', 0.)
        metrics['sampled_correct_actions'] = metrics.pop('correct_actions', 0.)
        if isinstance(accuracy, (float, int)):
            metrics['sampled_decoded_action_accuracy'] = float(accuracy)
    if trained_values:
        metrics.update({name: float(value) for name, value in all_metrics.items()
                        if name in ('q_mean', 'v_mean', 'td_count', 'td_rmse', 'td_bias')
                        and isinstance(value, (float, int))})
    metrics.update({name: float(value) for name, value in report.items()
                    if name.startswith(('endpoint_set_', 'decoded_set_')) and isinstance(value, (int, float))})
    metrics.update({name: float(value) for name, value in all_metrics.items()
                    if name.startswith('denoising_endpoint_') and isinstance(value, (int, float))})
    return DevelopmentResult(metrics, report)


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
                        memory_guard: MemoryGuard | None = None,
                        run_hashes: Sequence[str] | None = None) -> int:
    """Restore checkpoint identity and run the requested evaluation mode."""
    from training.memory_protection import MemoryProtection

    path = (args.output / 'checkpoints' / CHECKPOINT_NAME
            if args.checkpoint is None or str(args.checkpoint) == 'latest' else Path(args.checkpoint))
    state = load_checkpoint(path)
    signature = _mapping(state.get('signature'))
    config = model_config(args)
    if (state.get('version') != WORKFLOW_VERSION or signature.get('dataset') != inputs.fingerprint
            or signature.get('model_version') != MODEL_VERSION
            or signature.get('schema') != schema_fingerprint()
            or signature.get('model') != asdict(config)
            or signature.get('vocabulary') != inputs.vocabulary.fingerprint()):
        raise ValueError('incompatible Flow/IQL evaluation checkpoint or data/model identity')
    initialize_runtime(args)
    model = FlowIQLModel(inputs.vocabulary, config, seed=args.seed + 1)
    configure_model_runtime(model, args)
    model.load_weights(model_weights(state['model'], model), strict=True)
    step = _integer(state['global_updates'])
    stage = state['stage']
    stage_index = (*STAGES, 'complete').index(stage) if isinstance(stage, str) else -1
    if stage_index < 0:
        raise ValueError('invalid Flow/IQL checkpoint stage')
    stage_epochs = _mapping(_mapping(signature['training'])['stages'])
    epochs = [_integer(stage_epochs[f'{name}_epochs']) for name in STAGES]
    epoch = sum(epochs[:stage_index]) + _integer(state['epoch'])
    if stage_index < len(STAGES) and _integer(state['update_index']):
        epoch += 1
    trained_values = stage_index > 1 or (stage == 'mc' and bool(state['epoch'] or state['update_index']))
    model.set_stage(stage if stage in STAGES else 'joint')
    target = None
    if stage_index >= 2 and not args.evaluate_games:
        target = make_target(model, args)
        configure_model_runtime(target.target, args)
        saved_target = _mapping(state['ema'])
        target.target.load_weights(model_weights(saved_target['parameters'], target.target), strict=True)
        target.restore_metadata(saved_target['metadata'])
    parameters = parameter_metadata(model, target=None if target is None else target.target)
    del state
    protection = MemoryProtection(args, ui, args.output, guard=memory_guard)

    def check_memory(boundary: str) -> None:
        protection.check(step, boundary)

    data = (bind_data(args, inputs, run_hashes=run_hashes)
            if inputs.validation and not args.evaluate_games else None)
    evaluation_args = argparse.Namespace(**vars(args))
    # Independent verification follows the legacy full-development-set contract.
    # The configured limit remains a training-time diagnostic budget.
    if data is not None:
        evaluation_args.eval_action_limit = sum(len(data.certificates[index].transitions) for index in inputs.validation)

    def development() -> DevelopmentResult:
        assert data is not None
        return development_result(evaluate(model, evaluation_args, inputs, data,
                                           check_memory=check_memory, on_progress=ui.update),
                                  trained_values=trained_values)

    return run_checkpoint_evaluation(
        evaluation_args, ui, policy=model.policy, checkpoint=Path(path), global_step=step, epoch=epoch,
        mode='games' if args.evaluate_games else 'development',
        development=development if data is not None else None, check_memory=check_memory,
        development_binding=(dict(dataset=inputs.fingerprint, validation=inputs.validation,
                                  sidecar=data.sidecar_identity) if data is not None else None),
        total_parameters=_integer(parameters['total_parameters']), parameter_details=parameters,
        development_total=len(inputs.validation))
