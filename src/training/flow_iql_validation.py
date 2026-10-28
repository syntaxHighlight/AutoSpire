"""Flow development measurements and checkpoint adaptation to shared evaluation."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor

from monitoring.terminal import TrainingUI
from policy.flow_policy import decode_flow_actions
from training.data.dataset import TraceDataset
from training.evaluation_workflow import DevelopmentResult, run_checkpoint_evaluation
from training.flow_iql_checkpoint import (
    STAGES,
    WORKFLOW_VERSION,
    _integer,
    _mapping,
    load_checkpoint,
)
from training.flow_iql_data import bind_data
from training.flow_iql_learning import BoundData, FlowIQLModel, _validate_batch
from training.memory_guard import MemoryGuard
from training.model_setup import configure_model_runtime, model_config


@torch.no_grad()
def evaluate(model: FlowIQLModel, args: argparse.Namespace, inputs: TraceDataset,
             data: BoundData, *, check_memory: Callable[[str], None] | None = None,
             on_progress: Callable[[int], None] | None = None) -> dict[str, object]:
    """All dev endpoint losses/scales and bounded full-action decoding.

    Histories are demonstrations; the current complete action is generated
    without its label. A private CPU stream fixes noise across evaluations and
    leaves training CPU/device/Flow random streams unchanged.
    ``on_progress`` receives the completed trajectory count after each release.
    """
    generator = torch.Generator().manual_seed(args.seed + 1000000)
    was_training = model.training
    groups: dict[str, dict[str, float]] = {}
    decoded_count = 0
    model.eval()
    try:
        for completed, index in enumerate(inputs.validation, start=1):
            if check_memory is not None:
                check_memory('before_development_trajectory')
            certificate = data.certificates[index]
            batch = [inputs.trajectories[index]]
            _validate_batch(batch, (certificate,))
            with torch.autocast(model.policy.device.type, dtype=torch.bfloat16,
                                enabled=args.precision == 'bf16'):
                features = model.features(batch)
                flow = model.policy.flow_supervision(features, generator=generator)
                q = model.predict_q(features)
                values: Tensor = model.policy.value_head(features.states).float()
                count = max(0, min(len(features.locations), args.eval_action_limit - decoded_count))
                decoded = decode_flow_actions(
                    model.policy, features.memory, features.scenes[:count], features.states[:count],
                    sample=False, generators=[generator] * count) if count else None
            numbers = torch.stack((flow.per_action_loss.float(), q.minimum.float(), values)).cpu()
            if not bool(torch.isfinite(numbers).all()):
                raise ValueError('nonfinite development Flow/Q/V values')
            losses, qs, vs = numbers.tolist()
            scene_types = features.memory.scene_types
            for position, transition in enumerate(certificate.transitions):
                scene = scene_types[features.scenes[position]] if scene_types is not None else 'unknown'
                labels = ('all', f'scene/{scene}', f'length/{len(transition.action)}',
                          f'reload/{certificate.metadata.get("source_reload", "unknown")}')
                for label in labels:
                    row = groups.setdefault(label, dict(count=0., flow_sum=0., q_sum=0., v_sum=0.,
                        decoded=0., correct=0., fallback=0., td_count=0., td_sum=0., td_squared_sum=0.))
                    row['count'] += 1
                    row['flow_sum'] += losses[position]
                    row['q_sum'] += qs[position]
                    row['v_sum'] += vs[position]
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
                    if decoded is not None and position < count:
                        row['decoded'] += 1
                        row['correct'] += decoded.actions[position] == transition.action
                        row['fallback'] += decoded.fallbacks[position]
            decoded_count += count
            # No device outputs or trajectory batch remain live when reclaiming.
            del features, flow, q, values, numbers, decoded, batch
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
                fallback_count=int(row['fallback']), td_count=int(row['td_count']),
                td_rmse=((row['td_squared_sum'] / row['td_count']) ** .5 if row['td_count'] else None),
                td_bias=(row['td_sum'] / row['td_count'] if row['td_count'] else None))
        return dict(groups=result, decoded_action_limit=args.eval_action_limit,
                    conditioning='demonstrated history; generated complete current action')
    finally:
        model.train(was_training)


def development_result(report: dict[str, object], *, trained_values: bool) -> DevelopmentResult:
    """Publish common action semantics while keeping Flow loss distinct from AR CE."""
    groups = _mapping(report['groups'])
    all_metrics = _mapping(groups['all']) if 'all' in groups else {}
    metrics = {name: float(value) for name, value in all_metrics.items()
               if name in ('decisions', 'decoded_actions', 'correct_actions', 'fallback_count')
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
    return DevelopmentResult(metrics, report)


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
                        memory_guard: MemoryGuard | None = None,
                        run_hashes: Sequence[str] | None = None) -> int:
    """Restore Flow-specific state, then use the common two-part evaluation workflow."""
    from training.memory_protection import MemoryProtection

    path = args.checkpoint or args.output / 'checkpoints' / 'flow-iql-latest.pt'
    state = load_checkpoint(path)
    signature = _mapping(state.get('signature'))
    config = model_config(args, inputs.vocabulary)
    if (state.get('version') != WORKFLOW_VERSION or signature.get('dataset') != inputs.fingerprint
            or signature.get('model') != config.to_dict()):
        raise ValueError('incompatible Flow/IQL evaluation checkpoint or data/model identity')
    torch.set_num_threads(args.threads)
    model = FlowIQLModel(config).to(args.device)
    model.load_state_dict(_mapping(state['model']))
    configure_model_runtime(model.policy, args)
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
    del state
    protection = MemoryProtection(args, ui, args.output, guard=memory_guard)

    def check_memory(boundary: str) -> None:
        protection.check(step, boundary)

    data = bind_data(args, inputs, run_hashes=run_hashes) if inputs.validation else None
    evaluation_args = argparse.Namespace(**vars(args))
    # Independent verification follows the legacy full-development-set contract.
    # The configured limit remains a training-time diagnostic budget.
    if data is not None:
        evaluation_args.eval_action_limit = sum(data.lengths[index] for index in inputs.validation)

    def development() -> DevelopmentResult:
        assert data is not None
        return development_result(evaluate(model, evaluation_args, inputs, data,
                                           check_memory=check_memory, on_progress=ui.update),
                                  trained_values=trained_values)

    return run_checkpoint_evaluation(
        evaluation_args, ui, policy=model.policy, checkpoint=Path(path), global_step=step, epoch=epoch,
        development=development if data is not None else None, check_memory=check_memory,
        development_binding=dict(dataset=inputs.fingerprint, validation=inputs.validation,
                                 sidecar=data.sidecar_identity if data is not None else None),
        total_parameters=sum(parameter.numel() for parameter in model.parameters()),
        development_total=len(inputs.validation))
