"""Shared Flow/IQL model, optimizer updates, and development evaluation.

Targets run first without gradients. Each update shares online Scene/Trace
features and normalizes tasks over the complete optimizer-update group.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from policy.flow_policy import DecisionFeatures, decode_flow_actions
from policy.iql import QTargetEMA, TwinQHead, TwinQPrediction, iql_losses, mc_losses
from policy.scene_trace import PolicyStep, SceneTraceConfig, SceneTracePolicy
from training.config import effective_compile_targets
from training.data.dataset import TraceDataset
from training.data.transitions import CertifiedTrajectory
from training.model_setup import configure_model_runtime

Q_MODULE_PATHS = (
    'policy.scene', 'policy.scene_to_trace', 'policy.trace', 'policy.action_encoder',
    'policy.decision_fusion', 'policy.crystal_encoder', 'policy.action_head.operations',
    'policy.action_head.objects', 'policy.crystal_head.tools', 'policy.crystal_head.roles',
    'policy.crystal_head.coordinate', 'policy.q_action_encoder', 'q_head',
)


class FlowIQLModel(nn.Module):
    """One trainable policy backbone, with independent complete-action twin Q."""

    def __init__(self, config: SceneTraceConfig) -> None:
        super().__init__()
        if config.action_mode != 'flow':
            raise ValueError('Flow/IQL requires a Flow policy')
        self.policy = SceneTracePolicy(config)
        self.q_head = TwinQHead(config.trace_dimension, config.trace_dimension,
                               hidden_dimension=config.effective_value_head_dimension)

    def features(self, batch: Sequence[tuple[PolicyStep, ...]]) -> DecisionFeatures:
        return self.policy.decision_features(self.policy.encode(batch))

    def predict_q(self, features: DecisionFeatures) -> TwinQPrediction:
        result: TwinQPrediction = self.q_head(features.states, self.policy.encode_current_actions(features))
        return result

    def set_stage(self, stage: str) -> None:
        self.requires_grad_(stage != 'mc')
        if stage == 'mc':
            self.q_head.requires_grad_(True)
            self.policy.value_head.requires_grad_(True)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(True)
        elif stage == 'bc':
            self.q_head.requires_grad_(False)
            self.policy.value_head.requires_grad_(False)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(False)
        elif stage != 'joint':
            raise ValueError('unknown Flow/IQL stage')
        self.train()


def make_target(model: FlowIQLModel, args: argparse.Namespace) -> QTargetEMA[FlowIQLModel]:
    ema = QTargetEMA(model, factory=lambda: FlowIQLModel(model.policy.policy_config),
                     module_paths=Q_MODULE_PATHS, parameter_names=('policy.start_action',),
                     rate=args.iql_ema_rate)
    runtime = argparse.Namespace(**vars(args))
    # The target has no Flow head. Compile only its Scene/history/Q-action paths,
    # never a query closure attached to the online policy or a removed readout.
    runtime.compile_targets = [name for name in effective_compile_targets(args) if name != 'query_head']
    runtime.compile_query_head = False
    configure_model_runtime(ema.target.policy, runtime)
    return ema


@dataclass(frozen=True)
class BoundData:
    certificates: tuple[CertifiedTrajectory, ...]
    sidecar_identity: str
    lengths: dict[int, int]


def _validate_batch(batch: Sequence[tuple[PolicyStep, ...]],
                    certificates: Sequence[CertifiedTrajectory]) -> None:
    for steps, certificate in zip(batch, certificates, strict=True):
        decisions = [step for step in steps if not step.space.terminal]
        if (len(decisions) != len(certificate.transitions)
                or any(step.action != transition.action for step, transition in
                       zip(decisions, certificate.transitions, strict=True))):
            raise ValueError(f'complete-action transition binding differs: {certificate.run_hash}')


def update(
    model: FlowIQLModel, optimizers: Sequence[torch.optim.Optimizer],
    batches: Sequence[tuple[list[tuple[PolicyStep, ...]], tuple[CertifiedTrajectory, ...]]], *,
    stage: str, args: argparse.Namespace, generator: torch.Generator,
    ema: QTargetEMA[FlowIQLModel] | None,
) -> dict[str, float]:
    """One online update over a bounded group, with independent task denominators."""
    counts = dict(flow=0, q=0, v=0)
    for batch, certificates in batches:
        _validate_batch(batch, certificates)
        counts['flow'] += sum(len(c.transitions) for c in certificates)
        value_count = (sum(c.mc_returns is not None for c in certificates) if stage == 'mc' else
                       sum(t.td_valid for c in certificates for t in c.transitions))
        counts['q'] += value_count
        counts['v'] += value_count
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    totals: dict[str, Tensor] = {}
    group_counts: dict[str, int] = {}

    def accumulate(name: str, value: Tensor) -> None:
        totals[name] = totals.get(name, value.new_zeros(())) + value.detach()

    for batch, certificates in batches:
        target_q: TwinQPrediction | None = None
        with torch.autocast(model.policy.device.type, dtype=torch.bfloat16,
                            enabled=args.precision == 'bf16'):
            if stage == 'joint':
                if ema is None:
                    raise ValueError('joint IQL requires a synchronized Q target')
                # Release the complete target forward before constructing any
                # online graph. Only detached Q labels survive this scope.
                with torch.no_grad():
                    target_features = ema.target.features(batch)
                    target_q = ema.target.predict_q(target_features)
                    del target_features
            features = model.features(batch)
            weights: Tensor | None = None
            loss: Tensor | None = None
            if stage != 'bc':
                q = model.predict_q(features)
                minimum = q.minimum.detach().float()
                values: Tensor = model.policy.value_head(features.states).float()
                if not bool(torch.isfinite(torch.stack((q.q1.float(), q.q2.float(), values))).all()):
                    raise ValueError('nonfinite online Q/V predictions')
                transitions = [t for certificate in certificates for t in certificate.transitions]
                device = values.device
                if stage == 'mc':
                    returns = [value for certificate in certificates
                               for value in (certificate.mc_returns or (0.,) * len(certificate.transitions))]
                    valid = [certificate.mc_returns is not None for certificate in certificates
                             for _ in certificate.transitions]
                    lengths = [len(certificate.transitions) for certificate in certificates
                               for _ in certificate.transitions]
                    mc = mc_losses(q.q1, q.q2, values, values.new_tensor(returns),
                                   valid=torch.tensor(valid, dtype=torch.bool, device=device),
                                   trajectory_lengths=torch.tensor(lengths, device=device))
                    q_term, v_term = mc.q, mc.v
                else:
                    assert target_q is not None
                    next_positions: list[int] = []
                    offset = 0
                    for certificate in certificates:
                        next_positions.extend(offset + (t.next_index or 0) for t in certificate.transitions)
                        offset += len(certificate.transitions)
                    iql = iql_losses(
                        q.q1, q.q2, values,
                        rewards=values.new_tensor([t.reward if t.reward is not None else 0. for t in transitions]),
                        next_values=values.detach()[torch.tensor(next_positions, device=device)],
                        target_q1=target_q.q1, target_q2=target_q.q2,
                        td_valid=torch.tensor([t.td_valid for t in transitions], device=device),
                        terminated=torch.tensor([t.terminated for t in transitions], device=device),
                        has_successor=torch.tensor([t.next_index is not None for t in transitions], device=device),
                        tau=args.iql_tau, gamma=args.iql_gamma,
                        temperature=args.advantage_temperature,
                        advantage_min=args.advantage_min_weight, advantage_max=args.advantage_max_weight,
                    )
                    q_term, v_term = iql.q, iql.v
                    weights = iql.advantage_weights
                    accumulate('weight_sum', weights.sum())
                    accumulate('unit_weight_fallback', (~iql.valid).sum())
                    residual = minimum[iql.valid] - iql.td_targets[iql.valid]
                    accumulate('td_squared_sum', residual.square().sum())
                    accumulate('td_signed_sum', residual.sum())
                loss = (args.q_loss_weight * q_term.mean(counts['q'])
                        + args.value_loss_weight * v_term.mean(counts['v']))
                accumulate('q_sum', q_term.loss_sum)
                accumulate('v_sum', v_term.loss_sum)
                # Scale/drift diagnostics use pre-update values, including rows
                # lacking anchors; a small residual alone is not policy evidence.
                scenes = features.memory.scene_types
                flat = 0
                groups: dict[str, list[int]] = {}
                for certificate in certificates:
                    for transition in certificate.transitions:
                        scene = scenes[features.scenes[flat]] if scenes is not None else 'unknown'
                        length = len(transition.action)
                        reload = certificate.metadata.get('source_reload', 'unknown')
                        for group in (f'scene/{scene}', f'length/{length}', f'reload/{reload}'):
                            groups.setdefault(group, []).append(flat)
                        flat += 1
                for group, positions in groups.items():
                    group_counts[group] = group_counts.get(group, 0) + len(positions)
                    indices = torch.tensor(positions, device=device)
                    accumulate(f'scale/{group}/q', minimum[indices].sum())
                    accumulate(f'scale/{group}/v', values[indices].sum())
            if stage != 'mc':
                flow = model.policy.flow_supervision(features, action_weights=weights, generator=generator)
                flow_loss = args.flow_loss_weight * flow.loss_sum / counts['flow']
                loss = flow_loss if loss is None else loss + flow_loss
                accumulate('flow_sum', flow.loss_sum)
                accumulate('unweighted_flow_sum', flow.unweighted_loss_sum)
                accumulate('slots', features.states.new_tensor(flow.slot_count))
            assert loss is not None
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite combined Flow/IQL loss')
        torch.autograd.backward(loss)
        del features, loss
    parameters = [p for p in model.parameters() if p.requires_grad]
    shared = [p.grad.detach().float().norm() for name, p in model.policy.named_parameters()
              if p.grad is not None and not name.startswith(('flow_head.', 'value_head.', 'q_action_encoder.'))]
    shared_norm = torch.stack(shared).norm() if shared else torch.zeros(())
    norm = nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    for optimizer in optimizers:
        optimizer.step()
    if stage == 'joint':
        assert ema is not None
        ema.update(model, optimizer_step_succeeded=True)
    names = list(totals)
    numbers = torch.stack([totals[name].float() for name in names]).cpu().tolist() if names else []
    details = dict(zip(names, numbers, strict=True))
    details.update(flow_count=float(counts['flow']) if stage != 'mc' else 0.,
                   q_count=float(counts['q']) if stage != 'bc' else 0.,
                   v_count=float(counts['v']) if stage != 'bc' else 0.,
                   grad_norm=float(norm), shared_grad_norm=float(shared_norm))
    for name in ('q', 'v'):
        details[name + '_loss'] = details.get(name + '_sum', 0.) / max(details[name + '_count'], 1.)
    for name in ('flow', 'unweighted_flow'):
        details[name + '_loss'] = details.get(name + '_sum', 0.) / max(details['flow_count'], 1.)
    if stage == 'joint':
        details['td_rmse'] = (details['td_squared_sum'] / max(details['q_count'], 1.)) ** .5
        details['td_bias'] = details['td_signed_sum'] / max(details['q_count'], 1.)
    for group, count in group_counts.items():
        for name in ('q', 'v'):
            details[f'scale/{group}/{name}'] /= count
    return details


@torch.no_grad()
def evaluate(model: FlowIQLModel, args: argparse.Namespace, inputs: TraceDataset,
             data: BoundData, *, check_memory: Callable[[str], None] | None = None) -> dict[str, object]:
    """All dev endpoint losses/scales and bounded full-action decoding.

    Histories are demonstrations; the current complete action is generated
    without its label. A private CPU stream fixes noise across evaluations and
    leaves training CPU/device/Flow random streams unchanged.
    """
    generator = torch.Generator().manual_seed(args.seed + 1000000)
    was_training = model.training
    groups: dict[str, dict[str, float]] = {}
    decoded_count = 0
    model.eval()
    try:
        for index in inputs.validation:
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


