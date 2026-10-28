"""Shared Flow/IQL model, optimizer updates, and development evaluation.

Targets run first without gradients. Each update shares online Scene/Trace
features and normalizes tasks over the complete optimizer-update group.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from policy.flow_policy import DecisionFeatures
from policy.iql import QTargetEMA, TwinQHead, TwinQPrediction, iql_losses, mc_losses
from policy.scene_trace import PolicyStep, SceneTraceConfig, SceneTracePolicy
from training.config import effective_compile_targets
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
    endpoint_slots = endpoint_actions = 0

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
                accumulate('denoising_endpoint_correct_slots', flow.endpoint_correct_slots)
                accumulate('denoising_endpoint_correct_actions', flow.endpoint_correct_actions)
                endpoint_slots += flow.endpoint_slot_count
                endpoint_actions += flow.endpoint_action_count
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
    if stage != 'mc':
        details['denoising_endpoint_slots'] = float(endpoint_slots)
        details['denoising_endpoint_actions'] = float(endpoint_actions)
        if endpoint_slots:
            details['denoising_endpoint_slot_accuracy'] = (
                details['denoising_endpoint_correct_slots'] / endpoint_slots)
        if endpoint_actions:
            details['denoising_endpoint_action_accuracy'] = (
                details['denoising_endpoint_correct_actions'] / endpoint_actions)
    if stage == 'joint':
        details['td_rmse'] = (details['td_squared_sum'] / max(details['q_count'], 1.)) ** .5
        details['td_bias'] = details['td_signed_sum'] / max(details['q_count'], 1.)
    for group, count in group_counts.items():
        for name in ('q', 'v'):
            details[f'scale/{group}/{name}'] /= count
    return details
