"""Certified MLX BC/MC/IQL updates at the existing staged training seam.

Every microbatch computes one online Scene/Trace. Additive task numerators use
whole-update denominators; target features are evaluated independently first.
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.utils import value_and_grad
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_map

from game.observation import ProtocolError
from monitoring.set_metrics import SetMetrics
from policy.flow_iql import Q_MODULE_PATHS as Q_MODULE_PATHS
from policy.flow_iql import FlowIQLModel as FlowIQLModel
from policy.flow_iql import SupervisionArrays
from policy.iql import (
    QTargetEMA,
    TwinQPrediction,
    finite_many,
    iql_losses,
    mc_losses,
    validate_iql_options,
)
from policy.mlx_execution import execution_for
from policy.mlx_flow import FlowNoise, endpoint_loss, training_noise
from policy.mlx_model import PreparedDecision
from training.data.transitions import CertifiedTrajectory
from training.mlx_learning import _observe_endpoint
from training.mlx_updates import apply_update


def make_target(model: FlowIQLModel, args: argparse.Namespace) -> QTargetEMA[FlowIQLModel]:
    return model.make_q_target(rate=args.iql_ema_rate)


@dataclass(frozen=True)
class BoundData:
    certificates: tuple[CertifiedTrajectory, ...]
    sidecar_identity: str
    lengths: dict[int, int]


@dataclass(frozen=True)
class _Batch:
    trajectories: tuple[tuple[PreparedDecision, ...], ...]
    noises: tuple[FlowNoise, ...]
    rewards: mx.array
    next_indices: mx.array
    td_valid: mx.array
    terminated: mx.array
    has_successor: mx.array
    returns: mx.array
    mc_valid: mx.array
    lengths: mx.array
    value_count: int
    mc_valid_count: int
    metric_indices: dict[str, mx.array]


def _bounded_batch_gradient(model: FlowIQLModel, batch: _Batch, *, stage: str,
                            args: argparse.Namespace, ema: QTargetEMA[FlowIQLModel] | None,
                            flow_count: int, value_count: int
                            ) -> tuple[tuple[mx.array, dict[str, mx.array]], dict[str, object]]:
    """Prepare transport arrays, run one full forward/backward, then decode diagnostics."""
    prepared = model.policy.prepare_array_trajectory(batch.trajectories)
    groups = () if stage == 'mc' else model.policy.prepare_array_flow(prepared, batch.noises)
    size = prepared.inputs[3][4].shape[0]

    def padded(value: mx.array, *, fill: int = 0) -> mx.array:
        return mx.pad(value, [(0, size - value.shape[0])], constant_values=fill)

    target1 = target2 = mx.zeros((size,), dtype=mx.float32)
    if stage == 'joint':
        assert ema is not None
        ema.target.policy.set_graph_options(model.policy.graph_chunk_size, False)
        target1, target2 = ema.target.bounded_target_q(prepared)
        mx.eval(target1, target2)
    options = mx.array([args.iql_tau, args.iql_gamma, args.advantage_temperature,
        args.advantage_min_weight, args.advantage_max_weight,
        args.q_loss_weight, args.value_loss_weight, args.flow_loss_weight], dtype=mx.float32)
    supervision: SupervisionArrays = (padded(batch.rewards), padded(batch.next_indices),
        padded(batch.td_valid), padded(batch.terminated), padded(batch.has_successor),
        padded(batch.returns), padded(batch.mc_valid), padded(batch.lengths, fill=1),
        target1, target2, mx.array([flow_count, value_count], dtype=mx.float32), options,
        mx.array({'bc': 0, 'mc': 1, 'joint': 2}[stage]))
    (loss, auxiliary), gradients = model.bounded_gradient(prepared,
        tuple(group.inputs for group in groups), supervision, stage=stage)
    statistics = auxiliary[:8]
    values = (auxiliary[8:8 + size], auxiliary[8 + size:8 + 2 * size])
    packed = []
    offset = 8 + 2 * size
    for flow_group in groups:
        shape = flow_group.inputs[2][2].shape
        count = math.prod(shape)
        packed.append(auxiliary[offset:offset + count].reshape(shape))
        offset += count
    packed_logits = tuple(packed)
    details: dict[str, mx.array] = {}
    if stage != 'bc':
        details.update(q_sum=statistics[0], v_sum=statistics[1])
        q, v = values
        for group, indices in batch.metric_indices.items():
            details[f'scale/{group}/q'] = q[indices].sum()
            details[f'scale/{group}/v'] = v[indices].sum()
    if stage == 'joint':
        details.update(weight_sum=statistics[4], unit_weight_fallback=statistics[5],
                       td_squared_sum=statistics[6], td_signed_sum=statistics[7])
    if stage != 'mc':
        details.update(flow_sum=statistics[2], unweighted_flow_sum=statistics[3])
        logits = model.policy.unpack_flow_arrays(groups, packed_logits, len(prepared.steps))
        details.update((f'endpoint/{index}', row) for index, row in enumerate(logits))
    return (loss, details), gradients


def _validate_batch(batch: Sequence[Sequence[object]],
                    certificates: Sequence[CertifiedTrajectory]) -> None:
    for steps, certificate in zip(batch, certificates, strict=True):
        decisions = [step for step in steps if not getattr(getattr(step, 'space', None), 'terminal', False)]
        if (len(decisions) != len(certificate.transitions)
                or any(getattr(step, 'action', None) != transition.action for step, transition in
                       zip(decisions, certificate.transitions, strict=True))):
            raise ValueError(f'complete-action transition binding differs: {certificate.run_hash}')
        for index, transition in enumerate(certificate.transitions):
            if (transition.decision_index != index or transition.next_index is not None
                    and transition.next_index != index + 1 or transition.next_index is not None
                    and transition.next_index >= len(decisions)):
                raise ValueError('certified successor differs from trajectory decision positions')
        if certificate.mc_returns is not None and len(certificate.mc_returns) != len(decisions):
            raise ValueError('MC returns differ from certified decisions')


def update(model: FlowIQLModel, optimizers: Sequence[Optimizer],
           batches: Sequence[tuple[Sequence[Sequence[object]], tuple[CertifiedTrajectory, ...]]], *,
           stage: str, args: argparse.Namespace, ema: QTargetEMA[FlowIQLModel] | None,
           generator: object | None = None) -> dict[str, float]:
    """One update after stage preparation; failures require checkpoint recovery."""
    if generator is not None:
        raise ValueError('MLX updates use the checkpointed policy training key')
    if stage not in {'bc', 'mc', 'joint'}:
        raise ValueError('unknown Flow/IQL stage')
    if len(optimizers) != 1 or not isinstance(optimizers[0], Optimizer):
        raise ValueError('MLX Flow/IQL requires one optimizer with unique parameter ownership')
    if stage == 'joint' and ema is None:
        raise ValueError('joint IQL requires a synchronized Q target')
    validate_iql_options(tau=args.iql_tau, gamma=args.iql_gamma,
        temperature=args.advantage_temperature, advantage_min=args.advantage_min_weight,
        advantage_max=args.advantage_max_weight)
    key = model.policy.training_key
    prepared = []
    flow_count = value_count = trajectories_count = positions = candidate_states = 0
    for raw_batch, certificates in batches:
        _validate_batch(raw_batch, certificates)
        rows = model.policy.prepare_trajectories(raw_batch)
        noises = []
        for trajectory in rows:
            trajectories_count += 1
            positions += 2 * len(trajectory) - 1
            for step in trajectory:
                if step.action is None:
                    raise ProtocolError('Flow/IQL requires every complete action, including the tail')
                flow_count += 1
                candidate_states += sum(map(len, model.policy.action_layout(step).domains))
                if stage != 'mc':
                    key, draw = mx.random.split(key)
                    noises.append(training_noise(model.policy.action_layout(step), step.action, draw))
        batch_count = (sum(c.mc_returns is not None for c in certificates) if stage == 'mc'
                       else sum(t.td_valid and (t.terminated or t.next_index is not None)
                                for c in certificates for t in c.transitions))
        value_count += batch_count
        transitions = [t for certificate in certificates for t in certificate.transitions]
        next_indices: list[int] = []
        offset = 0
        groups: dict[str, list[int]] = {}
        for certificate, trajectory in zip(certificates, rows, strict=True):
            next_indices.extend(offset + (t.next_index or 0) for t in certificate.transitions)
            for index, step in enumerate(trajectory, offset):
                for group in (f'scene/{step.array_scene.scene_type}', f'length/{len(step.action or ())}',
                              f'reload/{certificate.metadata.get("source_reload", "unknown")}'):
                    groups.setdefault(group, []).append(index)
            offset += len(certificate.transitions)
        prepared.append(_Batch(rows, tuple(noises),
            mx.array([t.reward if t.reward is not None else float('nan') for t in transitions]),
            mx.array(next_indices), mx.array([t.td_valid for t in transitions]),
            mx.array([t.terminated for t in transitions]),
            mx.array([t.next_index is not None for t in transitions]),
            mx.array([value for c in certificates for value in
                      (c.mc_returns or (0.,) * len(c.transitions))]),
            mx.array([c.mc_returns is not None for c in certificates for _ in c.transitions]),
            mx.array([len(c.transitions) for c in certificates for _ in c.transitions]),
            batch_count, sum(len(c.transitions) for c in certificates if c.mc_returns is not None),
            {name: mx.array(indices) for name, indices in groups.items()}))
    if not flow_count:
        raise ValueError('Flow/IQL update requires at least one real decision')
    if stage == 'mc' and not value_count:
        raise ValueError('MC update requires a certified closed trajectory')
    totals: dict[str, mx.array] = {}
    group_counts: dict[str, int] = {}
    endpoint_sets = SetMetrics()
    accumulated = None
    total_loss = mx.array(0., dtype=mx.float32)
    chunk_size = getattr(args, 'gdn_chunk_size', 64)
    recompute = getattr(args, 'recompute', True)
    model.policy.set_graph_options(chunk_size, recompute)
    execution = execution_for(model)
    bounded_graph = execution is not None and execution.mode != 'off'
    for batch in prepared:
        if bounded_graph:
            (loss, details), gradients = _bounded_batch_gradient(model, batch, stage=stage,
                args=args, ema=ema, flow_count=flow_count, value_count=value_count)
        else:
            target_q = None
            if stage == 'joint':
                assert ema is not None
                target_features = ema.target.features(batch.trajectories, chunk_size=chunk_size,
                                                      recompute=False)
                predicted = ema.target.predict_q(target_features)
                target_q = TwinQPrediction(mx.stop_gradient(predicted.q1), mx.stop_gradient(predicted.q2))
                mx.eval(target_q.q1, target_q.q2)
                del target_features, predicted

            def objective(online: FlowIQLModel) -> tuple[mx.array, dict[str, mx.array]]:
                features = online.features(batch.trajectories, chunk_size=chunk_size, recompute=recompute)
                details: dict[str, mx.array] = {}
                weights = None
                loss = mx.array(0.)
                if stage != 'bc':
                    q = online.predict_q(features)
                    values = online.predict_v(features).astype(mx.float32)
                    if stage == 'mc':
                        mc = mc_losses(q.q1, q.q2, values, batch.returns, valid=batch.mc_valid,
                                       trajectory_lengths=batch.lengths, count=float(batch.value_count),
                                       valid_count=batch.mc_valid_count)
                        q_term, v_term = mc.q, mc.v
                    else:
                        assert target_q is not None
                        iql = iql_losses(q.q1, q.q2, values,
                            rewards=batch.rewards, next_values=values[batch.next_indices],
                            target_q1=target_q.q1, target_q2=target_q.q2,
                            td_valid=batch.td_valid, terminated=batch.terminated,
                            has_successor=batch.has_successor,
                            tau=args.iql_tau, gamma=args.iql_gamma, temperature=args.advantage_temperature,
                            advantage_min=args.advantage_min_weight, advantage_max=args.advantage_max_weight,
                            count=float(batch.value_count))
                        q_term, v_term = iql.q, iql.v
                        weights = iql.advantage_weights
                        details['weight_sum'] = weights.sum()
                        details['unit_weight_fallback'] = (~iql.valid).sum()
                        residual = mx.where(iql.valid, q.minimum.astype(mx.float32) - iql.td_targets, 0.)
                        details['td_squared_sum'] = residual.square().sum()
                        details['td_signed_sum'] = residual.sum()
                    loss = args.q_loss_weight * q_term.mean(value_count) + args.value_loss_weight * v_term.mean(value_count)
                    details.update(q_sum=q_term.loss_sum, v_sum=v_term.loss_sum)
                    for group, indices in batch.metric_indices.items():
                        details[f'scale/{group}/q'] = q.minimum[indices].sum()
                        details[f'scale/{group}/v'] = values[indices].sum()
                if stage != 'mc':
                    logits = online.policy.flow_endpoint_logits_batch(features.decisions,
                        [noise.categories for noise in batch.noises], [noise.time for noise in batch.noises])
                    losses = mx.stack([endpoint_loss(row, noise.target, item.layout) for row, noise, item
                                       in zip(logits, batch.noises, features.decisions, strict=True)])
                    weighted = losses if weights is None else losses * weights
                    details.update(flow_sum=weighted.sum(), unweighted_flow_sum=losses.sum())
                    loss = loss + args.flow_loss_weight * weighted.sum() / flow_count
                    for index, row in enumerate(logits):
                        details[f'endpoint/{index}'] = row
                return loss, details

            (loss, details), gradients = value_and_grad(model, objective)(model)
        gradients = tree_map(lambda gradient: gradient.astype(mx.float32), gradients)
        accumulated = gradients if accumulated is None else tree_map(lambda a, b: a + b, accumulated, gradients)
        total_loss = total_loss + mx.stop_gradient(loss)
        mx.eval(loss, accumulated, details)
        steps = [step for trajectory in batch.trajectories for step in trajectory]
        if stage != 'mc':
            for index, (step, noise) in enumerate(zip(steps, batch.noises, strict=True)):
                assert step.action is not None
                row = details.pop(f'endpoint/{index}')
                layout = model.policy.action_layout(step)
                predicted_slots = mx.argmax(row, axis=-1) == noise.target
                for name, value in (
                    ('denoising_endpoint_correct_slots', predicted_slots.sum()),
                    ('denoising_endpoint_correct_actions', mx.all(predicted_slots)),
                    ('denoising_endpoint_slots', mx.array(len(layout.roles))),
                ):
                    details[name] = details.get(name, mx.array(0.)) + value
                details['denoising_endpoint_actions'] = details.get('denoising_endpoint_actions', mx.array(0.)) + 1
                _observe_endpoint(endpoint_sets, layout, step.action, row)
        for name, value in details.items():
            totals[name] = totals.get(name, mx.array(0.)) + mx.stop_gradient(value)
        for group, indices in batch.metric_indices.items():
            group_counts[group] = group_counts.get(group, 0) + indices.size
    assert accumulated is not None
    flattened: list[tuple[str, mx.array]] = []
    tree_flatten(accumulated, destination=flattened)
    norm = mx.sqrt(sum((value.astype(mx.float32).square().sum() for _, value in flattened), mx.array(0.)))
    shared = mx.sqrt(sum((value.astype(mx.float32).square().sum() for name, value in flattened
                         if name.startswith('policy.') and not name.startswith(
                             ('policy.flow.', 'policy.value_head.', 'policy.q_action_encoder.'))), mx.array(0.)))
    mx.eval(total_loss, norm, shared, totals)
    finite_many([('combined Flow/IQL loss', total_loss), ('gradient norm', norm)])
    clipped = tree_map(lambda gradient: gradient * mx.minimum(1., 1. / (norm + 1e-6)), accumulated)
    apply_update(model, optimizers[0], clipped, ema=ema if stage == 'joint' else None)
    model.policy.commit_training_key(key)
    model.policy.mark_updated()
    result = {name: float(value) for name, value in totals.items()}
    result.update(flow_count=float(flow_count) if stage != 'mc' else 0.,
                  q_count=float(value_count) if stage != 'bc' else 0.,
                  v_count=float(value_count) if stage != 'bc' else 0., grad_norm=float(norm),
                  shared_grad_norm=float(shared), trace_positions=float(positions),
                  trajectories=float(trajectories_count), scenes=float(flow_count),
                  decisions=float(flow_count), candidate_states=float(candidate_states), updated=1.)
    for name in ('q', 'v', 'flow', 'unweighted_flow'):
        denominator = result['flow_count'] if 'flow' in name else result[name + '_count']
        result[name + '_loss'] = result.get(name + '_sum', 0.) / max(denominator, 1.)
    for name in ('slot', 'action'):
        denominator = result.get(f'denoising_endpoint_{name}s', 0.)
        if denominator:
            result[f'denoising_endpoint_{name}_accuracy'] = result[f'denoising_endpoint_correct_{name}s'] / denominator
    if stage == 'joint':
        result.update(td_rmse=(result['td_squared_sum'] / max(value_count, 1)) ** .5,
                      td_bias=result['td_signed_sum'] / max(value_count, 1))
    if stage != 'bc':
        for group, count in group_counts.items():
            for name in ('q', 'v'):
                result[f'scale/{group}/{name}'] /= count
    result.update({name: float(value) for name, value in endpoint_sets.result(
        'endpoint_set', include_fallback=False).items()})
    return result
