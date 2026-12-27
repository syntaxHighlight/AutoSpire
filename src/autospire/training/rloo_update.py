"""Phase B: joint forward/backward, gradient clipping, validation, and parameter publication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite, sqrt
from typing import cast

import numpy as np
import torch
from torch import nn

from autospire.json_types import JSONObject
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.training import rloo_credit
from autospire.training.optimizing import MoonlightOptimizer, expert_key_for_parameter
from autospire.training.rloo_credit import _PolicyReportCache, _RoundCredit
from autospire.training.rloo_math import (
    AuxiliaryEpisode,
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    TrainingBatchLosses,
)
from autospire.training.rloo_math import (
    PolicyScales as _PolicyScales,
)
from autospire.training.rloo_plan import (
    ActorBatch as _ActorBatch,
)
from autospire.training.rloo_plan import (
    Block as _Block,
)
from kernels.torch_device import to_device

type _ModelLosses = TrainingBatchLosses[torch.Tensor]


@dataclass(slots=True)
class _Reports:
    policy: list[torch.Tensor] = field(default_factory=list)
    critic: list[torch.Tensor] = field(default_factory=list)
    pcgrad: list[torch.Tensor] = field(default_factory=list)
    policy_objective_decisions: int = 0
    policy_and_difference: int = 0


def _build_policy_report_cache(
    blocks: tuple[_Block, ...],
    *,
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    device: torch.device,
    include_behavior: bool,
) -> _PolicyReportCache:
    columns: list[tuple[float, ...]] = []
    choice_coverage: list[bool] = []
    covered_count = 0
    has_policy_signal = False
    for block in blocks:
        episode = block.episode
        for pos in block.positions:
            if episode.covered[pos]:
                covered_count += 1
        if isinstance(episode, AuxiliaryEpisode):
            continue
        if episode.policy_signal:
            has_policy_signal = True
        credit = episode.critic.credit if episode.critic is not None else None
        adv = advantages_by_episode.get(episode.index)
        for pos in block.positions:
            if not episode.choices[pos]:
                continue
            combat = credit is None or credit[pos].in_combat
            scale = policy_scales.combat_policy if combat else policy_scales.between_policy
            entropy_scale = policy_scales.combat_entropy if combat else policy_scales.between_entropy
            advantage = episode.advantage if adv is None else adv[pos]
            if not episode.policy_signal:
                scale = entropy_scale = 0.0
            choice_coverage.append(episode.covered[pos])
            columns.append((
                float(combat), advantage, scale, entropy_scale,
                *((episode.behavior_logs[pos],) if include_behavior else ()),
            ))
    if not columns:
        return _PolicyReportCache(0, covered_count, 0, 0, has_policy_signal, None)
    host = np.asarray(columns, dtype=np.float32).T
    # Long lambda traces can underflow after normalization. Count actual FP32
    # coefficients before transfer, including choices with only an entropy term.
    with np.errstate(under="ignore"):
        active = (host[1] * host[2] != 0) | (host[3] != 0)
    active_count = int(np.count_nonzero(active))
    active_covered_count = int(np.count_nonzero(active & choice_coverage))
    metadata = to_device(host, device)
    return _PolicyReportCache(
        len(columns), covered_count, active_count, active_covered_count, has_policy_signal, metadata,
    )


def _batch_report(
    blocks: tuple[_Block, ...], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool = False,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    credit: _RoundCredit | None = None, batch_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    cache_enabled = credit is not None and batch_index is not None and options.ppo_epochs > 1
    include_behavior = audit_behavior or off_policy or cache_enabled
    cached = credit.policy_report_cache.get(batch_index) if cache_enabled else None
    if cached is not None and cached.metadata is not None and (
        cached.metadata.device != device or (include_behavior and cached.metadata.shape[0] < 5)
    ):
        cached = None
    if cached is None:
        cached = _build_policy_report_cache(
            blocks,
            advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales,
            device=device,
            include_behavior=include_behavior,
        )
        if cache_enabled:
            assert credit is not None and batch_index is not None
            credit.policy_report_cache[batch_index] = cached

    current, differences, ent = losses.log_probs.float(), losses.differences.float(), losses.entropies.float()
    if debug_validation and (
        current.shape != (cached.num_choices,)
        or ent.shape != current.shape
        or differences.shape != (cached.covered_count,)
    ):
        raise RLOOError("RLOO model results must correspond to requested choices and covered decisions")

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = zero
    approx_kl_sum = clipped_count = ppo_choice_count = zero
    errors = None
    difference_loss = (
        differences.sum() * difference_scale
        if options.difference_enabled and differences.numel()
        else zero
    )
    if cached.metadata is not None:
        reports.policy_objective_decisions += cached.active_count
        reports.policy_and_difference += cached.active_covered_count
        metadata = cached.metadata
        combat_mask, adv, p_scale, ent_scale = metadata[:4].unbind(0)
        between_mask = 1.0 - combat_mask
        probs = current.detach().clamp_max(0.0).exp()
        combat_choice_count = combat_mask.sum()
        between_choice_count = between_mask.sum()
        combat_ent_sum = (ent.detach() * combat_mask).sum()
        between_ent_sum = (ent.detach() * between_mask).sum()
        combat_prob_sum = (probs * combat_mask).sum()
        between_prob_sum = (probs * between_mask).sum()
        if losses.choice_counts is not None:
            k_counts = losses.choice_counts.to(device=device, dtype=torch.float32)
            multi_mask = (k_counts >= 2.0).float()
            norm_ent = torch.where(k_counts >= 2.0, ent.detach() / torch.log(k_counts.clamp_min(2.0)), zero)
            combat_norm_ent_sum = (norm_ent * combat_mask * multi_mask).sum()
            between_norm_ent_sum = (norm_ent * between_mask * multi_mask).sum()
            combat_norm_count = (combat_mask * multi_mask).sum()
            between_norm_count = (between_mask * multi_mask).sum()

        if cached.has_policy_signal:
            if off_policy:
                behavior_logp = metadata[4]
                eps = options.ppo_clip_eps
                log_ratio = (current - behavior_logp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
                surr = torch.minimum(ratio * adv, clipped * adv)
                policy_loss = -(surr * p_scale).sum()
                active_mask = (p_scale > 0).float()
                approx_kl_sum = (((ratio.detach() - 1.0) - log_ratio.detach()) * active_mask).sum()
                clipped_count = (((ratio.detach() - 1.0).abs() > eps).float() * active_mask).sum()
                ppo_choice_count = active_mask.sum()
            else:
                policy_loss = -(current * adv * p_scale).sum()
            if options.entropy_enabled:
                policy_loss = policy_loss - (ent * ent_scale).sum()

        if audit_behavior and not off_policy:
            errors = (current.detach() - metadata[4]).abs()
            errors = torch.where(torch.isfinite(errors), errors, float("inf"))

    total = policy_loss + difference_loss if options.difference_enabled else policy_loss
    return total, torch.stack((
        total.detach(), policy_loss.detach(), difference_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        approx_kl_sum, clipped_count, ppo_choice_count,
        combat_norm_ent_sum, between_norm_ent_sum, combat_norm_count, between_norm_count,
    )).unsqueeze(0), errors


def _differentiate_device_batch(
    batch: _ActorBatch, difference_scale: float, options: RLOOOptions, model: RecipePolicy,
    *,
    head_scales: Sequence[tuple[float, float]],
    credit: _RoundCredit,
    reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool = False,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    prepared_batch: PreparedTrainingBatch | None = None,
    batch_index: int | None = None,
) -> tuple[bool, float | None]:
    """Phase B. All heads consume the same scene graph and contribute to one backward."""
    blocks = batch.blocks
    with torch.set_grad_enabled(any(block.has_signal for block in blocks)):
        losses = model.training_batch_losses(
            batch.requests, critic_inputs=batch.private,
            critic_trunk_grad_scale=options.critic_trunk_grad_scale,
            pcgrad_cap=options.difference_grad_cap if options.difference_enabled else None,
            pcgrad_stats_sink=reports.pcgrad, prepared=prepared_batch,
        )
        total, values, audit_errors = _batch_report(
            blocks, losses, difference_scale, options,
            reports=reports, debug_validation=debug_validation, audit_behavior=audit_behavior,
            off_policy=off_policy,
            advantages_by_episode=advantages_by_episode, policy_scales=policy_scales, device=device,
            credit=credit, batch_index=batch_index,
        )
        reports.policy.append(values)
        if batch.private is not None:
            logits = losses.critic_logits
            if logits is None or logits.ndim != 2 or logits.shape[0] != len(batch.private) or logits.shape[1] != 4:
                raise RLOOError("Invalid joint Critic logits shape (expected 4-head V3 critic)")
            value_loss, stats = rloo_credit._critic_value_report(
                blocks, logits, head_scales, credit,
                batch_index=batch_index,
            )
            reports.critic.append(stats)
            total = total + value_loss
            if debug_validation and not bool(torch.isfinite(stats).all().item()):
                raise RLOOError("Nonfinite RLOO objective or metrics")
    max_error: float | None = None
    if audit_errors is not None:
        remaining = iter(cast(list[float], audit_errors.cpu().tolist()))
        for block in blocks:
            episode = block.episode
            if isinstance(episode, AuxiliaryEpisode):
                continue
            worst, position = max(
                ((next(remaining), pos) for pos in block.positions if episode.choices[pos]),
                key=lambda pair: pair[0], default=(0.0, -1),
            )
            if position < 0:
                continue
            max_error = worst if max_error is None else max(max_error, worst)
            if worst > options.behavior_log_probability_tolerance:
                raise RLOOBehaviorAuditError(
                    episode.index, position, sum(episode.choices[:position]),
                    worst, options.behavior_log_probability_tolerance, batch_context=_batch_context(blocks),
                )
    if debug_validation and not bool(torch.isfinite(total).item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    did_backward = total.requires_grad
    if did_backward:
        total.backward()

    if debug_validation and not bool(torch.isfinite(values).all().item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return did_backward, max_error


def _batch_context(blocks: tuple[_Block, ...]) -> JSONObject:
    return {
        "members": [
            {"episode": block.episode.index, "positions": list(block.positions),
             "first": block.positions[0], "last": block.positions[-1]}
            for block in blocks
        ],
    }


def _peak(tensors: list[torch.Tensor]) -> float:
    return float(torch.stack(torch._foreach_norm(tensors, float("inf"))).amax().item())


def _all_finite(tensors: Sequence[torch.Tensor]) -> bool:
    batches: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for t in tensors:
        if t.numel() and (t.is_floating_point() or t.is_complex()):
            batches.setdefault((t.device, t.dtype), []).append(t)
    return all(isfinite(_peak(batch)) for batch in batches.values())


def _finish_gradient_norm(nonempty: list[torch.Tensor], peak: float, total: float) -> float:
    if not isfinite(peak):
        raise RLOOError("Nonfinite RLOO gradient")
    if peak == 0.0:
        return 0.0
    if 1e-18 <= peak <= 1e18:
        return total
    normalizer = max(peak, 2**-126)
    inv_root = normalizer**-0.5
    # Preserve host double precision for the final sum and subnormal clipping.
    scaled = torch._foreach_mul(nonempty, inv_root)
    torch._foreach_mul_(scaled, inv_root)
    norms = torch.stack(torch._foreach_norm(scaled))
    squared = sum(n * n for n in cast(list[float], norms.cpu().tolist()))
    return normalizer * sqrt(squared)


def _gradient_norm(grads: Sequence[torch.Tensor]) -> float:
    nonempty = [g if g.dtype == torch.float32 else g.float() for g in grads if g.numel()]
    if not nonempty:
        return 0.0
    inf_peak = torch.stack(torch._foreach_norm(nonempty, float("inf"))).amax()
    l2_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(nonempty)))
    peak, total = cast(list[float], torch.stack((inf_peak, l2_norm)).cpu().tolist())
    return _finish_gradient_norm(nonempty, peak, total)


def _snapshot(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """One allocation per device and dtype, including the CPU step counters."""
    batches: dict[tuple[torch.device, torch.dtype], list[str]] = {}
    for name, value in tensors.items():
        batches.setdefault((value.device, value.dtype), []).append(name)
    saved: dict[str, torch.Tensor] = {}
    for names in batches.values():
        flat = torch.cat([tensors[name].detach().reshape(-1) for name in names])
        chunks = flat.split([tensors[name].numel() for name in names])
        for name, chunk in zip(names, chunks, strict=True):
            saved[name] = chunk.view_as(tensors[name])
    return saved


def _step_and_validate(
    model: RecipePolicy, optimizer: MoonlightOptimizer, *, params: Sequence[nn.Parameter] | None = None,
) -> None:
    optimizer.step()
    model.clear_compute_weights("all", release=False)
    with torch.no_grad():
        all_params = list(model.parameters()) if params is None else list(params)
        if not _all_finite([*all_params, *optimizer.all_state_tensors()]):
            raise RLOOError("Nonfinite RLOO optimizer update")
    model.refresh_training_weights()


def _publish_update(
    model: RecipePolicy, optimizer: MoonlightOptimizer, *, debug_validation: bool,
    params: Sequence[nn.Parameter] | None = None,
) -> None:
    """A failed production update is fatal. Only debug runs retain a rollback snapshot."""
    if not debug_validation:
        _step_and_validate(model, optimizer, params=params)
        return

    saved_params = _snapshot(dict(model.named_parameters()))
    saved_lr = optimizer.learning_rate
    saved_opt = _snapshot(optimizer.state_views())
    try:
        _step_and_validate(model, optimizer, params=params)
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        optimizer.load_state_tensors(saved_opt, rollback_lr=saved_lr)
        raise


def _zero_all_grads(model: RecipePolicy, optimizer: MoonlightOptimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None


def _apply_gradient_clip(grads: list[torch.Tensor], norm: float, limit: float | None) -> float:
    scale = limit / norm if limit is not None and norm > limit else 1.0
    if scale < 1.0:
        with torch.no_grad():
            if 0.0 < scale < 2**-126:
                root = sqrt(scale)
                torch._foreach_mul_(grads, root)
                torch._foreach_mul_(grads, root)
            else:
                torch._foreach_mul_(grads, scale)
    return scale


def _clip_gradient_groups(
    groups: Sequence[tuple[list[torch.Tensor], float | None]], debug: bool,
) -> list[tuple[float | None, float | None]]:
    """Validate finiteness and clip gradient groups using one coalesced D2H sync per device."""
    results: list[tuple[float | None, float | None]] = [(None, None)] * len(groups)
    pending: list[tuple[int, list[torch.Tensor], list[torch.Tensor], float | None, bool, torch.device, int]] = []
    by_device: dict[torch.device, list[torch.Tensor]] = {}

    for idx, (grads, limit) in enumerate(groups):
        if not grads:
            continue
        need_norm = limit is not None or debug
        nonempty = [g if g.dtype == torch.float32 else g.float() for g in grads if g.numel()]
        if not nonempty:
            results[idx] = (0.0, 1.0) if need_norm else (None, None)
            continue
        dev = nonempty[0].device
        bucket = by_device.setdefault(dev, [])
        offset = len(bucket)
        bucket.append(torch.stack(torch._foreach_norm(nonempty, float("inf"))).amax())
        if need_norm:
            bucket.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(nonempty))))
        pending.append((idx, grads, nonempty, limit, need_norm, dev, offset))

    synced: dict[torch.device, list[float]] = {
        dev: cast(list[float], torch.stack(items).cpu().tolist())
        for dev, items in by_device.items()
    }

    for _, _, _, _, _, dev, offset in pending:
        if not isfinite(synced[dev][offset]):
            raise RLOOError("Nonfinite RLOO gradient")

    for idx, grads, nonempty, limit, need_norm, dev, offset in pending:
        if not need_norm:
            results[idx] = (None, None)
            continue
        norm = _finish_gradient_norm(nonempty, synced[dev][offset], synced[dev][offset + 1])
        scale = _apply_gradient_clip(grads, norm, limit)
        results[idx] = (norm, scale)
    return results


def _clip_gradients(grads: list[torch.Tensor], limit: float | None, debug: bool) -> tuple[float | None, float | None]:
    return _clip_gradient_groups(((grads, limit),), debug)[0]


@dataclass(frozen=True, slots=True)
class GradientStepStats:
    """Gradient clipping telemetry returned by shared gradient commit."""

    actor_gradient_norm: float | None
    actor_gradient_clip_scale: float | None
    critic_gradient_norm: float | None
    critic_gradient_clip_scale: float | None


def commit_gradient_step(
    model: RecipePolicy,
    optimizer: MoonlightOptimizer,
    *,
    max_grad_norm: float | None,
    critic_max_grad_norm: float | None,
    include_successor: bool,
    debug_validation: bool = False,
) -> GradientStepStats:
    """Group actor/critic grads, zero-fill missing non-expert params, clip, step, and publish."""
    actor: list[torch.Tensor] = []
    critic: list[torch.Tensor] = []
    all_params: list[nn.Parameter] = []
    missing: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        all_params.append(param)
        if param.grad is not None:
            (critic if name.startswith("critic.") else actor).append(param.grad)
        elif (
            param.requires_grad
            and expert_key_for_parameter(name) is None
            and (include_successor or not (name.startswith("successor_head.") or name == "removed"))
        ):
            missing.append(param)
    (actor_norm, actor_scale), (critic_norm, critic_scale) = _clip_gradient_groups(
        ((actor, max_grad_norm), (critic, critic_max_grad_norm)), debug_validation,
    )
    # Leave absent experts untouched. Zero-fill other parameters for global optimizer decay.
    for param in missing:
        param.grad = torch.zeros_like(param)
    _publish_update(model, optimizer, debug_validation=debug_validation, params=all_params)
    return GradientStepStats(
        actor_gradient_norm=actor_norm,
        actor_gradient_clip_scale=actor_scale,
        critic_gradient_norm=critic_norm,
        critic_gradient_clip_scale=critic_scale,
    )


def _validate_and_publish(
    model: RecipePolicy, optimizer: MoonlightOptimizer, metrics: RLOOMetrics, options: RLOOOptions, *, debug_validation: bool,
) -> RLOOMetrics:
    if not metrics.did_update:
        return metrics
    grad_stats = commit_gradient_step(
        model,
        optimizer,
        max_grad_norm=options.max_grad_norm,
        critic_max_grad_norm=options.critic_max_grad_norm,
        include_successor=options.difference_enabled,
        debug_validation=debug_validation,
    )
    return replace(
        metrics,
        actor_gradient_norm=grad_stats.actor_gradient_norm,
        actor_gradient_clip_scale=grad_stats.actor_gradient_clip_scale,
        critic_gradient_norm=grad_stats.critic_gradient_norm,
        critic_gradient_clip_scale=grad_stats.critic_gradient_clip_scale,
    )
