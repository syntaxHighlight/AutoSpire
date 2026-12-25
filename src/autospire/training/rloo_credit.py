"""Phase A: frozen Critic evaluation, round credit synthesis, and Critic report construction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.critic_inputs import CriticInputs
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training._support import (
    memory_active,
    memory_alloc_retries,
    memory_device_total,
    memory_device_used,
    sample_memory_peak,
)
from autospire.training.batching import MemoryCalibrator
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    CreditStepArrays,
    extract_credit_step_arrays,
    macro_step_gae_targets_numpy,
    policy_advantages_v2_numpy,
    state_value_numpy,
    state_value_torch,
)
from autospire.training.rloo_math import (
    RLOOError,
    RLOOOptions,
    TrainingLossRequest,
    explained_variance_from_moments,
)
from autospire.training.rloo_plan import (
    Block as _Block,
)
from autospire.training.rloo_plan import (
    RecipeMemoryPlan as _RecipeMemoryPlan,
)
from autospire.training.rloo_plan import (
    private_inputs as _private_inputs,
)
from kernels.torch_device import to_device

_PROGRESS_EDGES = np.array(PROGRESS_BUCKET_EDGES, dtype=np.float64)


def _centered_sq(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        return 0.0
    mean = float(values.mean())
    return float(np.square(values - mean).sum())


def _ev_from_moments(
    target_centered_sq: float, count: int, squared_error: float, residual_sum: float,
) -> float | None:
    if not count:
        return None
    residual_centered_sq = max(0.0, squared_error - (residual_sum * residual_sum) / count)
    return explained_variance_from_moments(target_centered_sq, residual_centered_sq, count)


@dataclass(frozen=True, slots=True)
class _RoundCriticStats:
    combat_count: int
    between_count: int
    critic_decisions: int
    rel_scales: tuple[float, float]
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    all_y_centered_sq: float
    combat_y_centered_sq: float
    between_y_centered_sq: float
    q_counts: tuple[int, int, int]
    q_centered_sq: tuple[float, float, float]
    q_mc_counts: tuple[int, int, int]
    q_mc_centered_sq: tuple[float, float, float]
    between_causal_beta: float | None
    mean_abs_advantage: float | None
    nonzero_advantage_fraction: float | None


def _empty_round_stats() -> _RoundCriticStats:
    return _RoundCriticStats(
        combat_count=0,
        between_count=0,
        critic_decisions=0,
        rel_scales=(0.0, 0.0),
        head_scales=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        all_y_centered_sq=0.0,
        combat_y_centered_sq=0.0,
        between_y_centered_sq=0.0,
        q_counts=(0, 0, 0),
        q_centered_sq=(0.0, 0.0, 0.0),
        q_mc_counts=(0, 0, 0),
        q_mc_centered_sq=(0.0, 0.0, 0.0),
        between_causal_beta=None,
        mean_abs_advantage=None,
        nonzero_advantage_fraction=None,
    )


def _build_critic_report_host(
    blocks: Sequence[_Block],
    credit: _RoundCredit,
) -> tuple[NDArray[np.float32], NDArray[np.int64], float]:
    critic_blocks = [block for block in blocks if block.episode.critic is not None]
    total_rows = sum(len(block.positions) for block in critic_blocks)
    mat_host = np.empty((total_rows, 20), dtype=np.float32)
    acts_host = np.empty(total_rows, dtype=np.int64)
    floor_scale = 0.15
    cursor = 0
    for block in critic_blocks:
        data = block.episode.critic
        assert data is not None
        ep_idx = block.episode.index
        positions = block.positions
        m = len(positions)
        floor_scale = data.value_weights.floor_scale
        if m == 0:
            continue
        ep_targets = credit.macro_targets[ep_idx]
        ep_masks = credit.macro_masks[ep_idx]
        step_arr = credit.step_arrays[ep_idx]
        v0 = credit.v0_frozen[ep_idx]

        pos_arr = np.asarray(positions, dtype=np.intp)
        p0 = int(pos_arr[0])
        if m == 1 or (int(pos_arr[-1]) - p0 + 1 == m and bool(np.all(pos_arr[1:] == pos_arr[:-1] + 1))):
            sel: slice | NDArray[np.intp] = slice(p0, p0 + m)
        else:
            sel = pos_arr

        dst = mat_host[cursor:cursor + m]
        dst[:, 0:3] = ep_targets[sel]
        dst[:, 3:6] = ep_masks[sel]
        dst[:, 6] = step_arr.in_combat[sel]
        dst[:, 7] = step_arr.act_floor_fraction[sel]
        dst[:, 8:11] = data.value_weights.boss
        dst[:, 11:14] = data.value_weights.floor
        dst[:, 14] = v0
        dst[:, 15] = data.terminal_y
        dst[:, 16] = data.mean_other_y
        dst[:, 17:20] = data.boss_cleared
        acts_host[cursor:cursor + m] = step_arr.act[sel]
        cursor += m
    return mat_host, acts_host, floor_scale


def _critic_value_report(
    blocks: Sequence[_Block],
    logits: torch.Tensor,
    options: RLOOOptions,
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    rel_scales: tuple[float, float],
    credit: _RoundCredit,
    *,
    batch_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cached = credit.batch_report_cache.get(batch_index) if batch_index is not None else None
    if cached is not None:
        mat_host, acts_host, floor_scale = cached
    else:
        mat_host, acts_host, floor_scale = _build_critic_report_host(blocks, credit)
        if batch_index is not None:
            credit.batch_report_cache[batch_index] = (mat_host, acts_host, floor_scale)

    mat = to_device(mat_host, logits.device)
    targets_3 = mat[:, 0:3]
    masks_3 = mat[:, 3:6]
    combat = mat[:, 6]
    between = 1.0 - combat
    floor_frac = mat[:, 7]
    boss_w = mat[:, 8:11]
    floor_w = mat[:, 11:14]
    v0_t = mat[:, 14]
    y_t = mat[:, 15]
    mean_other_y_t = mat[:, 16]
    outcomes_3 = mat[:, 17:20]
    acts_t = to_device(acts_host, logits.device)

    logits_f = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_f, targets_3, reduction="none",
    ) * masks_3
    q_losses = [
        head_scales[h][0] * (combat * bce[:, h]).sum() + head_scales[h][1] * (between * bce[:, h]).sum()
        for h in range(3)
    ]

    q_probs = torch.sigmoid(logits_f)
    v_pred = state_value_torch(
        q_probs, acts_t, floor_frac, boss_w, floor_w, floor_scale=floor_scale,
    )
    rel_sq = ((v_pred - v0_t) - (y_t - mean_other_y_t)).square()
    rel_loss_unscaled = rel_scales[0] * (combat * rel_sq).sum() + rel_scales[1] * (between * rel_sq).sum()

    loss = (
        q_losses[0] + q_losses[1] + q_losses[2]
        + options.critic_relative_loss_weight * rel_loss_unscaled
    )

    bce_row = bce.sum(dim=-1).detach()
    combat_bce_sum = (combat * bce_row).sum()
    between_bce_sum = (between * bce_row).sum()

    v_res = v_pred.detach() - y_t
    v_sq = v_res.square()
    q_res = (q_probs.detach() - targets_3) * masks_3
    q_sq = q_res.square()
    mc_masks_3 = torch.stack((
        masks_3[:, 0] * (acts_t == 0).float(),
        masks_3[:, 1] * (acts_t == 1).float(),
        masks_3[:, 2] * (acts_t == 2).float(),
    ), dim=-1)
    q_mc_res = (q_probs.detach() - outcomes_3) * mc_masks_3
    q_mc_sq = q_mc_res.square()

    stats = torch.stack((
        q_losses[0].detach(), q_losses[1].detach(), q_losses[2].detach(),
        rel_loss_unscaled.detach(),
        combat_bce_sum, between_bce_sum,
        (combat * v_sq).sum(), (combat * v_res).sum(),
        (between * v_sq).sum(), (between * v_res).sum(),
        q_sq[:, 0].sum(), q_res[:, 0].sum(),
        q_sq[:, 1].sum(), q_res[:, 1].sum(),
        q_sq[:, 2].sum(), q_res[:, 2].sum(),
        q_mc_sq[:, 0].sum(), q_mc_res[:, 0].sum(),
        q_mc_sq[:, 1].sum(), q_mc_res[:, 1].sum(),
        q_mc_sq[:, 2].sum(), q_mc_res[:, 2].sum(),
    ))
    return loss, stats[None, :]


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, tuple[float, ...]] = field(default_factory=dict)
    macro_targets: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_masks: dict[int, NDArray[np.bool_]] = field(default_factory=dict)
    step_arrays: dict[int, CreditStepArrays] = field(default_factory=dict)
    v0_frozen: dict[int, float] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    round_stats: _RoundCriticStats | None = None
    batch_report_cache: dict[int, tuple[NDArray[np.float32], NDArray[np.int64], float]] = field(default_factory=dict)

    def add(self, blocks: Sequence[_Block], q_probs: torch.Tensor, options: RLOOOptions) -> None:
        q_np = q_probs.cpu().numpy()
        if not bool(np.isfinite(q_np).all()):
            nonfinite = int(np.count_nonzero(~np.isfinite(q_np)))
            raise RLOOError(
                f"Invalid frozen critic predictions: {nonfinite} non-finite probability values "
                f"out of {q_np.size} ({len(q_np)} rows)"
            )
        q_f64 = np.asarray(q_np, dtype=np.float64)
        critic_blocks = [block for block in blocks if block.episode.critic is not None]
        total_n = sum(len(block.episode.steps) for block in critic_blocks)
        if total_n == 0:
            self.round_stats = _empty_round_stats()
            return

        all_scores = np.empty(total_n, dtype=np.float64)
        all_in_combat = np.empty(total_n, dtype=np.bool_)
        all_choices = np.empty(total_n, dtype=np.bool_)
        all_terminal_y = np.empty(total_n, dtype=np.float64)
        all_v = np.empty(total_n, dtype=np.float64)
        all_adv = np.empty(total_n, dtype=np.float64)
        all_targets = np.empty((total_n, 3), dtype=np.float64)
        all_masks = np.empty((total_n, 3), dtype=np.bool_)
        mc_pos = [0, 0, 0]
        mc_total = [0, 0, 0]

        offset = 0
        for block in critic_blocks:
            episode = block.episode
            data = episode.critic
            assert data is not None
            n = len(episode.steps)
            end = offset + n
            step_arr = extract_credit_step_arrays(data.credit)
            q_ep = q_f64[offset:end]
            v_ep = state_value_numpy(q_ep, step_arr.act, step_arr.act_floor_fraction, data.value_weights)
            targets_ep, masks_ep = macro_step_gae_targets_numpy(
                step_arr.act, step_arr.in_combat, q_ep, data.boss_cleared, critic_lambda=options.critic_lambda,
            )
            adv_ep = policy_advantages_v2_numpy(
                step_arr.score_before, step_arr.in_combat, step_arr.battle, v_ep,
                terminal_y=data.terminal_y,
                rloo_advantage=episode.advantage,
                combat_lambda=options.combat_lambda,
                progress_betas=options.progress_betas,
            )
            all_scores[offset:end] = step_arr.score_before
            all_in_combat[offset:end] = step_arr.in_combat
            all_choices[offset:end] = episode.choices
            all_terminal_y[offset:end] = data.terminal_y
            all_v[offset:end] = v_ep
            all_adv[offset:end] = adv_ep
            all_targets[offset:end] = targets_ep
            all_masks[offset:end] = masks_ep
            for h in range(3):
                cnt_h = int(np.count_nonzero(masks_ep[:, h] & (step_arr.act == h)))
                mc_total[h] += cnt_h
                if data.boss_cleared[h]:
                    mc_pos[h] += cnt_h
            self.step_arrays[episode.index] = step_arr
            self.advantages[episode.index] = tuple(adv_ep.tolist())
            self.macro_targets[episode.index] = targets_ep
            self.macro_masks[episode.index] = masks_ep
            self.v0_frozen[episode.index] = float(v_ep[0]) if n else 0.0
            offset = end

        self.diagnostics.add_arrays(
            values=all_v,
            advantages=all_adv,
            scores=all_scores,
            in_combat=all_in_combat,
            choices=all_choices,
            targets=all_terminal_y,
        )

        combat_count = int(np.count_nonzero(all_in_combat))
        between_count = total_n - combat_count
        critic_scale = 1 / total_n
        rel_scales = (
            (0.5 / combat_count, 0.5 / between_count)
            if (combat_count and between_count)
            else (critic_scale, critic_scale)
        )
        head_scales_list: list[tuple[float, float]] = []
        q_counts_list: list[int] = []
        q_centered_list: list[float] = []
        q_mc_centered_list: list[float] = []
        for h in range(3):
            mask_h = all_masks[:, h]
            tot = int(np.count_nonzero(mask_h))
            ch = int(np.count_nonzero(mask_h & all_in_combat))
            bh = tot - ch
            if ch and bh:
                head_scales_list.append((0.5 / ch, 0.5 / bh))
            elif tot:
                head_scales_list.append((1.0 / tot, 1.0 / tot))
            else:
                head_scales_list.append((0.0, 0.0))
            q_counts_list.append(tot)
            q_centered_list.append(_centered_sq(all_targets[mask_h, h]))
            mc_n = mc_total[h]
            q_mc_centered_list.append((mc_pos[h] * (mc_n - mc_pos[h])) / mc_n if mc_n else 0.0)

        between_choice_mask = all_choices & (~all_in_combat)
        if bool(between_choice_mask.any()):
            buckets = np.searchsorted(_PROGRESS_EDGES, all_scores[between_choice_mask], side="right")
            betas_table = np.asarray(options.progress_betas, dtype=np.float64)
            between_causal_beta: float | None = float(betas_table[buckets].mean())
        else:
            between_causal_beta = None

        chosen_adv = all_adv[all_choices]
        if chosen_adv.size:
            mean_abs_advantage: float | None = float(np.abs(chosen_adv).mean())
            nonzero_advantage_fraction: float | None = float(np.count_nonzero(chosen_adv) / chosen_adv.size)
        else:
            mean_abs_advantage = None
            nonzero_advantage_fraction = None

        self.round_stats = _RoundCriticStats(
            combat_count=combat_count,
            between_count=between_count,
            critic_decisions=total_n,
            rel_scales=rel_scales,
            head_scales=(head_scales_list[0], head_scales_list[1], head_scales_list[2]),
            all_y_centered_sq=_centered_sq(all_terminal_y),
            combat_y_centered_sq=_centered_sq(all_terminal_y[all_in_combat]),
            between_y_centered_sq=_centered_sq(all_terminal_y[~all_in_combat]),
            q_counts=(q_counts_list[0], q_counts_list[1], q_counts_list[2]),
            q_centered_sq=(q_centered_list[0], q_centered_list[1], q_centered_list[2]),
            q_mc_counts=(mc_total[0], mc_total[1], mc_total[2]),
            q_mc_centered_sq=(q_mc_centered_list[0], q_mc_centered_list[1], q_mc_centered_list[2]),
            between_causal_beta=between_causal_beta,
            mean_abs_advantage=mean_abs_advantage,
            nonzero_advantage_fraction=nonzero_advantage_fraction,
        )


def _prefetch_critic(
    model: RecipePolicy,
    visible: VisibleRound, blocks: Sequence[_Block],
) -> tuple[tuple[TrainingLossRequest[RecipeStep], ...], tuple[CriticInputs, ...], object | None]:
    """Pack each planned batch once."""
    steps = tuple(block.episode.steps[i] for block in blocks for i in block.positions)
    private = _private_inputs(blocks)
    return tuple(block.request for block in blocks), private, model._pack_visible_critic(steps, private, visible)


@torch.no_grad()
def _frozen_credit(
    model: RecipePolicy, plan: _RecipeMemoryPlan, options: RLOOOptions,
    *, debug_validation: bool, device: torch.device, visible_round: VisibleRound | None,
    calibrator: MemoryCalibrator | None, executor: ThreadPoolExecutor | None,
    cached_credit: _RoundCredit | None = None,
    on_phase_a_started: Callable[[], None] | None = None,
) -> _RoundCredit:
    """Phase A. Gather compact frozen Critic predictions before any backward."""
    if cached_credit is not None:
        return cached_credit
    credit = _RoundCredit()
    if not plan.critic_batches:
        return credit
    raw_logits: list[torch.Tensor] = []
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    prepared_futures: (
        list[Future[tuple[tuple[TrainingLossRequest[RecipeStep], ...], tuple[CriticInputs, ...], object | None]]] | None
    ) = None
    has_visible_rows = visible_round is not None and len(visible_round.rows) > 0
    if executor is not None and has_visible_rows:
        assert visible_round is not None
        prepared_futures = [
            executor.submit(_prefetch_critic, model, visible_round, blocks)
            for blocks in plan.critic_batches
        ]
    critic_only = has_visible_rows and not debug_validation
    try:
        with model.frozen_weights(critic_only=critic_only):
            for idx, (blocks, features) in enumerate(zip(plan.critic_batches, plan.critic_features, strict=True)):
                base = retries = 0
                if track_mem:
                    base = memory_active()
                    retries = memory_alloc_retries()
                    sample_memory_peak()
                if prepared_futures is None:
                    requests, private, prepared = tuple(block.request for block in blocks), _private_inputs(blocks), None
                else:
                    requests, private, prepared = prepared_futures[idx].result()
                logits = model.training_critic_values(
                    requests, critic_inputs=private, visible_round=visible_round,
                    compare_visible=debug_validation, prepared=prepared,
                )
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] != 3:
                    raise RLOOError(
                        f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                        f"expected ({len(private)}, 3) at critic batch {idx}"
                    )
                raw_logits.append(logits.float())
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "critic", features, base_bytes=base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                        device_used_bytes=memory_device_used(),
                    )
                if idx == 0 and on_phase_a_started is not None:
                    on_phase_a_started()
    finally:
        if prepared_futures is not None:
            for fut in prepared_futures:
                fut.cancel()
    if raw_logits:
        all_logits = torch.cat(raw_logits, dim=0)
        if not bool(torch.isfinite(all_logits).all().item()):
            bad = [
                f"batch {idx} (rows={len(t)}, nan={int(torch.isnan(t).sum().item())}, inf={int(torch.isinf(t).sum().item())})"
                for idx, t in enumerate(raw_logits)
                if not bool(torch.isfinite(t).all().item())
            ]
            vis_info = (
                f"visible_used={visible_round.used}, visible_cap={len(visible_round.rows)}"
                if visible_round is not None else "no_visible_round"
            )
            raise RLOOError(
                f"Invalid frozen critic predictions: non-finite logits in {', '.join(bad)} ({vis_info})"
            )
        credit.add(plan.episodes, torch.sigmoid(all_logits), options)
    return credit
