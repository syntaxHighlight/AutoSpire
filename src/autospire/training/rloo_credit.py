"""Phase A: frozen Critic evaluation, round credit synthesis, and Critic report construction."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
    sample_memory_peak,
)
from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.batching import MemoryCalibrator
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    CreditStepArrays,
    _boss_weights_for_4heads,
    _normalize_boss_cleared_4,
    extract_credit_step_arrays,
    macro_step_gae_targets_numpy,
    policy_advantages_v2_numpy,
    state_value_numpy,
    state_value_torch,
)
from autospire.training.rloo_math import (
    CriticEpisodeData,
    PolicyScales,
    PreparedEpisode,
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


def critic_report_stat_width(num_heads: int = 4) -> int:
    if num_heads == 4:
        return 26
    raise ValueError(f"Unsupported critic head count: {num_heads} (RL training requires 4-head V3 critic)")


@dataclass(frozen=True, slots=True)
class CriticReportSummary:
    value_loss: float
    explained_variance: float | None
    combat_value_loss: float | None
    combat_explained_variance: float | None
    between_value_loss: float | None
    between_explained_variance: float | None
    q1_loss: float | None
    q2_loss: float | None
    q3_loss: float | None
    q4_loss: float | None
    q1_ev: float | None
    q2_ev: float | None
    q3_ev: float | None
    q4_ev: float | None
    q1_mc_ev: float | None
    q2_mc_ev: float | None
    q3_mc_ev: float | None
    q4_mc_ev: float | None


def unpack_critic_report_stats(
    flat: Sequence[float],
    round_stats: _RoundCriticStats,
) -> CriticReportSummary:
    """Unpack summed GPU critic report moments (21 floats for 3 heads, 26 for 4 heads)."""
    num_heads = round_stats.num_heads
    expected_width = critic_report_stat_width(num_heads)
    if len(flat) != expected_width:
        raise RLOOError(f"Expected {expected_width} critic report values for {num_heads} heads, got {len(flat)}")

    q_losses = tuple(float(flat[h]) for h in range(num_heads))
    pos = num_heads
    combat_bce_sum = float(flat[pos])
    between_bce_sum = float(flat[pos + 1])
    combat_v_sq = float(flat[pos + 2])
    combat_v_res = float(flat[pos + 3])
    between_v_sq = float(flat[pos + 4])
    between_v_res = float(flat[pos + 5])
    pos += 6

    q_sq = tuple(float(flat[pos + 2 * h]) for h in range(num_heads))
    q_res = tuple(float(flat[pos + 2 * h + 1]) for h in range(num_heads))
    pos += 2 * num_heads

    q_mc_sq = tuple(float(flat[pos + 2 * h]) for h in range(num_heads))
    q_mc_res = tuple(float(flat[pos + 2 * h + 1]) for h in range(num_heads))

    value_loss = sum(q_losses)
    combat_count = round_stats.combat_count
    between_count = round_stats.between_count
    critic_decisions = round_stats.critic_decisions
    q_counts = round_stats.q_counts
    q_csq = round_stats.q_centered_sq
    q_mc_counts = round_stats.q_mc_counts
    q_mc_csq = round_stats.q_mc_centered_sq

    def _q_loss(head: int) -> float | None:
        return q_losses[head] if head < num_heads and q_counts[head] else None

    def _q_ev(head: int) -> float | None:
        if head >= num_heads:
            return None
        return _ev_from_moments(q_csq[head], q_counts[head], q_sq[head], q_res[head])

    def _q_mc_ev(head: int) -> float | None:
        if head >= num_heads:
            return None
        return _ev_from_moments(q_mc_csq[head], q_mc_counts[head], q_mc_sq[head], q_mc_res[head])

    return CriticReportSummary(
        value_loss=value_loss,
        explained_variance=_ev_from_moments(
            round_stats.all_y_centered_sq, critic_decisions, combat_v_sq + between_v_sq, combat_v_res + between_v_res,
        ),
        combat_value_loss=combat_bce_sum / combat_count if combat_count else None,
        combat_explained_variance=_ev_from_moments(
            round_stats.combat_y_centered_sq, combat_count, combat_v_sq, combat_v_res,
        ),
        between_value_loss=between_bce_sum / between_count if between_count else None,
        between_explained_variance=_ev_from_moments(
            round_stats.between_y_centered_sq, between_count, between_v_sq, between_v_res,
        ),
        q1_loss=_q_loss(0),
        q2_loss=_q_loss(1),
        q3_loss=_q_loss(2),
        q4_loss=_q_loss(3),
        q1_ev=_q_ev(0),
        q2_ev=_q_ev(1),
        q3_ev=_q_ev(2),
        q4_ev=_q_ev(3),
        q1_mc_ev=_q_mc_ev(0),
        q2_mc_ev=_q_mc_ev(1),
        q3_mc_ev=_q_mc_ev(2),
        q4_mc_ev=_q_mc_ev(3),
    )


@dataclass(frozen=True, slots=True)
class _RoundCriticStats:
    combat_count: int
    between_count: int
    critic_decisions: int
    head_scales: tuple[tuple[float, float], ...]
    all_y_centered_sq: float
    combat_y_centered_sq: float
    between_y_centered_sq: float
    q_counts: tuple[int, ...]
    q_centered_sq: tuple[float, ...]
    q_mc_counts: tuple[int, ...]
    q_mc_centered_sq: tuple[float, ...]
    between_causal_beta: float | None
    mean_abs_advantage: float | None
    nonzero_advantage_fraction: float | None
    num_heads: int = 4
    effective_critic_lambda: float | None = None
    effective_combat_lambda: float | None = None


def _empty_round_stats(num_heads: int = 4) -> _RoundCriticStats:
    return _RoundCriticStats(
        combat_count=0,
        between_count=0,
        critic_decisions=0,
        head_scales=((0.0, 0.0),) * num_heads,
        all_y_centered_sq=0.0,
        combat_y_centered_sq=0.0,
        between_y_centered_sq=0.0,
        q_counts=(0,) * num_heads,
        q_centered_sq=(0.0,) * num_heads,
        q_mc_counts=(0,) * num_heads,
        q_mc_centered_sq=(0.0,) * num_heads,
        between_causal_beta=None,
        mean_abs_advantage=None,
        nonzero_advantage_fraction=None,
        num_heads=num_heads,
        effective_critic_lambda=None,
        effective_combat_lambda=None,
    )


def _infer_num_heads(blocks: Sequence[_Block], credit: _RoundCredit) -> int:
    if credit.round_stats is not None:
        return credit.round_stats.num_heads
    for block in blocks:
        if isinstance(block.episode, PreparedEpisode) and block.episode.index in credit.macro_targets:
            return int(credit.macro_targets[block.episode.index].shape[1])
    return 4


def _build_critic_report_host(
    blocks: Sequence[_Block],
    credit: _RoundCredit,
) -> tuple[NDArray[np.float32], NDArray[np.int64], float]:
    critic_blocks = [
        block for block in blocks
        if isinstance(block.episode, PreparedEpisode) and block.episode.critic is not None
    ]
    num_heads = _infer_num_heads(critic_blocks, credit)
    total_rows = sum(len(block.positions) for block in critic_blocks)
    # Columns: targets[H], masks[H], combat[1], floor_frac[1], boss_w[H], floor_w[3], terminal_y[1], outcomes[H], dual_boss[1]
    col_count = 4 * num_heads + 7
    mat_host = np.empty((total_rows, col_count), dtype=np.float32)
    acts_host = np.empty(total_rows, dtype=np.int64)
    floor_scale = 0.02
    cursor = 0
    for block in critic_blocks:
        assert isinstance(block.episode, PreparedEpisode)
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

        pos_arr = np.asarray(positions, dtype=np.intp)
        p0 = int(pos_arr[0])
        if m == 1 or (int(pos_arr[-1]) - p0 + 1 == m and bool(np.all(pos_arr[1:] == pos_arr[:-1] + 1))):
            sel: slice | NDArray[np.intp] = slice(p0, p0 + m)
        else:
            sel = pos_arr

        boss_w = _boss_weights_for_4heads(data.value_weights.boss)
        outcomes = _normalize_boss_cleared_4(data.boss_cleared)

        dst = mat_host[cursor:cursor + m]
        dst[:, 0:num_heads] = ep_targets[sel]
        dst[:, num_heads:2 * num_heads] = ep_masks[sel]
        dst[:, 2 * num_heads] = step_arr.in_combat[sel]
        dst[:, 2 * num_heads + 1] = step_arr.act_floor_fraction[sel]
        dst[:, 2 * num_heads + 2:3 * num_heads + 2] = boss_w
        dst[:, 3 * num_heads + 2:3 * num_heads + 5] = data.value_weights.floor
        dst[:, 3 * num_heads + 5] = data.terminal_y
        dst[:, 3 * num_heads + 6:4 * num_heads + 6] = outcomes
        dst[:, 4 * num_heads + 6] = 1.0 if data.dual_boss else 0.0
        acts_host[cursor:cursor + m] = step_arr.act[sel]
        cursor += m
    return mat_host, acts_host, floor_scale


def _critic_value_report(
    blocks: Sequence[_Block],
    logits: torch.Tensor,
    head_scales: Sequence[tuple[float, float]],
    credit: _RoundCredit,
    *,
    batch_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise RLOOError(f"Invalid Critic logits shape {tuple(logits.shape)}, expected (N, 4)")
    num_heads = 4
    if len(head_scales) < num_heads:
        raise RLOOError(f"Expected at least {num_heads} head_scales, got {len(head_scales)}")

    cached = credit.batch_report_cache.get(batch_index) if batch_index is not None else None
    if cached is not None and cached[0].device == logits.device:
        mat, acts_t, floor_scale = cached
    else:
        mat_host, acts_host, floor_scale = _build_critic_report_host(blocks, credit)
        mat = to_device(mat_host, logits.device)
        acts_t = to_device(acts_host, logits.device)
        if batch_index is not None:
            credit.batch_report_cache[batch_index] = (mat, acts_t, floor_scale)

    targets = mat[:, 0:num_heads]
    masks = mat[:, num_heads:2 * num_heads]
    combat = mat[:, 2 * num_heads]
    between = 1.0 - combat
    floor_frac = mat[:, 2 * num_heads + 1]
    boss_w = mat[:, 2 * num_heads + 2:3 * num_heads + 2]
    floor_w = mat[:, 3 * num_heads + 2:3 * num_heads + 5]
    y_t = mat[:, 3 * num_heads + 5]
    outcomes = mat[:, 3 * num_heads + 6:4 * num_heads + 6]
    dual_boss_t = mat[:, 4 * num_heads + 6] > 0.5

    logits_f = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_f, targets, reduction="none",
    ) * masks
    q_losses = [
        head_scales[h][0] * (combat * bce[:, h]).sum() + head_scales[h][1] * (between * bce[:, h]).sum()
        for h in range(num_heads)
    ]

    loss = q_losses[0]
    for q_loss in q_losses[1:]:
        loss = loss + q_loss

    with torch.no_grad():
        q_probs = torch.sigmoid(logits_f)
        v_pred = state_value_torch(
            q_probs, acts_t, floor_frac, boss_w, floor_w,
            floor_scale=floor_scale, dual_boss=dual_boss_t,
        )
        bce_row = bce.sum(dim=-1)
        combat_bce_sum = (combat * bce_row).sum()
        between_bce_sum = (between * bce_row).sum()

        v_res = v_pred - y_t
        v_sq = v_res.square()
        q_res = (q_probs - targets) * masks
        q_sq = q_res.square()
        mc_cols = [
            masks[:, 0] * (acts_t == 0).float(),
            masks[:, 1] * (acts_t == 1).float(),
            masks[:, 2] * (acts_t == 2).float(),
        ]
        if num_heads == 4:
            mc_cols.append(masks[:, 3] * (acts_t >= 2).float())
        mc_masks = torch.stack(mc_cols, dim=-1)
        q_mc_res = (q_probs - outcomes) * mc_masks
        q_mc_sq = q_mc_res.square()

        stat_items: list[torch.Tensor] = [
            *q_losses,
            combat_bce_sum,
            between_bce_sum,
            (combat * v_sq).sum(),
            (combat * v_res).sum(),
            (between * v_sq).sum(),
            (between * v_res).sum(),
        ]
        for h in range(num_heads):
            stat_items.append(q_sq[:, h].sum())
            stat_items.append(q_res[:, h].sum())
        for h in range(num_heads):
            stat_items.append(q_mc_sq[:, h].sum())
            stat_items.append(q_mc_res[:, h].sum())
        stats = torch.stack(stat_items)
    return loss, stats[None, :]


def _resolve_episode_lambdas(
    episode: PreparedEpisode[RecipeStep],
    data: CriticEpisodeData,
    options: RLOOOptions,
    *,
    critic_lambdas: Mapping[tuple[str, int], float] | None,
    combat_lambdas: Mapping[tuple[str, int], float] | None,
    adaptive_schedules: AdaptiveScheduleState | None,
) -> tuple[float, float]:
    asc = episode.ascension if episode.ascension is not None else data.ascension
    key = (episode.character, asc) if episode.character is not None and asc is not None else None

    if critic_lambdas is not None and key is not None and key in critic_lambdas:
        critic_lam = float(critic_lambdas[key])
    elif data.critic_lambda is not None:
        critic_lam = float(data.critic_lambda)
    elif options.critic_lambda is not None:
        critic_lam = float(options.critic_lambda)
    elif adaptive_schedules is not None and key is not None:
        critic_lam = adaptive_schedules.effective_critic_lambda_for(key[0], key[1], explicit=None)
    else:
        critic_lam = AdaptiveScheduleState.initial().effective_critic_lambda_for("", 0)

    if combat_lambdas is not None and key is not None and key in combat_lambdas:
        combat_lam = float(combat_lambdas[key])
    elif data.combat_lambda is not None:
        combat_lam = float(data.combat_lambda)
    elif options.combat_lambda is not None:
        combat_lam = float(options.combat_lambda)
    elif adaptive_schedules is not None and key is not None:
        combat_lam = adaptive_schedules.effective_combat_lambda_for(key[0], key[1], explicit=None)
    else:
        combat_lam = AdaptiveScheduleState.initial().effective_combat_lambda_for("", 0)

    return critic_lam, combat_lam


@dataclass(frozen=True, slots=True, eq=False)
class _PolicyReportCache:
    """Cached per-microbatch policy report metadata on device for multi-epoch PPO reuse."""

    num_choices: int
    covered_count: int
    active_count: int
    active_covered_count: int
    has_policy_signal: bool
    metadata: torch.Tensor | None


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, tuple[float, ...]] = field(default_factory=dict)
    macro_targets: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_masks: dict[int, NDArray[np.bool_]] = field(default_factory=dict)
    step_arrays: dict[int, CreditStepArrays] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    round_stats: _RoundCriticStats | None = None
    batch_report_cache: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = field(default_factory=dict)
    policy_report_cache: dict[int, _PolicyReportCache] = field(default_factory=dict)
    policy_advantages: dict[int, tuple[float, ...]] | None = None
    policy_scales: PolicyScales | None = None

    def clear_device_caches(self) -> None:
        self.batch_report_cache.clear()
        self.policy_report_cache.clear()

    def add(
        self,
        blocks: Sequence[_Block],
        q_probs: torch.Tensor,
        options: RLOOOptions,
        *,
        critic_lambdas: Mapping[tuple[str, int], float] | None = None,
        combat_lambdas: Mapping[tuple[str, int], float] | None = None,
        adaptive_schedules: AdaptiveScheduleState | None = None,
    ) -> None:
        q_np = q_probs.cpu().numpy()
        if not bool(np.isfinite(q_np).all()):
            nonfinite = int(np.count_nonzero(~np.isfinite(q_np)))
            raise RLOOError(
                f"Invalid frozen critic predictions: {nonfinite} non-finite probability values "
                f"out of {q_np.size} ({len(q_np)} rows)"
            )
        q_f64 = np.asarray(q_np, dtype=np.float64)
        if q_f64.ndim != 2 or q_f64.shape[1] != 4:
            raise RLOOError(
                f"Invalid frozen critic predictions: shape {q_f64.shape}, expected (N, 4)"
            )
        num_heads = 4
        critic_blocks = [
            block for block in blocks
            if isinstance(block.episode, PreparedEpisode) and block.episode.critic is not None
        ]
        total_n = sum(len(block.episode.steps) for block in critic_blocks)
        if total_n == 0:
            self.round_stats = _empty_round_stats(num_heads)
            return

        all_scores = np.empty(total_n, dtype=np.float64)
        all_in_combat = np.empty(total_n, dtype=np.bool_)
        all_choices = np.empty(total_n, dtype=np.bool_)
        all_terminal_y = np.empty(total_n, dtype=np.float64)
        all_control = np.empty(total_n, dtype=np.float64)
        all_v = np.empty(total_n, dtype=np.float64)
        all_adv = np.empty(total_n, dtype=np.float64)
        all_targets = np.empty((total_n, num_heads), dtype=np.float64)
        all_masks = np.empty((total_n, num_heads), dtype=np.bool_)
        mc_pos = [0] * num_heads
        mc_total = [0] * num_heads
        critic_lambda_weighted = 0.0
        combat_lambda_weighted = 0.0
        combat_steps_total = 0

        offset = 0
        for block in critic_blocks:
            episode = block.episode
            assert isinstance(episode, PreparedEpisode)
            data = episode.critic
            assert data is not None
            n = len(episode.steps)
            end = offset + n
            step_arr = extract_credit_step_arrays(data.credit)
            q_ep = q_f64[offset:end]
            ep_critic_lambda, ep_combat_lambda = _resolve_episode_lambdas(
                episode,
                data,
                options,
                critic_lambdas=critic_lambdas,
                combat_lambdas=combat_lambdas,
                adaptive_schedules=adaptive_schedules,
            )
            critic_lambda_weighted += ep_critic_lambda * n
            ep_combat_count = int(np.count_nonzero(step_arr.in_combat))
            combat_lambda_weighted += ep_combat_lambda * ep_combat_count
            combat_steps_total += ep_combat_count

            v_ep = state_value_numpy(
                q_ep, step_arr.act, step_arr.act_floor_fraction, data.value_weights,
                dual_boss=data.dual_boss,
            )
            targets_ep, masks_ep = macro_step_gae_targets_numpy(
                step_arr.act, step_arr.in_combat, q_ep, data.boss_cleared,
                critic_lambda=ep_critic_lambda, dual_boss=data.dual_boss,
            )
            adv_ep = policy_advantages_v2_numpy(
                step_arr.score_before, step_arr.in_combat, step_arr.battle, v_ep,
                terminal_y=data.terminal_y,
                rloo_advantage=episode.advantage,
                combat_lambda=ep_combat_lambda,
                combat_terminal_mix=options.combat_terminal_mix,
                progress_betas=options.progress_betas,
            )
            all_scores[offset:end] = step_arr.score_before
            all_in_combat[offset:end] = step_arr.in_combat
            all_choices[offset:end] = episode.choices
            all_terminal_y[offset:end] = data.terminal_y
            all_control[offset:end] = data.mean_other_y - (float(v_ep[0]) if n else 0.0)
            all_v[offset:end] = v_ep
            all_adv[offset:end] = adv_ep
            all_targets[offset:end] = targets_ep
            all_masks[offset:end] = masks_ep
            outcomes = _normalize_boss_cleared_4(data.boss_cleared)
            for h in range(num_heads):
                act_match = (step_arr.act >= 2) if h == 3 else (step_arr.act == h)
                cnt_h = int(np.count_nonzero(masks_ep[:, h] & act_match))
                mc_total[h] += cnt_h
                if outcomes[h]:
                    mc_pos[h] += cnt_h
            self.step_arrays[episode.index] = step_arr
            self.advantages[episode.index] = tuple(adv_ep.tolist())
            self.macro_targets[episode.index] = targets_ep
            self.macro_masks[episode.index] = masks_ep
            offset = end

        self.diagnostics.add_arrays(
            values=all_v,
            advantages=all_adv,
            scores=all_scores,
            in_combat=all_in_combat,
            choices=all_choices,
            targets=all_terminal_y,
            control_variate=all_control,
        )

        combat_count = int(np.count_nonzero(all_in_combat))
        between_count = total_n - combat_count
        head_scales_list: list[tuple[float, float]] = []
        q_counts_list: list[int] = []
        q_centered_list: list[float] = []
        q_mc_centered_list: list[float] = []
        for h in range(num_heads):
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
            head_scales=tuple(head_scales_list),
            all_y_centered_sq=_centered_sq(all_terminal_y),
            combat_y_centered_sq=_centered_sq(all_terminal_y[all_in_combat]),
            between_y_centered_sq=_centered_sq(all_terminal_y[~all_in_combat]),
            q_counts=tuple(q_counts_list),
            q_centered_sq=tuple(q_centered_list),
            q_mc_counts=tuple(mc_total),
            q_mc_centered_sq=tuple(q_mc_centered_list),
            between_causal_beta=between_causal_beta,
            mean_abs_advantage=mean_abs_advantage,
            nonzero_advantage_fraction=nonzero_advantage_fraction,
            num_heads=num_heads,
            effective_critic_lambda=critic_lambda_weighted / total_n,
            effective_combat_lambda=(
                combat_lambda_weighted / combat_steps_total if combat_steps_total else None
            ),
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
    critic_lambdas: Mapping[tuple[str, int], float] | None = None,
    combat_lambdas: Mapping[tuple[str, int], float] | None = None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> _RoundCredit:
    """Phase A. Gather compact frozen Critic predictions before any backward."""
    if cached_credit is not None:
        return cached_credit
    credit = _RoundCredit()
    if not plan.critic_batches:
        return credit
    raw_logits: list[torch.Tensor] = []
    expected_heads: int | None = None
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
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] != 4:
                    raise RLOOError(
                        f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                        f"expected ({len(private)}, 4) at critic batch {idx}"
                    )
                if expected_heads is None:
                    expected_heads = int(logits.shape[1])
                elif int(logits.shape[1]) != expected_heads:
                    raise RLOOError(
                        f"Inconsistent frozen critic head count at batch {idx}: "
                        f"got {logits.shape[1]}, expected {expected_heads}"
                    )
                raw_logits.append(logits.float())
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "critic", features, base_bytes=base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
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
        credit.add(
            plan.episodes,
            torch.sigmoid(all_logits),
            options,
            critic_lambdas=critic_lambdas,
            combat_lambdas=combat_lambdas,
            adaptive_schedules=adaptive_schedules,
        )
    return credit
