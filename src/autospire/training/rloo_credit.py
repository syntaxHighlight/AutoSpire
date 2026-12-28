"""Round credit synthesis from sampling-time Critic values (or offline fallback) and Critic report packing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import (
    PROGRESS_BUCKET_EDGES,
    CreditStepArrays,
    _boss_weights_for_4heads,
    _normalize_boss_cleared_4,
    macro_step_gae_targets_numpy,
    policy_advantages_numpy,
    state_value_numpy,
    state_value_torch,
)
from autospire.training.rloo_math import (
    CriticEpisodeData,
    PolicyScales,
    PreparedEpisode,
    RLOOError,
    RLOOOptions,
    explained_variance_from_moments,
)
from autospire.training.rloo_plan import (
    Block as _Block,
)
from autospire.training.rloo_plan import (
    RecipeMemoryPlan as _RecipeMemoryPlan,
)
from kernels.torch_device import DeviceColumns, to_device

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
    raise ValueError(f"Unsupported critic head count: {num_heads} (RL training requires 4-head V4 critic)")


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
    """Unpack summed GPU critic report moments (26 floats for 4 heads)."""
    num_heads = round_stats.num_heads
    expected_width = critic_report_stat_width(num_heads)
    if len(flat) != expected_width:
        raise RLOOError(f"Expected {expected_width} critic report values for {num_heads} heads, got {len(flat)}")

    q_losses = tuple(float(flat[h]) for h in range(4))
    pos = 4
    combat_bce_sum = float(flat[pos])
    between_bce_sum = float(flat[pos + 1])
    combat_v_sq = float(flat[pos + 2])
    combat_v_res = float(flat[pos + 3])
    between_v_sq = float(flat[pos + 4])
    between_v_res = float(flat[pos + 5])
    pos += 6

    q_sq = tuple(float(flat[pos + 2 * h]) for h in range(4))
    q_res = tuple(float(flat[pos + 2 * h + 1]) for h in range(4))
    pos += 8

    q_mc_sq = tuple(float(flat[pos + 2 * h]) for h in range(4))
    q_mc_res = tuple(float(flat[pos + 2 * h + 1]) for h in range(4))

    value_loss = sum(q_losses)
    combat_count = round_stats.combat_count
    between_count = round_stats.between_count
    critic_decisions = round_stats.critic_decisions
    q_counts = round_stats.q_counts
    q_csq = round_stats.q_centered_sq
    q_mc_counts = round_stats.q_mc_counts
    q_mc_csq = round_stats.q_mc_centered_sq

    def _q_loss(head: int) -> float | None:
        return q_losses[head] if q_counts[head] else None

    def _q_ev(head: int) -> float | None:
        return _ev_from_moments(q_csq[head], q_counts[head], q_sq[head], q_res[head])

    def _q_mc_ev(head: int) -> float | None:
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


def _compute_head_scales(
    q_counts: Sequence[int],
    q_combat_counts: Sequence[int],
) -> tuple[tuple[float, float], ...]:
    """Compute per-head (combat, between) loss scales with smooth ramp for sparse heads."""
    raw: list[tuple[float, float]] = []
    for tot, ch in zip(q_counts, q_combat_counts, strict=True):
        bh = tot - ch
        if ch and bh:
            raw.append((0.5 / ch, 0.5 / bh))
        elif tot:
            raw.append((1.0 / tot, 1.0 / tot))
        else:
            raw.append((0.0, 0.0))
    max_tot = max(q_counts, default=0)
    if max_tot <= 0:
        return tuple(raw)
    # Ramp sparse heads (e.g. A10-only q4 during A9 preview) linearly up to full
    # equal weight once their step count reaches 25% of the largest head, avoiding
    # ~100x gradient amplification from 1-3 rare preview episodes.
    ramp_floor = 0.25 * max_tot
    rel_weights = [min(1.0, tot / ramp_floor) if tot > 0 else 0.0 for tot in q_counts]
    weight_sum = sum(rel_weights)
    if weight_sum <= 0.0:
        return tuple(raw)
    return tuple(
        (sc * (w / weight_sum), sb * (w / weight_sum))
        for (sc, sb), w in zip(raw, rel_weights, strict=True)
    )


def head_scales_for_episodes(
    episodes: Sequence[PreparedEpisode[RecipeStep]],
    credit: _RoundCredit,
    num_heads: int = 4,
) -> tuple[tuple[float, float], ...]:
    """Compute properly normalized Critic head scales for a minibatch subset of episodes."""
    q_counts = [0] * num_heads
    q_combat_counts = [0] * num_heads
    for episode in episodes:
        if episode.critic is None or episode.index not in credit.macro_masks:
            continue
        masks = credit.macro_masks[episode.index]
        in_combat = credit.step_arrays[episode.index].in_combat
        for h in range(num_heads):
            mh = masks[:, h]
            q_counts[h] += int(np.count_nonzero(mh))
            q_combat_counts[h] += int(np.count_nonzero(mh & in_combat))
    return _compute_head_scales(q_counts, q_combat_counts)


def round_stats_for_episodes(
    episodes: Sequence[PreparedEpisode[RecipeStep]],
    credit: _RoundCredit,
    full_stats: _RoundCriticStats,
) -> _RoundCriticStats:
    """Compute exact Critic report denominators for an executed minibatch subset."""
    num_heads = full_stats.num_heads
    critic_episodes = [
        ep for ep in episodes if ep.critic is not None and ep.index in credit.macro_masks
    ]
    total_n = sum(len(ep.steps) for ep in critic_episodes)
    if total_n <= 0:
        return _RoundCriticStats(
            combat_count=0,
            between_count=0,
            critic_decisions=0,
            head_scales=full_stats.head_scales,
            all_y_centered_sq=0.0,
            combat_y_centered_sq=0.0,
            between_y_centered_sq=0.0,
            q_counts=(0,) * num_heads,
            q_centered_sq=(0.0,) * num_heads,
            q_mc_counts=(0,) * num_heads,
            q_mc_centered_sq=(0.0,) * num_heads,
            between_causal_beta=full_stats.between_causal_beta,
            mean_abs_advantage=full_stats.mean_abs_advantage,
            nonzero_advantage_fraction=full_stats.nonzero_advantage_fraction,
            num_heads=num_heads,
            effective_critic_lambda=full_stats.effective_critic_lambda,
            effective_combat_lambda=full_stats.effective_combat_lambda,
        )
    all_in_combat = np.empty(total_n, dtype=np.bool_)
    all_terminal_y = np.empty(total_n, dtype=np.float64)
    all_targets = np.empty((total_n, num_heads), dtype=np.float64)
    all_masks = np.empty((total_n, num_heads), dtype=np.bool_)
    mc_total = [0] * num_heads
    mc_pos = [0] * num_heads
    offset = 0
    for ep in critic_episodes:
        data = ep.critic
        assert data is not None
        step_arr = credit.step_arrays[ep.index]
        targets_ep = credit.macro_targets[ep.index]
        masks_ep = credit.macro_masks[ep.index]
        n = len(ep.steps)
        end = offset + n
        all_in_combat[offset:end] = step_arr.in_combat
        all_terminal_y[offset:end] = data.terminal_y
        all_targets[offset:end] = targets_ep
        all_masks[offset:end] = masks_ep
        outcomes = _normalize_boss_cleared_4(data.boss_cleared)
        for h in range(num_heads):
            act_match = (step_arr.act >= 2) if h == 3 else (step_arr.act == h)
            cnt_h = int(np.count_nonzero(masks_ep[:, h] & act_match))
            mc_total[h] += cnt_h
            if outcomes[h]:
                mc_pos[h] += cnt_h
        offset = end

    combat_count = int(np.count_nonzero(all_in_combat))
    between_count = total_n - combat_count
    q_counts_list: list[int] = []
    q_centered_list: list[float] = []
    q_mc_centered_list: list[float] = []
    for h in range(num_heads):
        mask_h = all_masks[:, h]
        q_counts_list.append(int(np.count_nonzero(mask_h)))
        q_centered_list.append(_centered_sq(all_targets[mask_h, h]))
        mc_n = mc_total[h]
        q_mc_centered_list.append((mc_pos[h] * (mc_n - mc_pos[h])) / mc_n if mc_n else 0.0)
    return _RoundCriticStats(
        combat_count=combat_count,
        between_count=between_count,
        critic_decisions=total_n,
        head_scales=full_stats.head_scales,
        all_y_centered_sq=_centered_sq(all_terminal_y),
        combat_y_centered_sq=_centered_sq(all_terminal_y[all_in_combat]),
        between_y_centered_sq=_centered_sq(all_terminal_y[~all_in_combat]),
        q_counts=tuple(q_counts_list),
        q_centered_sq=tuple(q_centered_list),
        q_mc_counts=tuple(mc_total),
        q_mc_centered_sq=tuple(q_mc_centered_list),
        between_causal_beta=full_stats.between_causal_beta,
        mean_abs_advantage=full_stats.mean_abs_advantage,
        nonzero_advantage_fraction=full_stats.nonzero_advantage_fraction,
        num_heads=num_heads,
        effective_critic_lambda=full_stats.effective_critic_lambda,
        effective_combat_lambda=full_stats.effective_combat_lambda,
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


@dataclass(frozen=True, slots=True, eq=False)
class CriticReportHost:
    """Pure-CPU Critic report columns staged into the joint microbatch single Pinned Slab."""

    step_mat: NDArray[np.float32]   # (N, 10): targets[4], masks[4], combat[1], floor_frac[1]
    ep_const: NDArray[np.float32]   # (B, 13): boss_w[4], floor_w[3], terminal_y[1], outcomes[4], dual_boss[1]
    acts: NDArray[np.int64]         # (N,)
    ep_index: NDArray[np.int64]     # (N,)
    floor_scale: float

    def slab_columns(self) -> tuple[tuple[NDArray[np.int64], ...], tuple[NDArray[np.float32], ...]]:
        return (self.acts, self.ep_index), (self.step_mat, self.ep_const)

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> CriticReportDevice:
        if uploaded is not None:
            return CriticReportDevice(
                step_mat=uploaded[self.step_mat].view(self.step_mat.shape),
                ep_const=uploaded[self.ep_const].view(self.ep_const.shape),
                acts=uploaded[self.acts],
                ep_index=uploaded[self.ep_index],
                floor_scale=self.floor_scale,
            )
        return CriticReportDevice(
            step_mat=to_device(self.step_mat, device),
            ep_const=to_device(self.ep_const, device),
            acts=to_device(self.acts, device),
            ep_index=to_device(self.ep_index, device),
            floor_scale=self.floor_scale,
        )


@dataclass(frozen=True, slots=True, eq=False)
class CriticReportDevice:
    step_mat: torch.Tensor
    ep_const: torch.Tensor
    acts: torch.Tensor
    ep_index: torch.Tensor
    floor_scale: float


def _build_critic_report_host(
    blocks: Sequence[_Block],
    credit: _RoundCredit,
) -> CriticReportHost:
    critic_blocks = [
        block for block in blocks
        if isinstance(block.episode, PreparedEpisode) and block.episode.critic is not None and block.positions
    ]
    num_heads = 4
    total_rows = sum(len(block.positions) for block in critic_blocks)
    num_blocks = len(critic_blocks)
    # Per-step columns: targets[4], masks[4], combat[1], floor_frac[1] -> 10 floats/step
    step_mat = np.empty((total_rows, 2 * num_heads + 2), dtype=np.float32)
    # Per-block constants: boss_w[4], floor_w[3], terminal_y[1], outcomes[4], dual_boss[1] -> 13 floats/block
    ep_const = np.empty((max(1, num_blocks), 2 * num_heads + 5), dtype=np.float32)
    acts_host = np.empty(total_rows, dtype=np.int64)
    ep_index = np.empty(total_rows, dtype=np.int64)
    floor_scale = 0.02
    if num_blocks == 0:
        ep_const.fill(0.0)
        return CriticReportHost(step_mat, ep_const, acts_host, ep_index, floor_scale)

    cursor = 0
    for block_idx, block in enumerate(critic_blocks):
        assert isinstance(block.episode, PreparedEpisode)
        data = block.episode.critic
        assert data is not None
        ep_idx = block.episode.index
        positions = block.positions
        m = len(positions)
        floor_scale = data.value_weights.floor_scale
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
        c_row = ep_const[block_idx]
        c_row[0:num_heads] = boss_w
        c_row[num_heads:num_heads + 3] = data.value_weights.floor
        c_row[num_heads + 3] = data.terminal_y
        c_row[num_heads + 4:2 * num_heads + 4] = outcomes
        c_row[2 * num_heads + 4] = 1.0 if data.dual_boss else 0.0

        dst = step_mat[cursor:cursor + m]
        dst[:, 0:num_heads] = ep_targets[sel]
        dst[:, num_heads:2 * num_heads] = ep_masks[sel]
        dst[:, 2 * num_heads] = step_arr.in_combat[sel]
        dst[:, 2 * num_heads + 1] = step_arr.act_floor_fraction[sel]
        acts_host[cursor:cursor + m] = step_arr.act[sel]
        ep_index[cursor:cursor + m] = block_idx
        cursor += m
    return CriticReportHost(step_mat, ep_const, acts_host, ep_index, floor_scale)


def _critic_value_report(
    blocks: Sequence[_Block],
    logits: torch.Tensor,
    head_scales: Sequence[tuple[float, float]],
    credit: _RoundCredit,
    *,
    batch_index: int | None = None,
    prepared_report: CriticReportHost | None = None,
    uploaded: DeviceColumns | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise RLOOError(f"Invalid Critic logits shape {tuple(logits.shape)}, expected (N, 4)")
    num_heads = 4
    if len(head_scales) < num_heads:
        raise RLOOError(f"Expected at least {num_heads} head_scales, got {len(head_scales)}")

    if prepared_report is not None:
        report = prepared_report.bind(logits.device, uploaded)
    else:
        cached = credit.batch_report_cache.get(batch_index) if batch_index is not None else None
        if cached is not None and cached.step_mat.device == logits.device:
            report = cached
        else:
            host_report = _build_critic_report_host(blocks, credit)
            report = host_report.bind(logits.device, None)
            if batch_index is not None:
                credit.batch_report_cache[batch_index] = report

    step_mat = report.step_mat
    ep_c = report.ep_const.index_select(0, report.ep_index)
    acts_t = report.acts
    floor_scale = report.floor_scale

    targets = step_mat[:, 0:num_heads]
    masks = step_mat[:, num_heads:2 * num_heads]
    combat = step_mat[:, 2 * num_heads]
    between = 1.0 - combat
    floor_frac = step_mat[:, 2 * num_heads + 1]
    boss_w = ep_c[:, 0:num_heads]
    floor_w = ep_c[:, num_heads:num_heads + 3]
    y_t = ep_c[:, num_heads + 3]
    outcomes = ep_c[:, num_heads + 4:2 * num_heads + 4]
    dual_boss_t = ep_c[:, 2 * num_heads + 4] > 0.5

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
        mc_masks = torch.stack((
            masks[:, 0] * (acts_t == 0).float(),
            masks[:, 1] * (acts_t == 1).float(),
            masks[:, 2] * (acts_t == 2).float(),
            masks[:, 3] * (acts_t >= 2).float(),
        ), dim=-1)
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
    adaptive_schedules: AdaptiveScheduleState | None,
) -> tuple[float, float]:
    asc = episode.ascension if episode.ascension is not None else data.ascension
    key = (episode.character, asc) if episode.character is not None and asc is not None else None

    if data.critic_lambda is not None:
        critic_lam = float(data.critic_lambda)
    elif options.critic_lambda is not None:
        critic_lam = float(options.critic_lambda)
    elif adaptive_schedules is not None and key is not None:
        critic_lam = adaptive_schedules.effective_critic_lambda_for(key[0], key[1], explicit=None)
    else:
        critic_lam = AdaptiveScheduleState.initial().effective_critic_lambda_for("", 0)

    if data.combat_lambda is not None:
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
    active_count: int
    has_policy_signal: bool
    metadata: torch.Tensor | None


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_targets: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_masks: dict[int, NDArray[np.bool_]] = field(default_factory=dict)
    step_arrays: dict[int, CreditStepArrays] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    round_stats: _RoundCriticStats | None = None
    batch_report_cache: dict[int, CriticReportDevice] = field(default_factory=dict)
    policy_report_cache: dict[int, _PolicyReportCache] = field(default_factory=dict)
    policy_advantages: dict[int, NDArray[np.float32]] | None = None
    policy_scales: PolicyScales | None = None

    def clear_device_caches(self) -> None:
        self.batch_report_cache.clear()
        self.policy_report_cache.clear()

    def add(
        self,
        blocks: Sequence[_Block],
        q_probs: NDArray[np.floating] | torch.Tensor,
        options: RLOOOptions,
        *,
        adaptive_schedules: AdaptiveScheduleState | None = None,
    ) -> None:
        q_np = q_probs.cpu().numpy() if isinstance(q_probs, torch.Tensor) else np.asarray(q_probs)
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
            step_arr = data.credit_arrays()
            q_ep = q_f64[offset:end]
            ep_critic_lambda, ep_combat_lambda = _resolve_episode_lambdas(
                episode,
                data,
                options,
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
            adv_ep = policy_advantages_numpy(
                step_arr.score_before, step_arr.in_combat, step_arr.battle, v_ep,
                terminal_y=data.terminal_y,
                rloo_advantage=episode.advantage,
                combat_lambda=ep_combat_lambda,
                combat_terminal_mix=options.combat_terminal_mix,
                progress_betas=options.progress_betas,
                between_critic_mix=options.between_critic_mix,
                between_macro_lambda=ep_critic_lambda,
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
            self.advantages[episode.index] = adv_ep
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
        q_counts_list: list[int] = []
        q_combat_counts_list: list[int] = []
        q_centered_list: list[float] = []
        q_mc_centered_list: list[float] = []
        for h in range(num_heads):
            mask_h = all_masks[:, h]
            tot = int(np.count_nonzero(mask_h))
            ch = int(np.count_nonzero(mask_h & all_in_combat))
            q_counts_list.append(tot)
            q_combat_counts_list.append(ch)
            q_centered_list.append(_centered_sq(all_targets[mask_h, h]))
            mc_n = mc_total[h]
            q_mc_centered_list.append((mc_pos[h] * (mc_n - mc_pos[h])) / mc_n if mc_n else 0.0)
        head_scales_tuple = _compute_head_scales(q_counts_list, q_combat_counts_list)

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
            head_scales=head_scales_tuple,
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


_OFFLINE_CRITIC_CHUNK_STEPS = 256


def _assemble_sampled_critic_values(
    critic_blocks: Sequence[_Block],
    sampled_critic_values: Mapping[int, NDArray[np.float32]],
) -> NDArray[np.float32]:
    total_n = sum(len(block.episode.steps) for block in critic_blocks)
    q_probs = np.empty((total_n, 4), dtype=np.float32)
    cursor = 0
    for block in critic_blocks:
        for step in block.episode.steps:
            vk = step.visible_key
            if vk is None:
                raise RLOOError("Sampled critic value lookup requires step.visible_key")
            value = sampled_critic_values.get(vk)
            if value is None:
                raise RLOOError(f"Missing sampled critic value for visible_key={vk}")
            q_probs[cursor] = value
            cursor += 1
    return q_probs


@torch.no_grad()
def _offline_critic_values(
    model: RecipePolicy,
    critic_blocks: Sequence[_Block],
) -> NDArray[np.float32]:
    """Explicit offline/test fallback when sampling-time Critic values were not supplied."""
    raw_logits: list[torch.Tensor] = []
    with model.frozen_weights():
        chunk_requests = []
        chunk_inputs = []
        chunk_len = 0
        for block in critic_blocks:
            episode = block.episode
            data = episode.critic
            assert data is not None
            n = len(episode.steps)
            for start in range(0, n, _OFFLINE_CRITIC_CHUNK_STEPS):
                stop = min(n, start + _OFFLINE_CRITIC_CHUNK_STEPS)
                positions = tuple(range(start, stop))
                choices = tuple(episode.choices[p] for p in positions)
                chunk_requests.append((episode.steps, positions, choices))
                chunk_inputs.extend(data.inputs[start:stop])
                chunk_len += stop - start
                if chunk_len >= _OFFLINE_CRITIC_CHUNK_STEPS:
                    logits = model.training_critic_values(chunk_requests, critic_inputs=chunk_inputs)
                    if logits.ndim != 2 or logits.shape[0] != len(chunk_inputs) or logits.shape[1] != 4:
                        raise RLOOError(
                            f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                            f"expected ({len(chunk_inputs)}, 4)"
                        )
                    raw_logits.append(logits.float())
                    chunk_requests = []
                    chunk_inputs = []
                    chunk_len = 0
        if chunk_requests:
            logits = model.training_critic_values(chunk_requests, critic_inputs=chunk_inputs)
            if logits.ndim != 2 or logits.shape[0] != len(chunk_inputs) or logits.shape[1] != 4:
                raise RLOOError(
                    f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                    f"expected ({len(chunk_inputs)}, 4)"
                )
            raw_logits.append(logits.float())
    if not raw_logits:
        return np.empty((0, 4), dtype=np.float32)
    all_logits = raw_logits[0] if len(raw_logits) == 1 else torch.cat(raw_logits, dim=0)
    # Single D2H transfer; check logit finiteness on CPU to catch +/-inf before sigmoid.
    logits_np = np.asarray(all_logits.cpu().numpy(), dtype=np.float32)
    if not bool(np.isfinite(logits_np).all()):
        nonfinite = int(np.count_nonzero(~np.isfinite(logits_np)))
        raise RLOOError(
            f"Invalid frozen critic predictions: {nonfinite} non-finite logits out of {logits_np.size}"
        )
    # Numerically stable FP64 sigmoid downcast to FP32.
    logits_64 = logits_np.astype(np.float64)
    return (1.0 / (1.0 + np.exp(-logits_64))).astype(np.float32)


@torch.no_grad()
def _compute_round_credit(
    model: RecipePolicy,
    plan: _RecipeMemoryPlan,
    options: RLOOOptions,
    *,
    debug_validation: bool = False,
    device: torch.device | None = None,
    sampled_critic_values: Mapping[int, NDArray[np.float32]] | None = None,
    cached_credit: _RoundCredit | None = None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> _RoundCredit:
    """Synthesize round credit purely on CPU from sampling-time q_probs (or offline fallback)."""
    del debug_validation, device
    if cached_credit is not None:
        return cached_credit
    credit = _RoundCredit()
    critic_blocks = [
        block for block in plan.episodes
        if isinstance(block.episode, PreparedEpisode) and block.episode.critic is not None
    ]
    if not critic_blocks:
        return credit
    if sampled_critic_values is not None:
        q_probs = _assemble_sampled_critic_values(critic_blocks, sampled_critic_values)
    else:
        q_probs = _offline_critic_values(model, critic_blocks)
    if q_probs.shape[0]:
        credit.add(
            plan.episodes,
            q_probs,
            options,
            adaptive_schedules=adaptive_schedules,
        )
    return credit
