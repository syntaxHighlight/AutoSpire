"""Joint forward/backward, gradient clipping, validation, and parameter publication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from math import isfinite, sqrt
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, normalize_character_name
from autospire.json_types import JSONObject
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.training import rloo_credit
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_credit import CriticReportHost
from autospire.training.rloo_math import (
    AdvantageSequence,
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOOptions,
    TrainingBatchLosses,
    _compiled_loss_pair,
    compile_losses_enabled,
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
from kernels.torch_device import DeviceColumns, to_device

type _ModelLosses = TrainingBatchLosses[torch.Tensor]

_CHARACTER_NAMES = DEFAULT_CHARACTER_EXPERT_CHARACTERS
_CHARACTER_INDEX = {normalize_character_name(name): idx for idx, name in enumerate(_CHARACTER_NAMES)}
_NUM_CHARACTERS = len(_CHARACTER_NAMES)


class PolicyStat(IntEnum):
    """Column indices for the core policy statistics row emitted by `_policy_report_core`."""

    TOTAL_LOSS = 0
    POLICY_LOSS = 1
    COMBAT_ENTROPY_SUM = 2
    BETWEEN_ENTROPY_SUM = 3
    COMBAT_PROB_SUM = 4
    BETWEEN_PROB_SUM = 5
    COMBAT_CHOICE_COUNT = 6
    BETWEEN_CHOICE_COUNT = 7
    UPDATE_KL_SUM = 8
    CLIPPED_COUNT = 9
    PPO_CHOICE_COUNT = 10
    COMBAT_NORM_ENTROPY_SUM = 11
    BETWEEN_NORM_ENTROPY_SUM = 12
    COMBAT_NORM_COUNT = 13
    BETWEEN_NORM_COUNT = 14
    LAG_KL_SUM = 15
    TAIL_LOSS_SUM = 16
    RAW_MAX_GAP_SUM = 17
    SOFTCAP_SAT_SUM = 18
    DEAD_OPTION_SUM = 19
    LAG_CHOICE_COUNT = 20
    STRAT_MULTI_COUNT = 21
    FORK_STEPS = 22


POLICY_CORE_WIDTH = len(PolicyStat)
POLICY_REPORT_WIDTH = POLICY_CORE_WIDTH + 2 * _NUM_CHARACTERS

_REJECTED_POLICY_STATS: tuple[PolicyStat, ...] = (
    PolicyStat.TOTAL_LOSS,
    PolicyStat.POLICY_LOSS,
    PolicyStat.UPDATE_KL_SUM,
    PolicyStat.CLIPPED_COUNT,
    PolicyStat.PPO_CHOICE_COUNT,
    PolicyStat.LAG_KL_SUM,
    PolicyStat.TAIL_LOSS_SUM,
    PolicyStat.LAG_CHOICE_COUNT,
    PolicyStat.FORK_STEPS,
)


def extract_update_kl(row: Sequence[float]) -> float | None:
    """Return mean intra-round update KL from a policy stats row, or None if no PPO choices."""
    count = row[PolicyStat.PPO_CHOICE_COUNT]
    return row[PolicyStat.UPDATE_KL_SUM] / count if count > 0.0 else None


def extract_clip_fraction(row: Sequence[float]) -> float | None:
    """Return mean PPO clip fraction from a policy stats row, or None if no PPO choices."""
    count = row[PolicyStat.PPO_CHOICE_COUNT]
    return row[PolicyStat.CLIPPED_COUNT] / count if count > 0.0 else None


def zero_rejected_policy_stats(row: list[float]) -> None:
    """Zero out policy objective/KL/clip slots for a minibatch rejected by KL early-stop."""
    for stat in _REJECTED_POLICY_STATS:
        row[stat] = 0.0


def extract_dead_option_by_character(row: Sequence[float]) -> dict[str, float]:
    """Unpack per-character strategic dead-option fractions appended after core policy stats."""
    dead_by_char: dict[str, float] = {}
    for idx, name in enumerate(_CHARACTER_NAMES):
        cnt = row[POLICY_CORE_WIDTH + _NUM_CHARACTERS + idx]
        if cnt > 0.0:
            dead_by_char[name] = row[POLICY_CORE_WIDTH + idx] / cnt
    return dead_by_char


@dataclass(slots=True)
class _Reports:
    policy: list[torch.Tensor] = field(default_factory=list)
    critic: list[torch.Tensor] = field(default_factory=list)
    policy_objective_decisions: int = 0


@dataclass(frozen=True, slots=True, eq=False)
class ProximalBatch:
    """GPU-resident frozen proximal log ν(·|s) aligned to one device microbatch."""

    selected_logps: torch.Tensor
    all_logps: torch.Tensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PolicyReportHost:
    """Pure-CPU policy report metadata staged into the joint microbatch single Pinned Slab."""

    num_choices: int
    active_count: int
    has_policy_signal: bool
    metadata: NDArray[np.float32] | None
    fork_ordinals: NDArray[np.int32] | None = None
    fork_behavior_logps: NDArray[np.float32] | None = None
    fork_advantages: NDArray[np.float32] | None = None
    fork_mask: NDArray[np.bool_] | None = None
    is_fork_step: NDArray[np.bool_] | None = None

    @property
    def has_fork_steps(self) -> bool:
        return self.fork_ordinals is not None

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> torch.Tensor | None:
        if self.metadata is None:
            return None
        if uploaded is not None:
            return uploaded[self.metadata].view(self.metadata.shape)
        return to_device(self.metadata, device)

    def bind_fork(
        self, device: torch.device, uploaded: DeviceColumns | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.fork_ordinals is None:
            return None
        assert self.fork_behavior_logps is not None and self.fork_advantages is not None
        if uploaded is not None:
            fork_ord = uploaded[self.fork_ordinals].view(self.fork_ordinals.shape)
            fork_beh = uploaded[self.fork_behavior_logps].view(self.fork_behavior_logps.shape)
            fork_adv = uploaded[self.fork_advantages].view(self.fork_advantages.shape)
            fork_mask = fork_ord >= 0
            is_fork = fork_mask.any(dim=-1)
        else:
            fork_ord = to_device(self.fork_ordinals, device, dtype=torch.int32)
            fork_beh = to_device(self.fork_behavior_logps, device, dtype=torch.float32)
            fork_adv = to_device(self.fork_advantages, device, dtype=torch.float32)
            fork_mask = (
                to_device(self.fork_mask, device, dtype=torch.bool)
                if self.fork_mask is not None
                else (fork_ord >= 0)
            )
            is_fork = (
                to_device(self.is_fork_step, device, dtype=torch.bool)
                if self.is_fork_step is not None
                else fork_mask.any(dim=-1)
            )
        return fork_ord, fork_beh, fork_adv, fork_mask, is_fork


def _build_policy_report_host(
    blocks: tuple[_Block, ...],
    *,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    policy_scales: _PolicyScales,
    include_behavior: bool,
    fork_advantages_by_episode: Mapping[int, Mapping[int, NDArray[np.float32]]] | None = None,
) -> PolicyReportHost:
    has_policy_signal = False
    block_entries: list[tuple[_Block, NDArray[np.intp]]] = []
    total_choices = 0
    for block in blocks:
        episode = block.episode
        if episode.policy_signal:
            has_policy_signal = True
        chosen_pos = np.fromiter(
            (pos for pos in block.positions if episode.choices[pos]),
            dtype=np.intp,
        )
        if chosen_pos.size:
            block_entries.append((block, chosen_pos))
            total_choices += int(chosen_pos.size)
    if total_choices == 0:
        return PolicyReportHost(0, 0, has_policy_signal, None)

    # 7 rows:
    # 0: combat_mask, 1: adv, 2: p_scale, 3: ent_scale,
    # 4: behavior_logp, 5: tail_scale, 6: char_idx
    host = np.zeros((7, total_choices), dtype=np.float32)
    cursor = 0
    pol_scale = np.float32(policy_scales.policy_scale)
    c_ent = np.float32(policy_scales.combat_entropy)
    b_ent = np.float32(policy_scales.between_entropy)
    tail_base = np.float32(policy_scales.tail_barrier)
    matched_forks: list[tuple[int, tuple[int, ...], tuple[float, ...], NDArray[np.float32]]] = []

    for block, chosen_pos in block_entries:
        episode = block.episode
        m = int(chosen_pos.size)
        end = cursor + m
        if episode.critic is None:
            combat_mask = np.ones(m, dtype=np.bool_)
        else:
            combat_mask = episode.critic.step_arrays.in_combat[chosen_pos]
        char_norm = normalize_character_name(episode.character) if episode.character else ""
        char_idx = float(_CHARACTER_INDEX.get(char_norm, -1))
        host[0, cursor:end] = combat_mask
        host[6, cursor:end] = char_idx
        if episode.policy_signal:
            host[1, cursor:end] = np.asarray(advantages_by_episode[episode.index])[chosen_pos]
            host[2, cursor:end] = pol_scale
            host[3, cursor:end] = np.where(combat_mask, c_ent, b_ent)
            host[5, cursor:end] = np.where(combat_mask, np.float32(0.0), tail_base)
            if episode.fork_steps:
                ep_fork_advs = (
                    fork_advantages_by_episode.get(episode.index)
                    if fork_advantages_by_episode is not None
                    else None
                )
                for local_i, pos_val in enumerate(chosen_pos.tolist()):
                    spec = episode.fork_steps.get(pos_val)
                    if spec is None:
                        continue
                    if ep_fork_advs is None or pos_val not in ep_fork_advs:
                        raise RLOOError(
                            f"Missing scaled fork advantages for episode {episode.index} step {pos_val}"
                        )
                    scaled_vec = ep_fork_advs[pos_val]
                    if scaled_vec.shape != (spec.num_branches,):
                        raise RLOOError(
                            f"Fork advantage length mismatch at episode {episode.index} step {pos_val}"
                        )
                    matched_forks.append((cursor + local_i, spec.ordinals, spec.base_logps, scaled_vec))
        if include_behavior:
            b_logs = episode.behavior_logs
            if isinstance(b_logs, np.ndarray):
                b_arr = b_logs[chosen_pos].astype(np.float32, copy=False)
            else:
                b_arr = np.fromiter((b_logs[int(p)] for p in chosen_pos), dtype=np.float32, count=m)
            host[4, cursor:end] = b_arr
        cursor = end

    fork_ordinals: NDArray[np.int32] | None = None
    fork_behavior_logps: NDArray[np.float32] | None = None
    fork_advantages: NDArray[np.float32] | None = None
    fork_mask: NDArray[np.bool_] | None = None
    is_fork_step: NDArray[np.bool_] | None = None
    if matched_forks:
        max_k = max(len(ordinals) for _, ordinals, _, _ in matched_forks)
        fork_ordinals = np.full((total_choices, max_k), -1, dtype=np.int32)
        fork_behavior_logps = np.zeros((total_choices, max_k), dtype=np.float32)
        fork_advantages = np.zeros((total_choices, max_k), dtype=np.float32)
        for row_idx, ordinals, base_logps, scaled_vec in matched_forks:
            k = len(ordinals)
            fork_ordinals[row_idx, :k] = ordinals
            fork_behavior_logps[row_idx, :k] = base_logps
            fork_advantages[row_idx, :k] = scaled_vec
        fork_mask = fork_ordinals >= 0
        is_fork_step = fork_mask.any(axis=1)

    with np.errstate(under="ignore"):
        active = (host[1] * host[2] != 0) | (host[3] != 0) | (host[5] != 0)
        if fork_advantages is not None and fork_mask is not None:
            active = active | np.any(fork_mask & ((fork_advantages * host[2][:, None]) != 0), axis=1)
    active_count = int(np.count_nonzero(active))
    return PolicyReportHost(
        total_choices,
        active_count,
        has_policy_signal,
        host,
        fork_ordinals=fork_ordinals,
        fork_behavior_logps=fork_behavior_logps,
        fork_advantages=fork_advantages,
        fork_mask=fork_mask,
        is_fork_step=is_fork_step,
    )


def _policy_report_core_impl(
    current: torch.Tensor,
    ent: torch.Tensor,
    metadata: torch.Tensor,
    choice_counts: torch.Tensor | None,
    strat_multi_mask: torch.Tensor | None,
    raw_max_gap: torch.Tensor | None,
    softcap_sat: torch.Tensor | None,
    dead_option: torch.Tensor | None,
    eff_proximal_logp: torch.Tensor | None,
    prox_all_logps: torch.Tensor | None,
    cur_all_logps: torch.Tensor | None,
    tail_barrier: torch.Tensor | None,
    fork_log_probs: torch.Tensor | None,
    fork_behavior_logps: torch.Tensor | None,
    fork_advantages: torch.Tensor | None,
    fork_proximal_logps: torch.Tensor | None,
    fork_mask: torch.Tensor | None,
    is_fork_step: torch.Tensor | None,
    *,
    policy_active: bool,
    off_policy: bool,
    at_proximal: bool,
    entropy_enabled: bool,
    ppo_clip_eps: float,
    proximal_weight_clip: float,
    fork_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = current.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = zero
    update_kl_sum = clipped_count = ppo_choice_count = zero
    lag_kl_sum = lag_choice_count = zero
    tail_loss_sum = zero
    raw_max_gap_sum = softcap_sat_sum = dead_option_sum = zero
    fork_steps_count = zero
    char_dead_sum = torch.zeros((_NUM_CHARACTERS,), dtype=torch.float32, device=device)
    char_dead_cnt = torch.zeros((_NUM_CHARACTERS,), dtype=torch.float32, device=device)

    (
        combat_mask, adv, p_scale, ent_scale,
        behavior_logp, tail_scale, char_idx,
    ) = metadata[:7].unbind(0)
    between_mask = 1.0 - combat_mask
    probs = current.detach().clamp_max(0.0).exp()
    combat_choice_count = combat_mask.sum()
    between_choice_count = between_mask.sum()
    combat_ent_sum = (ent.detach() * combat_mask).sum()
    between_ent_sum = (ent.detach() * between_mask).sum()
    combat_prob_sum = (probs * combat_mask).sum()
    between_prob_sum = (probs * between_mask).sum()

    if choice_counts is not None:
        k_counts = choice_counts.to(dtype=torch.float32)
        multi_mask = (k_counts >= 2.0).float()
        norm_ent = torch.where(k_counts >= 2.0, ent.detach() / torch.log(k_counts.clamp_min(2.0)), zero)
        combat_norm_ent_sum = (norm_ent * combat_mask * multi_mask).sum()
        between_norm_ent_sum = (norm_ent * between_mask * multi_mask).sum()
        combat_norm_count = (combat_mask * multi_mask).sum()
        between_norm_count = (between_mask * multi_mask).sum()
    else:
        multi_mask = torch.ones_like(combat_mask)

    strat_diag_mask = (
        strat_multi_mask.detach().float() * between_mask
        if strat_multi_mask is not None
        else between_mask * multi_mask
    )
    strat_multi_count = strat_diag_mask.sum()
    if raw_max_gap is not None:
        raw_max_gap_sum = (raw_max_gap.detach().float() * strat_diag_mask).sum()
    if softcap_sat is not None:
        softcap_sat_sum = (softcap_sat.detach().float() * strat_diag_mask).sum()
    if dead_option is not None:
        dead_vals = dead_option.detach().float()
        dead_option_sum = (dead_vals * strat_diag_mask).sum()
        char_long = char_idx.round().long()
        valid_char = (char_long >= 0) & (char_long < _NUM_CHARACTERS) & (strat_diag_mask > 0.5)
        safe_char = char_long.clamp(0, _NUM_CHARACTERS - 1)
        vc_f = valid_char.float()
        char_dead_sum = char_dead_sum.index_add(0, safe_char, dead_vals * vc_f)
        char_dead_cnt = char_dead_cnt.index_add(0, safe_char, vc_f)

    if policy_active:
        if off_policy:
            kl_active = (p_scale > 0).float()
            # Decoupled asynchronous PPO (Hilton et al. 2022):
            # w_t = clip(nu / mu, 0, c).detach() absorbs sampling lag;
            # r_t = pi_theta / nu measures intra-round optimization step.
            # Before the first actor step in the round, pi_theta == nu identically.
            if at_proximal:
                prox_lp = current.detach()
            elif eff_proximal_logp is not None:
                prox_lp = eff_proximal_logp
            else:
                prox_lp = behavior_logp
            lag_log_ratio = (prox_lp - behavior_logp).clamp(-20.0, 20.0)
            w_t = lag_log_ratio.exp().clamp(0.0, proximal_weight_clip).detach()
            update_log_ratio = (current - prox_lp).clamp(-20.0, 20.0)
            ratio = update_log_ratio.exp()
            clipped = ratio.clamp(1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps)
            surr = w_t * torch.minimum(ratio * adv, clipped * adv)
            if fork_log_probs is not None:
                assert (
                    fork_behavior_logps is not None
                    and fork_advantages is not None
                    and fork_mask is not None
                    and is_fork_step is not None
                )
                if at_proximal:
                    eff_fork_prox_lp = fork_log_probs.detach()
                elif fork_proximal_logps is not None:
                    eff_fork_prox_lp = fork_proximal_logps
                else:
                    eff_fork_prox_lp = fork_behavior_logps
                fork_lag_log_ratio = (eff_fork_prox_lp - fork_behavior_logps).clamp(-20.0, 20.0)
                fork_w = fork_lag_log_ratio.exp().clamp(0.0, proximal_weight_clip).detach()
                fork_update_log_ratio = (fork_log_probs - eff_fork_prox_lp).clamp(-20.0, 20.0)
                fork_ratio = fork_update_log_ratio.exp()
                fork_clipped = fork_ratio.clamp(1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps)
                fork_term = fork_w * torch.minimum(
                    fork_ratio * fork_advantages,
                    fork_clipped * fork_advantages,
                )
                fork_surr = torch.where(fork_mask, fork_term, zero).sum(dim=-1)
                if fork_loss_weight != 1.0:
                    fork_surr = fork_surr * fork_loss_weight
                surr = torch.where(is_fork_step, fork_surr, surr)
                fork_steps_count = (is_fork_step.float() * kl_active).sum()
            policy_loss = -(surr * p_scale).sum()
            lag_kl_sum = ((lag_log_ratio.detach().expm1() - lag_log_ratio.detach()) * kl_active).sum()
            lag_choice_count = kl_active.sum()
            if not at_proximal:
                if prox_all_logps is not None and cur_all_logps is not None:
                    # Exact zero-variance D_KL(nu || pi) over all legal actions on each sampled state.
                    valid_act = torch.isfinite(prox_all_logps) & torch.isfinite(cur_all_logps)
                    nu_prob = torch.where(valid_act, prox_all_logps.clamp_max(0.0).exp(), zero)
                    step_kl = (
                        nu_prob * torch.where(valid_act, prox_all_logps - cur_all_logps, zero)
                    ).sum(dim=-1).clamp_min(0.0)
                    update_kl_sum = (step_kl * kl_active).sum()
                else:
                    # Unbiased importance-weighted Schulman k3 estimator under a ~ mu:
                    # E_{a~mu}[(nu(a)/mu(a)) * (r - 1 - log r)] = E_{a~nu}[r - 1 - log r] = D_KL(nu || pi).
                    w_kl = lag_log_ratio.exp().detach()
                    update_kl_sum = (
                        w_kl * (update_log_ratio.detach().expm1() - update_log_ratio.detach()) * kl_active
                    ).sum()
                clipped_count = (((ratio.detach() - 1.0).abs() > ppo_clip_eps).float() * kl_active).sum()
                ppo_choice_count = kl_active.sum()
        else:
            # The first on-policy ratio is exactly one, with gradient through the numerator.
            ratio = (current - current.detach()).exp()
            surr = ratio * adv
            if fork_log_probs is not None:
                assert (
                    fork_advantages is not None
                    and fork_mask is not None
                    and is_fork_step is not None
                )
                fork_ratio = (fork_log_probs - fork_log_probs.detach()).exp()
                fork_term = fork_ratio * fork_advantages
                fork_surr = torch.where(fork_mask, fork_term, zero).sum(dim=-1)
                if fork_loss_weight != 1.0:
                    fork_surr = fork_surr * fork_loss_weight
                surr = torch.where(is_fork_step, fork_surr, surr)
                fork_steps_count = (is_fork_step.float() * (p_scale > 0).float()).sum()
            policy_loss = -(surr * p_scale).sum()
        if entropy_enabled:
            policy_loss = policy_loss - (ent * ent_scale).sum()
        if tail_barrier is not None:
            tail_term = (tail_barrier * tail_scale).sum()
            tail_loss_sum = tail_term.detach()
            policy_loss = policy_loss + tail_term

    total = policy_loss
    core = torch.stack((
        total.detach(), policy_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        update_kl_sum, clipped_count, ppo_choice_count,
        combat_norm_ent_sum, between_norm_ent_sum, combat_norm_count, between_norm_count,
        lag_kl_sum, tail_loss_sum,
        raw_max_gap_sum, softcap_sat_sum, dead_option_sum, lag_choice_count, strat_multi_count,
        fork_steps_count,
    ))
    return total, torch.cat((core, char_dead_sum, char_dead_cnt), dim=0).unsqueeze(0)


def _policy_report_core(
    current: torch.Tensor,
    ent: torch.Tensor,
    metadata: torch.Tensor,
    choice_counts: torch.Tensor | None,
    strat_multi_mask: torch.Tensor | None,
    raw_max_gap: torch.Tensor | None,
    softcap_sat: torch.Tensor | None,
    dead_option: torch.Tensor | None,
    eff_proximal_logp: torch.Tensor | None,
    prox_all_logps: torch.Tensor | None,
    cur_all_logps: torch.Tensor | None,
    tail_barrier: torch.Tensor | None,
    *,
    policy_active: bool,
    off_policy: bool,
    at_proximal: bool,
    entropy_enabled: bool,
    ppo_clip_eps: float,
    proximal_weight_clip: float,
    fork_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _policy_report_core_impl(
        current,
        ent,
        metadata,
        choice_counts,
        strat_multi_mask,
        raw_max_gap,
        softcap_sat,
        dead_option,
        eff_proximal_logp,
        prox_all_logps,
        cur_all_logps,
        tail_barrier,
        None,
        None,
        None,
        None,
        None,
        None,
        policy_active=policy_active,
        off_policy=off_policy,
        at_proximal=at_proximal,
        entropy_enabled=entropy_enabled,
        ppo_clip_eps=ppo_clip_eps,
        proximal_weight_clip=proximal_weight_clip,
        fork_loss_weight=fork_loss_weight,
    )


def _policy_report_core_fork(
    current: torch.Tensor,
    ent: torch.Tensor,
    metadata: torch.Tensor,
    choice_counts: torch.Tensor | None,
    strat_multi_mask: torch.Tensor | None,
    raw_max_gap: torch.Tensor | None,
    softcap_sat: torch.Tensor | None,
    dead_option: torch.Tensor | None,
    eff_proximal_logp: torch.Tensor | None,
    prox_all_logps: torch.Tensor | None,
    cur_all_logps: torch.Tensor | None,
    tail_barrier: torch.Tensor | None,
    fork_log_probs: torch.Tensor,
    fork_behavior_logps: torch.Tensor,
    fork_advantages: torch.Tensor,
    fork_proximal_logps: torch.Tensor | None,
    fork_mask: torch.Tensor,
    is_fork_step: torch.Tensor,
    *,
    policy_active: bool,
    off_policy: bool,
    at_proximal: bool,
    entropy_enabled: bool,
    ppo_clip_eps: float,
    proximal_weight_clip: float,
    fork_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _policy_report_core_impl(
        current,
        ent,
        metadata,
        choice_counts,
        strat_multi_mask,
        raw_max_gap,
        softcap_sat,
        dead_option,
        eff_proximal_logp,
        prox_all_logps,
        cur_all_logps,
        tail_barrier,
        fork_log_probs,
        fork_behavior_logps,
        fork_advantages,
        fork_proximal_logps,
        fork_mask,
        is_fork_step,
        policy_active=policy_active,
        off_policy=off_policy,
        at_proximal=at_proximal,
        entropy_enabled=entropy_enabled,
        ppo_clip_eps=ppo_clip_eps,
        proximal_weight_clip=proximal_weight_clip,
        fork_loss_weight=fork_loss_weight,
    )


_get_compiled_policy_report = _compiled_loss_pair(_policy_report_core)
_get_compiled_policy_report_fork = _compiled_loss_pair(_policy_report_core_fork)


def _batch_report(
    losses: _ModelLosses, options: RLOOOptions,
    *, reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool,
    at_proximal: bool = False,
    prepared: PolicyReportHost, uploaded: DeviceColumns | None,
    proximal_batch: ProximalBatch | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    device = losses.log_probs.device
    metadata = prepared.bind(device, uploaded)
    current, ent = losses.log_probs.float(), losses.entropies.float()
    if debug_validation and (
        current.shape != (prepared.num_choices,)
        or ent.shape != current.shape
    ):
        raise RLOOError("RLOO model results must correspond to requested choices")

    if metadata is None:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        empty_row = torch.zeros((1, POLICY_REPORT_WIDTH), dtype=torch.float32, device=device)
        return zero, empty_row, None

    if options.policy_update_enabled:
        reports.policy_objective_decisions += prepared.active_count

    policy_active = prepared.has_policy_signal and options.policy_update_enabled
    choice_counts = (
        None if losses.choice_counts is None else losses.choice_counts.to(device=device, dtype=torch.float32)
    )
    eff_proximal_logp: torch.Tensor | None = None
    prox_all_logps: torch.Tensor | None = None
    cur_all_logps: torch.Tensor | None = None
    if policy_active and off_policy and not at_proximal and proximal_batch is not None:
        eff_proximal_logp = proximal_batch.selected_logps.to(device=device, dtype=torch.float32)
        if (
            proximal_batch.all_logps is not None
            and losses.all_log_probs is not None
            and proximal_batch.all_logps.shape == losses.all_log_probs.shape
        ):
            prox_all_logps = proximal_batch.all_logps.to(device=device, dtype=torch.float32)
            cur_all_logps = losses.all_log_probs.detach().float()
    tail_barrier = (
        losses.tail_barrier.float()
        if policy_active and losses.tail_barrier is not None and options.tail_barrier_weight > 0.0
        else None
    )

    core_args = (
        current,
        ent,
        metadata,
        choice_counts,
        losses.strat_multi_mask,
        losses.raw_max_gap,
        losses.softcap_sat,
        losses.dead_option,
        eff_proximal_logp,
        prox_all_logps,
        cur_all_logps,
        tail_barrier,
    )
    core_kwargs = {
        "policy_active": policy_active,
        "off_policy": off_policy,
        "at_proximal": at_proximal,
        "entropy_enabled": options.entropy_enabled,
        "ppo_clip_eps": options.ppo_clip_eps,
        "proximal_weight_clip": options.proximal_weight_clip,
        "fork_loss_weight": options.fork_loss_weight,
    }
    use_fork = policy_active and prepared.has_fork_steps
    if use_fork:
        if losses.fork_log_probs is None:
            raise RLOOError("Fork policy update requires fork_log_probs from the model forward")
        fork_log_probs = losses.fork_log_probs.float()
        bound_fork = prepared.bind_fork(device, uploaded)
        assert bound_fork is not None
        fork_ord, fork_beh, fork_adv, fork_mask, is_fork = bound_fork
        if debug_validation and fork_log_probs.shape != fork_ord.shape:
            raise RLOOError("RLOO model fork_log_probs shape must match packed fork_ordinals")
        fork_prox_lp: torch.Tensor | None = None
        if off_policy and not at_proximal:
            raw_prox_all = (
                prox_all_logps
                if prox_all_logps is not None
                else (
                    proximal_batch.all_logps.to(device=device, dtype=torch.float32)
                    if proximal_batch is not None and proximal_batch.all_logps is not None
                    else None
                )
            )
            if raw_prox_all is not None:
                safe_ord = fork_ord.clamp_min(0).long()
                gathered_prox = raw_prox_all.gather(1, safe_ord)
                fork_prox_lp = torch.where(fork_mask, gathered_prox, gathered_prox.new_zeros(()))
        fork_args = (
            *core_args,
            fork_log_probs,
            fork_beh,
            fork_adv,
            fork_prox_lp,
            fork_mask,
            is_fork,
        )
        if compile_losses_enabled(device):
            needs_grad = torch.is_grad_enabled() and (
                current.requires_grad
                or ent.requires_grad
                or fork_log_probs.requires_grad
                or (tail_barrier is not None and tail_barrier.requires_grad)
            )
            total, report_row = _get_compiled_policy_report_fork(needs_grad)(*fork_args, **core_kwargs)
        else:
            total, report_row = _policy_report_core_fork(*fork_args, **core_kwargs)
    elif compile_losses_enabled(device):
        needs_grad = torch.is_grad_enabled() and (
            current.requires_grad
            or ent.requires_grad
            or (tail_barrier is not None and tail_barrier.requires_grad)
        )
        total, report_row = _get_compiled_policy_report(needs_grad)(*core_args, **core_kwargs)
    else:
        total, report_row = _policy_report_core(*core_args, **core_kwargs)

    errors: torch.Tensor | None = None
    if audit_behavior and not off_policy:
        behavior_logp = metadata[4]
        errors = (current.detach() - behavior_logp).abs()
        errors = torch.where(torch.isfinite(errors), errors, float("inf"))
    return total, report_row, errors


def _differentiate_device_batch(
    batch: _ActorBatch, options: RLOOOptions, model: RecipePolicy,
    *,
    minibatch_critic_step_count: float,
    reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool,
    at_proximal: bool = False,
    prepared_batch: PreparedTrainingBatch,
    critic_trunk_grad: bool = True,
    proximal_batch: ProximalBatch | None = None,
) -> tuple[bool, float | None]:
    """One shared scene forward with configurable Critic gradient flow into the public trunk."""
    blocks = batch.blocks
    uploaded = prepared_batch.uploaded
    assert isinstance(prepared_batch.policy_report, PolicyReportHost)
    with torch.set_grad_enabled(any(block.has_signal for block in blocks)):
        policy_grad = prepared_batch.policy_report.has_policy_signal and options.policy_update_enabled
        losses = model.training_batch_losses(
            batch.requests, critic_inputs=batch.private, prepared=prepared_batch,
            policy_grad=policy_grad, critic_trunk_grad=critic_trunk_grad,
            compute_tail_barrier=True,
            tail_uniform_mass=options.tail_uniform_mass,
        )
        total, values, audit_errors = _batch_report(
            losses, options,
            reports=reports, debug_validation=debug_validation, audit_behavior=audit_behavior,
            off_policy=off_policy, at_proximal=at_proximal,
            prepared=prepared_batch.policy_report, uploaded=uploaded,
            proximal_batch=proximal_batch,
        )
        reports.policy.append(values)
        if batch.private is not None:
            critic_out = losses.critic_output
            if critic_out is None or critic_out.win_logit.shape != (len(batch.private),):
                raise RLOOError("Expected one Critic output per settled step")
            assert isinstance(prepared_batch.critic_report, CriticReportHost)
            metadata = prepared_batch.critic_report.bind(critic_out.win_logit.device, uploaded)
            value_loss, stats = rloo_credit._critic_value_report(
                model.critic, critic_out, model._critic_configuration, metadata, minibatch_critic_step_count,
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
    debug_validation: bool = False,
) -> None:
    optimizer.step()
    model.clear_compute_weights("all", release=False)
    if debug_validation:
        with torch.no_grad():
            all_params = list(model.parameters()) if params is None else list(params)
            if not _all_finite([*all_params, *optimizer.all_state_tensors()]):
                raise RLOOError("Nonfinite RLOO optimizer update")
    model.refresh_training_weights()


def _publish_update(
    model: RecipePolicy, optimizer: MoonlightOptimizer, *, debug_validation: bool,
    params: Sequence[nn.Parameter] | None = None,
) -> None:
    """Production skips full-state _all_finite() sync (gradients were validated in _clip_gradient_groups)."""
    if not debug_validation:
        _step_and_validate(model, optimizer, params=params, debug_validation=False)
        return

    saved_params = _snapshot(dict(model.named_parameters()))
    saved_opt = _snapshot(optimizer.state_views())
    try:
        _step_and_validate(model, optimizer, params=params, debug_validation=True)
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        optimizer.load_state_tensors(saved_opt, rollback=True)
        raise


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
    debug_validation: bool = False,
    critic_only: bool = False,
) -> GradientStepStats:
    """Group actor/critic grads, zero-fill missing non-expert params, clip, step, and publish."""
    actor: list[torch.Tensor] = []
    critic: list[torch.Tensor] = []
    all_params: list[nn.Parameter] = []
    missing: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        all_params.append(param)
        is_critic = name.startswith("critic.")
        if param.grad is not None:
            if critic_only and not is_critic:
                param.grad = None
                continue
            (critic if is_critic else actor).append(param.grad)
        elif param.requires_grad and not optimizer.is_moe_parameter(name) and (not critic_only or is_critic):
            missing.append(param)
    (actor_norm, actor_scale), (critic_norm, critic_scale) = _clip_gradient_groups(
        ((actor, max_grad_norm), (critic, critic_max_grad_norm)), debug_validation,
    )
    # Leave absent experts (and frozen Actor params during Critic warmup) untouched.
    for param in missing:
        param.grad = torch.zeros_like(param)
    _publish_update(model, optimizer, debug_validation=debug_validation, params=all_params)
    return GradientStepStats(
        actor_gradient_norm=actor_norm,
        actor_gradient_clip_scale=actor_scale,
        critic_gradient_norm=critic_norm,
        critic_gradient_clip_scale=critic_scale,
    )
