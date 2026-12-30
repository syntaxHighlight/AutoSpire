"""Unified continuous GAE credit and equal-weight HL-Gauss + auxiliary Critic supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from autospire.config import CriticConfig
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.critic import CriticHead, CriticOutput
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import continuous_gae_numpy
from autospire.training.rloo_math import (
    CurriculumObservation,
    RLOOError,
    RLOOOptions,
    Rollout,
    explained_variance_from_moments,
)
from autospire.training.rloo_plan import Block as _Block
from autospire.training.rloo_plan import RecipeMemoryPlan as _RecipeMemoryPlan
from kernels.torch_device import DeviceColumns, to_device

# Two domains (combat, between-combat), each carrying 8 moments:
# [count, wins, hl_loss, win_bce, win_residual, win_sq_err, floors_loss, hp_loss]
CRITIC_DOMAIN_WIDTH = 8
CRITIC_STAT_WIDTH = 2 * CRITIC_DOMAIN_WIDTH


@dataclass(frozen=True, slots=True)
class CriticReportSummary:
    count: int
    value_loss: float | None = None
    win_loss: float | None = None
    floors_loss: float | None = None
    hp_loss: float | None = None
    brier_score: float | None = None
    explained_variance: float | None = None


def _summary(moments: Sequence[float]) -> CriticReportSummary:
    count, wins, hl_loss, win_bce, residual, squared_error, floors_loss, hp_loss = moments
    if count <= 0.0:
        return CriticReportSummary(0)
    ev = explained_variance_from_moments(
        wins * (count - wins) / count,
        max(0.0, squared_error - residual * residual / count),
        max(1, int(round(count))),
    )
    return CriticReportSummary(
        int(round(count)),
        value_loss=hl_loss / count,
        win_loss=win_bce / count,
        floors_loss=floors_loss / count,
        hp_loss=hp_loss / count,
        brier_score=squared_error / count,
        explained_variance=ev,
    )


def unpack_critic_report_stats(
    flat: Sequence[float],
) -> tuple[CriticReportSummary, CriticReportSummary, CriticReportSummary]:
    combat = flat[:CRITIC_DOMAIN_WIDTH]
    between = flat[CRITIC_DOMAIN_WIDTH:CRITIC_STAT_WIDTH]
    overall = [a + b for a, b in zip(combat, between, strict=True)]
    return _summary(overall), _summary(combat), _summary(between)


@dataclass(frozen=True, slots=True, eq=False)
class CriticReportHost:
    """Equal-weight per-step HL-Gauss + auxiliary Critic targets staged into the Pinned Slab."""

    metadata: NDArray[np.float32]

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> torch.Tensor:
        if uploaded is not None:
            return uploaded[self.metadata].view(self.metadata.shape)
        return to_device(self.metadata, device)


def _build_critic_report_host(
    blocks: Sequence[_Block],
    lambda_returns_by_episode: Mapping[int, NDArray[np.float64]],
) -> CriticReportHost:
    """Pack 5 equal-weight per-step Critic supervision columns:

    0: value_targets (GAE λ-return R_t = A_gae_t + V_frozen_t)
    1: win_targets (binary terminal victory in {0, 1})
    2: floors_targets (normalized remaining floors in [0, 1])
    3: hp_targets (end-of-combat HP fraction in [0, 1])
    4: in_combat mask (0/1; masks hp_aux to combat steps)
    """
    metadata = np.empty((5, sum(len(block.positions) for block in blocks)), dtype=np.float32)
    offset = 0
    for block in blocks:
        data = block.episode.critic
        assert data is not None
        pos = np.asarray(block.positions, dtype=np.intp)
        end = offset + len(block.positions)
        returns = lambda_returns_by_episode[block.episode.index]
        metadata[0, offset:end] = returns[pos].astype(np.float32, copy=False)
        metadata[1, offset:end] = data.terminal_y
        metadata[2, offset:end] = data.remaining_floors[pos]
        metadata[3, offset:end] = data.combat_exit_hp[pos]
        metadata[4, offset:end] = data.step_arrays.in_combat[pos]
        offset = end
    return CriticReportHost(metadata)


def _critic_value_report(
    critic: CriticHead,
    output: CriticOutput,
    config: CriticConfig,
    metadata: torch.Tensor,
    minibatch_step_count: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute equal-weight HL-Gauss CE + three auxiliary head losses and calibrated win stats."""
    value_targets, win_targets, floors_targets, hp_targets, combat = metadata.unbind(0)
    if output.win_logit.shape != win_targets.shape:
        raise RLOOError("Expected one Critic output per settled step")

    hl_losses = critic.hl_gauss_loss(output.value_logits, value_targets)
    win_logits = output.win_logit.float()
    win_losses = F.binary_cross_entropy_with_logits(win_logits, win_targets, reduction="none")
    floors_losses = F.smooth_l1_loss(output.floors_logit.float().sigmoid(), floors_targets, reduction="none")
    hp_losses = F.smooth_l1_loss(output.hp_logit.float().sigmoid(), hp_targets, reduction="none") * combat

    step_loss = (
        config.value_loss_weight * hl_losses
        + config.win_aux_weight * win_losses
        + config.floors_aux_weight * floors_losses
        + config.hp_aux_weight * hp_losses
    )
    total_loss = step_loss.sum() / minibatch_step_count

    with torch.no_grad():
        residual = win_logits.detach().sigmoid() - win_targets
        ones = torch.ones_like(win_targets)
        columns = torch.stack((
            ones,
            win_targets,
            hl_losses.detach(),
            win_losses.detach(),
            residual,
            residual.square(),
            floors_losses.detach(),
            hp_losses.detach(),
        ))
        between = 1.0 - combat
        stats = torch.cat(((columns * combat).sum(dim=1), (columns * between).sum(dim=1)))
    return total_loss, stats.unsqueeze(0)


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    lambda_returns: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    curriculum_observations: tuple[CurriculumObservation, ...] = ()
    mean_abs_advantage: float | None = None
    nonzero_advantage_fraction: float | None = None

    def add(self, blocks: Sequence[_Block], frozen_values: NDArray[np.floating], options: RLOOOptions) -> None:
        if not np.isfinite(frozen_values).all():
            raise RLOOError("Frozen Critic values must be finite")
        count = sum(len(block.episode.steps) for block in blocks)
        if frozen_values.shape != (count,):
            raise RLOOError("Expected one frozen Critic value per settled step")
        values = np.asarray(frozen_values, dtype=np.float64)
        returns_all = np.empty(count, dtype=np.float64)
        combat = np.empty(count, dtype=np.bool_)
        choices = np.empty(count, dtype=np.bool_)
        advantages = np.empty(count, dtype=np.float64)
        acts = np.full(count, -1, dtype=np.int32)
        has_acts = False

        offset = 0
        for block in blocks:
            episode = block.episode
            data = episode.critic
            assert data is not None
            steps = data.step_arrays
            n = len(steps)
            section = slice(offset, offset + n)
            v_ep = values[section]
            combat[section] = steps.in_combat
            choices[section] = episode.choice_mask
            for local_idx, step in enumerate(episode.steps):
                frame = getattr(step.decision, "native_frame", None)
                if frame is not None:
                    acts[offset + local_idx] = int(frame.act)
                    has_acts = True

            adv_ep, lam_ret = continuous_gae_numpy(
                data.step_rewards,
                v_ep,
                gamma=options.gamma,
                gae_lambda=options.gae_lambda,
                monte_carlo_mix=options.monte_carlo_mix,
            )
            advantages[section] = adv_ep
            returns_all[section] = lam_ret
            if n > 1:
                exits = steps.in_combat[:-1] & (~steps.in_combat[1:])
                if bool(exits.any()):
                    self.diagnostics.add_combat_exit_jumps(v_ep[1:][exits] - v_ep[:-1][exits])
            self.advantages[episode.index] = adv_ep
            self.lambda_returns[episode.index] = lam_ret
            offset += n

        self.diagnostics.add_arrays(
            values=values, advantages=advantages, targets=returns_all, in_combat=combat, choices=choices,
            acts=acts if has_acts else None,
        )
        chosen = advantages[choices]
        if chosen.size:
            self.mean_abs_advantage = float(np.abs(chosen).mean())
            self.nonzero_advantage_fraction = float(np.count_nonzero(chosen) / chosen.size)


_OFFLINE_CRITIC_CHUNK_STEPS = 256


def _assemble_sampled_critic_values(
    critic_blocks: Sequence[_Block],
    sampled_critic_values: Mapping[int, float],
) -> NDArray[np.float64]:
    total_n = sum(len(block.episode.steps) for block in critic_blocks)
    values = np.empty(total_n, dtype=np.float64)
    cursor = 0
    for block in critic_blocks:
        for step in block.episode.steps:
            vk = step.visible_key
            if vk is None:
                raise RLOOError("Sampled critic value lookup requires step.visible_key")
            value = sampled_critic_values.get(vk)
            if value is None:
                raise RLOOError(f"Missing sampled critic value for visible_key={vk}")
            values[cursor] = value
            cursor += 1
    return values


@torch.no_grad()
def _offline_critic_values(
    model: RecipePolicy,
    critic_blocks: Sequence[_Block],
) -> NDArray[np.float32]:
    """Explicit offline/test fallback when sampling-time Critic values were not supplied."""
    raw_values: list[torch.Tensor] = []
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
                    vals = model.training_critic_values(chunk_requests, critic_inputs=chunk_inputs)
                    if vals.shape != (len(chunk_inputs),):
                        raise RLOOError(
                            f"Invalid frozen critic predictions: shape {tuple(vals.shape)}, "
                            f"expected ({len(chunk_inputs)},)"
                        )
                    raw_values.append(vals.float())
                    chunk_requests = []
                    chunk_inputs = []
                    chunk_len = 0
        if chunk_requests:
            vals = model.training_critic_values(chunk_requests, critic_inputs=chunk_inputs)
            if vals.shape != (len(chunk_inputs),):
                raise RLOOError(
                    f"Invalid frozen critic predictions: shape {tuple(vals.shape)}, "
                    f"expected ({len(chunk_inputs)},)"
                )
            raw_values.append(vals.float())
    if not raw_values:
        return np.empty(0, dtype=np.float32)
    all_vals = raw_values[0] if len(raw_values) == 1 else torch.cat(raw_values, dim=0)
    vals_np = np.asarray(all_vals.cpu().numpy(), dtype=np.float32)
    if not bool(np.isfinite(vals_np).all()):
        nonfinite = int(np.count_nonzero(~np.isfinite(vals_np)))
        raise RLOOError(
            f"Invalid frozen critic predictions: {nonfinite} non-finite values out of {vals_np.size}"
        )
    return vals_np


def _collect_curriculum_observations(
    curriculum_groups: Sequence[Sequence[Rollout[RecipeStep]]],
) -> tuple[CurriculumObservation, ...]:
    obs: list[CurriculumObservation] = []
    for group in curriculum_groups:
        if not group:
            continue
        char = group[0].character
        asc = group[0].ascension
        if char is None or asc is None:
            continue
        wins = sum(1 for run in group if run.reward >= 0.5)
        obs.append(CurriculumObservation(char, asc, wins, len(group)))
    return tuple(obs)


@torch.no_grad()
def _compute_round_credit(
    model: RecipePolicy,
    plan: _RecipeMemoryPlan,
    options: RLOOOptions,
    *,
    sampled_critic_values: Mapping[int, float] | None = None,
    curriculum_groups: Sequence[Sequence[Rollout[RecipeStep]]] = (),
) -> _RoundCredit:
    """Online rounds consume sampling-time HL-Gauss expected values; offline tests freeze the learner."""
    credit = _RoundCredit()
    critic_blocks = tuple(block for block in plan.episodes if block.episode.critic is not None)
    if critic_blocks:
        frozen_values: NDArray[np.floating] = (
            _assemble_sampled_critic_values(critic_blocks, sampled_critic_values)
            if sampled_critic_values is not None
            else _offline_critic_values(model, critic_blocks)
        )
        credit.add(critic_blocks, frozen_values, options)
    if curriculum_groups:
        credit.curriculum_observations = _collect_curriculum_observations(curriculum_groups)
    return credit
