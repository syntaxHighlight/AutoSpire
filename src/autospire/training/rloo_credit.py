"""Unified continuous GAE credit and equal-weight HL-Gauss + auxiliary Critic supervision."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from autospire.config import CriticConfig
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.critic import CriticHead, CriticOutput
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import dual_timescale_gae_numpy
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

# Two domains (combat, between-combat), each carrying 7 moments:
# [count, wins, hl_loss, win_bce, win_residual, win_sq_err, hp_loss]
CRITIC_DOMAIN_WIDTH = 7
CRITIC_STAT_WIDTH = 2 * CRITIC_DOMAIN_WIDTH


@dataclass(frozen=True, slots=True)
class CriticReportSummary:
    count: int
    value_loss: float | None = None
    win_loss: float | None = None
    hp_loss: float | None = None
    brier_score: float | None = None
    explained_variance: float | None = None


def _summary(moments: Sequence[float]) -> CriticReportSummary:
    count, wins, hl_loss, win_bce, residual, squared_error, hp_loss = moments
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
    macro_returns_by_episode: Mapping[int, NDArray[np.float64]] | None = None,
) -> CriticReportHost:
    """Pack 5 equal-weight per-step Critic supervision columns:

    0: micro_targets (continuous cross-battle GAE λ-return)
    1: macro_targets (strategic SMDP GAE λ-return)
    2: win_targets (binary terminal victory in {0, 1})
    3: hp_targets (end-of-combat HP fraction in [0, 1])
    4: in_combat mask (0/1; masks hp_aux to combat steps & macro_hl to strategic steps)
    """
    metadata = np.empty((5, sum(len(block.positions) for block in blocks)), dtype=np.float32)
    offset = 0
    for block in blocks:
        data = block.episode.critic
        assert data is not None
        pos = np.asarray(block.positions, dtype=np.intp)
        end = offset + len(block.positions)
        micro_ret = lambda_returns_by_episode[block.episode.index]
        macro_ret = (
            macro_returns_by_episode[block.episode.index]
            if macro_returns_by_episode is not None
            else micro_ret
        )
        metadata[0, offset:end] = micro_ret[pos].astype(np.float32, copy=False)
        metadata[1, offset:end] = macro_ret[pos].astype(np.float32, copy=False)
        metadata[2, offset:end] = data.terminal_y
        metadata[3, offset:end] = data.combat_exit_hp[pos]
        metadata[4, offset:end] = data.step_arrays.in_combat[pos]
        offset = end
    return CriticReportHost(metadata)


def _compile_critic_losses_enabled(device: torch.device) -> bool:
    mode = os.environ.get("AUTOSPIRE_COMPILE_LOSSES", "1").strip().lower()
    if mode == "0":
        return False
    if mode == "force":
        return True
    return device.type == "cuda" and os.environ.get("AUTOSPIRE_TORCH_COMPILE", "1") != "0"


def _hl_gauss_loss_tensor(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    value_min: float,
    value_max: float,
    inv_denom: float,
) -> torch.Tensor:
    y = targets.float().clamp(value_min, value_max).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((bin_edges.unsqueeze(0) - y) * inv_denom))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return -(probs * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)


def _critic_value_loss_core(
    value_logits: torch.Tensor,
    macro_value_logits: torch.Tensor,
    win_logit: torch.Tensor,
    hp_logit: torch.Tensor,
    metadata: torch.Tensor,
    bin_edges: torch.Tensor,
    value_min: float,
    value_max: float,
    inv_denom: float,
    value_loss_weight: float,
    macro_value_loss_weight: float,
    win_aux_weight: float,
    hp_aux_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    micro_targets, macro_targets, win_targets, hp_targets, combat = metadata.unbind(0)
    between = 1.0 - combat
    hl_losses = _hl_gauss_loss_tensor(value_logits, micro_targets, bin_edges, value_min, value_max, inv_denom)
    macro_hl_losses = (
        _hl_gauss_loss_tensor(macro_value_logits, macro_targets, bin_edges, value_min, value_max, inv_denom) * between
    )
    win_logits = win_logit.float()
    win_losses = F.binary_cross_entropy_with_logits(win_logits, win_targets, reduction="none")
    hp_losses = F.smooth_l1_loss(hp_logit.float().sigmoid(), hp_targets, reduction="none") * combat

    step_loss = (
        value_loss_weight * hl_losses
        + macro_value_loss_weight * macro_hl_losses
        + win_aux_weight * win_losses
        + hp_aux_weight * hp_losses
    )
    loss_sum = step_loss.sum()

    residual = win_logits.detach().sigmoid() - win_targets
    ones = torch.ones_like(win_targets)
    reported_hl = hl_losses.detach() * combat + macro_hl_losses.detach() * between
    columns = torch.stack((
        ones,
        win_targets,
        reported_hl,
        win_losses.detach(),
        residual,
        residual.square(),
        hp_losses.detach(),
    ))
    stats = torch.cat(((columns * combat).sum(dim=1), (columns * between).sum(dim=1)))
    return loss_sum, stats.unsqueeze(0)


_COMPILED_CRITIC_TRAIN: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_COMPILED_CRITIC_EVAL: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None


def _get_compiled_critic_loss(training: bool) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    global _COMPILED_CRITIC_TRAIN, _COMPILED_CRITIC_EVAL
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        cfg = torch._dynamo.config
        if getattr(cfg, "recompile_limit", 32) < 32:
            cfg.recompile_limit = 32  # ty: ignore[invalid-assignment] -- PyTorch stub types recompile_limit as Literal[8]
    if training:
        if _COMPILED_CRITIC_TRAIN is None:
            def _critic_train_entry(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                return _critic_value_loss_core(*args)

            _COMPILED_CRITIC_TRAIN = torch.compile(_critic_train_entry, dynamic=True)
        return _COMPILED_CRITIC_TRAIN
    if _COMPILED_CRITIC_EVAL is None:
        def _critic_eval_entry(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
            return _critic_value_loss_core(*args)

        _COMPILED_CRITIC_EVAL = torch.compile(_critic_eval_entry, dynamic=True)
    return _COMPILED_CRITIC_EVAL


def _critic_value_report(
    critic: CriticHead,
    output: CriticOutput,
    config: CriticConfig,
    metadata: torch.Tensor,
    minibatch_step_count: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute equal-weight micro + macro HL-Gauss CE + win & combat-exit HP auxiliary losses."""
    if output.win_logit.shape != (metadata.shape[1],):
        raise RLOOError("Expected one Critic output per settled step")

    bin_edges = critic.bin_edges.to(device=metadata.device, dtype=torch.float32)
    inv_denom = 1.0 / (sqrt(2.0) * critic.hl_gauss_sigma)
    args = (
        output.value_logits,
        output.macro_value_logits,
        output.win_logit,
        output.hp_logit,
        metadata,
        bin_edges,
        critic.value_min,
        critic.value_max,
        inv_denom,
        config.value_loss_weight,
        config.macro_value_loss_weight,
        config.win_aux_weight,
        config.hp_aux_weight,
    )
    if _compile_critic_losses_enabled(metadata.device):
        needs_grad = torch.is_grad_enabled() and (
            output.value_logits.requires_grad
            or output.macro_value_logits.requires_grad
            or output.win_logit.requires_grad
            or output.hp_logit.requires_grad
        )
        loss_sum, stats = _get_compiled_critic_loss(needs_grad)(*args)
    else:
        loss_sum, stats = _critic_value_loss_core(*args)
    return loss_sum / minibatch_step_count, stats


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    lambda_returns: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_returns: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    curriculum_observations: tuple[CurriculumObservation, ...] = ()
    mean_abs_advantage: float | None = None
    nonzero_advantage_fraction: float | None = None

    def add(
        self,
        blocks: Sequence[_Block],
        frozen_micro: NDArray[np.floating],
        frozen_macro: NDArray[np.floating],
        options: RLOOOptions,
    ) -> None:
        if not (np.isfinite(frozen_micro).all() and np.isfinite(frozen_macro).all()):
            raise RLOOError("Frozen Critic values must be finite")
        count = sum(len(block.episode.steps) for block in blocks)
        if frozen_micro.shape != (count,) or frozen_macro.shape != (count,):
            raise RLOOError("Expected one frozen Critic value pair per settled step")
        v_micro_all = np.asarray(frozen_micro, dtype=np.float64)
        v_macro_all = np.asarray(frozen_macro, dtype=np.float64)
        returns_all = np.empty(count, dtype=np.float64)
        v_effective_all = np.empty(count, dtype=np.float64)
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
            vm_ep = v_micro_all[section]
            vM_ep = v_macro_all[section]
            combat[section] = steps.in_combat
            choices[section] = episode.choice_mask
            for local_idx, step in enumerate(episode.steps):
                frame = getattr(step.decision, "native_frame", None)
                if frame is not None:
                    acts[offset + local_idx] = int(frame.act)
                    has_acts = True

            adv_ep, micro_ret, macro_ret = dual_timescale_gae_numpy(
                data.step_rewards,
                vm_ep,
                vM_ep,
                steps.in_combat,
                macro_rewards=data.macro_step_rewards,
                gamma=options.gamma,
                combat_lambda=options.gae_lambda,
                macro_lambda=options.macro_gae_lambda,
                combat_mc_mix=options.monte_carlo_mix,
                strategic_mc_mix=options.strategic_monte_carlo_mix,
            )
            advantages[section] = adv_ep
            returns_all[section] = np.where(steps.in_combat, micro_ret, macro_ret)
            v_effective_all[section] = np.where(steps.in_combat, vm_ep, vM_ep)
            if n > 1:
                exits = steps.in_combat[:-1] & (~steps.in_combat[1:])
                if bool(exits.any()):
                    self.diagnostics.add_combat_exit_jumps(vm_ep[1:][exits] - vm_ep[:-1][exits])
            self.advantages[episode.index] = adv_ep
            self.lambda_returns[episode.index] = micro_ret
            self.macro_returns[episode.index] = macro_ret
            offset += n

        self.diagnostics.add_arrays(
            values=v_effective_all, advantages=advantages, targets=returns_all, in_combat=combat, choices=choices,
            acts=acts if has_acts else None,
        )
        chosen = advantages[choices]
        if chosen.size:
            self.mean_abs_advantage = float(np.abs(chosen).mean())
            self.nonzero_advantage_fraction = float(np.count_nonzero(chosen) / chosen.size)


_OFFLINE_CRITIC_CHUNK_STEPS = 256


def _assemble_sampled_critic_values(
    critic_blocks: Sequence[_Block],
    sampled_critic_values: Mapping[int, float | tuple[float, float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    total_n = sum(len(block.episode.steps) for block in critic_blocks)
    v_micro = np.empty(total_n, dtype=np.float64)
    v_macro = np.empty(total_n, dtype=np.float64)
    cursor = 0
    for block in critic_blocks:
        for step in block.episode.steps:
            vk = step.visible_key
            if vk is None:
                raise RLOOError("Sampled critic value lookup requires step.visible_key")
            value = sampled_critic_values.get(vk)
            if value is None:
                raise RLOOError(f"Missing sampled critic value for visible_key={vk}")
            if isinstance(value, tuple):
                v_micro[cursor] = float(value[0])
                v_macro[cursor] = float(value[1])
            else:
                v_micro[cursor] = float(value)
                v_macro[cursor] = float(value)
            cursor += 1
    return v_micro, v_macro


@torch.no_grad()
def _offline_critic_values(
    model: RecipePolicy,
    critic_blocks: Sequence[_Block],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Explicit offline/test fallback when sampling-time Critic values were not supplied."""
    raw_micro: list[torch.Tensor] = []
    raw_macro: list[torch.Tensor] = []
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
                    vm, vM = model.training_critic_values(
                        chunk_requests, critic_inputs=chunk_inputs,
                    )
                    if vm.shape != (len(chunk_inputs),) or vM.shape != (len(chunk_inputs),):
                        raise RLOOError(
                            f"Invalid frozen critic predictions: shape {tuple(vm.shape)}, "
                            f"expected ({len(chunk_inputs)},)"
                        )
                    raw_micro.append(vm.float())
                    raw_macro.append(vM.float())
                    chunk_requests = []
                    chunk_inputs = []
                    chunk_len = 0
        if chunk_requests:
            vm, vM = model.training_critic_values(
                chunk_requests, critic_inputs=chunk_inputs,
            )
            if vm.shape != (len(chunk_inputs),) or vM.shape != (len(chunk_inputs),):
                raise RLOOError(
                    f"Invalid frozen critic predictions: shape {tuple(vm.shape)}, "
                    f"expected ({len(chunk_inputs)},)"
                )
            raw_micro.append(vm.float())
            raw_macro.append(vM.float())
    if not raw_micro:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    all_micro = raw_micro[0] if len(raw_micro) == 1 else torch.cat(raw_micro, dim=0)
    all_macro = raw_macro[0] if len(raw_macro) == 1 else torch.cat(raw_macro, dim=0)
    micro_np = np.asarray(all_micro.cpu().numpy(), dtype=np.float32)
    macro_np = np.asarray(all_macro.cpu().numpy(), dtype=np.float32)
    if not (bool(np.isfinite(micro_np).all()) and bool(np.isfinite(macro_np).all())):
        raise RLOOError("Invalid frozen critic predictions: non-finite values")
    return micro_np, macro_np


def _collect_curriculum_observations(
    curriculum_groups: Sequence[Sequence[Rollout[RecipeStep]]],
) -> tuple[CurriculumObservation, ...]:
    obs: list[CurriculumObservation] = []
    for group in curriculum_groups:
        full_runs = [run for run in group if not run.is_restart]
        if not full_runs:
            continue
        char = full_runs[0].character
        asc = full_runs[0].ascension
        if char is None or asc is None:
            continue
        wins = sum(1 for run in full_runs if run.reward >= 0.5)
        obs.append(CurriculumObservation(char, asc, wins, len(full_runs)))
    return tuple(obs)


@torch.no_grad()
def _compute_round_credit(
    model: RecipePolicy,
    plan: _RecipeMemoryPlan,
    options: RLOOOptions,
    *,
    sampled_critic_values: Mapping[int, float | tuple[float, float]] | None = None,
    curriculum_groups: Sequence[Sequence[Rollout[RecipeStep]]] = (),
) -> _RoundCredit:
    """Online rounds consume sampling-time dual HL-Gauss values; offline tests freeze the learner."""
    credit = _RoundCredit()
    critic_blocks = tuple(block for block in plan.episodes if block.episode.critic is not None)
    if critic_blocks:
        frozen_micro, frozen_macro = (
            _assemble_sampled_critic_values(critic_blocks, sampled_critic_values)
            if sampled_critic_values is not None
            else _offline_critic_values(model, critic_blocks)
        )
        credit.add(critic_blocks, frozen_micro, frozen_macro, options)
    if curriculum_groups:
        credit.curriculum_observations = _collect_curriculum_observations(curriculum_groups)
    return credit
