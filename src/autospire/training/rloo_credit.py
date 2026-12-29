"""Frozen win-probability credit and single-head Monte Carlo supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import combat_gae_numpy, policy_advantages_numpy
from autospire.training.curriculum_metrics import CurriculumObservation, collect_observations
from autospire.training.rloo_math import RLOOError, RLOOOptions, Rollout, explained_variance_from_moments
from autospire.training.rloo_plan import Block as _Block
from autospire.training.rloo_plan import RecipeMemoryPlan as _RecipeMemoryPlan
from kernels.torch_device import DeviceColumns, to_device

# Two domains, each carrying count, wins, log loss, residual sum and squared error.
CRITIC_STAT_WIDTH = 10


@dataclass(frozen=True, slots=True)
class CriticReportSummary:
    count: int
    value_loss: float | None = None
    brier_score: float | None = None
    explained_variance: float | None = None


def _summary(moments: Sequence[float]) -> CriticReportSummary:
    count, wins, loss, residual, squared_error = moments
    if count <= 0.0:
        return CriticReportSummary(0)
    ev = explained_variance_from_moments(
        wins * (count - wins) / count,
        max(0.0, squared_error - residual * residual / count),
        max(1, int(round(count))),
    )
    return CriticReportSummary(int(round(count)), loss / count, squared_error / count, ev)


def unpack_critic_report_stats(
    flat: Sequence[float],
) -> tuple[CriticReportSummary, CriticReportSummary, CriticReportSummary]:
    combat, between = flat[:5], flat[5:]
    overall = [a + b for a, b in zip(combat, between, strict=True)]
    return _summary(overall), _summary(combat), _summary(between)


@dataclass(frozen=True, slots=True, eq=False)
class CriticReportHost:
    """Per-row binary outcome and combat mask, staged with the joint microbatch."""

    metadata: NDArray[np.float32]

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> torch.Tensor:
        if uploaded is not None:
            return uploaded[self.metadata].view(self.metadata.shape)
        return to_device(self.metadata, device)


def _build_critic_report_host(blocks: Sequence[_Block]) -> CriticReportHost:
    """Pack per-row Critic training & true-terminal calibration columns:

    0: train_targets (V_rb on forked prefix/fork point, terminal_y elsewhere)
    1: combat mask (0/1)
    2: train_weights (visitation_weight / sqrt(L_eff); 0 on duplicate A'[0])
    3: true_targets (strictly binary terminal outcome in {0, 1})
    4: eval_weights (on-policy visitation weights excluding duplicate A'[0])
    """
    metadata = np.empty((5, sum(len(block.positions) for block in blocks)), dtype=np.float32)
    offset = 0
    for block in blocks:
        data = block.episode.critic
        assert data is not None
        pos = np.asarray(block.positions, dtype=np.intp)
        end = offset + len(block.positions)
        if data.step_targets is not None:
            metadata[0, offset:end] = data.step_targets[pos]
        else:
            metadata[0, offset:end] = data.terminal_y
        metadata[1, offset:end] = data.step_arrays.in_combat[pos]
        if data.step_weights is not None:
            metadata[2, offset:end] = data.step_weights[pos]
        else:
            metadata[2, offset:end] = 1.0 / sqrt(max(1, len(block.episode.steps)))
        metadata[3, offset:end] = data.terminal_y
        if data.eval_weights is not None:
            metadata[4, offset:end] = data.eval_weights[pos]
        else:
            metadata[4, offset:end] = 1.0
        offset = end
    return CriticReportHost(metadata)


def _critic_value_report(
    logits: torch.Tensor, metadata: torch.Tensor, minibatch_weight_sum: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Train Critic on weighted soft/binary targets; report true-terminal binary calibration."""
    train_targets, combat, train_weights, true_targets, eval_weights = metadata.unbind(0)
    if logits.shape != train_targets.shape:
        raise RLOOError("Expected a single Critic logit per settled step")
    logits = logits.float()
    train_losses = F.binary_cross_entropy_with_logits(logits, train_targets, reduction="none")
    true_losses = F.binary_cross_entropy_with_logits(logits.detach(), true_targets, reduction="none")
    residual = logits.detach().sigmoid() - true_targets
    columns = torch.stack((
        eval_weights,
        eval_weights * true_targets,
        eval_weights * true_losses,
        eval_weights * residual,
        eval_weights * residual.square(),
    ))
    stats = torch.cat(((columns * combat).sum(dim=1), (columns * (1 - combat)).sum(dim=1)))
    return (train_losses * train_weights).sum() / minibatch_weight_sum, stats.unsqueeze(0)


@dataclass(frozen=True, slots=True)
class ForkRankPair:
    """Post-fork sibling transition pair (s_{t*+1}^A, s_1^A') with binary preference label."""

    parent_episode_index: int
    parent_step: RecipeStep
    parent_critic: CriticInputs
    child_step: RecipeStep
    child_critic: CriticInputs
    parent_won: float


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    curriculum_observations: tuple[CurriculumObservation, ...] = ()
    mean_abs_advantage: float | None = None
    nonzero_advantage_fraction: float | None = None
    fork_count: int = 0
    fork_diverged_count: int = 0
    fork_rank_correct: float = 0.0
    fork_rank_total: int = 0
    fork_rank_pairs: list[ForkRankPair] = field(default_factory=list)

    @property
    def fork_divergence_rate(self) -> float | None:
        return self.fork_diverged_count / self.fork_count if self.fork_count else None

    @property
    def fork_rank_accuracy(self) -> float | None:
        return self.fork_rank_correct / self.fork_rank_total if self.fork_rank_total else None

    def add(self, blocks: Sequence[_Block], probabilities: NDArray[np.floating], options: RLOOOptions) -> None:
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise RLOOError("Frozen Critic win probabilities must be finite and in [0, 1]")
        count = sum(len(block.episode.steps) for block in blocks)
        if probabilities.shape != (count,):
            raise RLOOError("Expected one frozen Critic win probability per settled step")
        values = np.asarray(probabilities, dtype=np.float64)
        terminal = np.empty(count, dtype=np.float64)
        combat = np.empty(count, dtype=np.bool_)
        choices = np.empty(count, dtype=np.bool_)
        advantages = np.empty(count, dtype=np.float64)
        acts = np.full(count, -1, dtype=np.int32)
        diag_keep = np.ones(count, dtype=np.bool_)
        has_acts = False

        ep_slices: dict[int, tuple[_Block, slice]] = {}
        offset = 0
        for block in blocks:
            n = len(block.episode.steps)
            ep_slices[block.episode.index] = (block, slice(offset, offset + n))
            offset += n

        offset = 0
        for block in blocks:
            episode = block.episode
            data = episode.critic
            assert data is not None
            steps = data.step_arrays
            section = slice(offset, offset + len(steps))
            v_ep = values[section]
            terminal[section] = data.terminal_y
            combat[section] = steps.in_combat
            choices[section] = episode.choice_mask
            for local_idx, step in enumerate(episode.steps):
                frame = getattr(step.decision, "native_frame", None)
                if frame is not None:
                    acts[offset + local_idx] = int(frame.act)
                    has_acts = True

            link = data.fork_link
            if link is None:
                adv_ep = policy_advantages_numpy(
                    steps.in_combat, steps.battle, v_ep,
                    terminal_y=data.terminal_y, mean_other_y=data.mean_other_y,
                    combat_lambda=options.combat_lambda, between_causal_beta=options.between_causal_beta,
                )
            elif link.role == "parent":
                t_star = link.fork_step
                p0 = link.fork_p0
                y_a = data.terminal_y
                y_b = link.sibling_y
                v_rb = p0 * y_a + (1.0 - p0) * y_b
                adv_ep = combat_gae_numpy(
                    steps.in_combat, steps.battle, v_ep,
                    terminal_y=y_a, combat_lambda=options.combat_lambda,
                )
                # Shared prefix t < t*: Rao-Blackwellized return with root-level peer control variate.
                if t_star > 0:
                    prefix_between = ~steps.in_combat[:t_star]
                    if bool(prefix_between.any()):
                        root_ctrl = options.between_causal_beta * (data.mean_other_y - v_ep[0])
                        adv_ep[:t_star][prefix_between] = v_rb - v_ep[:t_star][prefix_between] - root_ctrl
                # Fork point t == t*: exact unbiased Rao-Blackwellized counterfactual advantage.
                adv_ep[t_star] = (1.0 - p0) * (y_a - y_b)
                # Suffix t > t*: local control variate from sibling branch centered at V(s_{t*}).
                if t_star + 1 < len(steps):
                    suffix_between = ~steps.in_combat[t_star + 1:]
                    if bool(suffix_between.any()):
                        local_ctrl = options.fork_suffix_causal_beta * (y_b - v_ep[t_star])
                        adv_ep[t_star + 1:][suffix_between] = (
                            y_a - v_ep[t_star + 1:][suffix_between] - local_ctrl
                        )
                self.fork_count += 1
                if y_a != y_b:
                    self.fork_diverged_count += 1
                    sib_entry = ep_slices.get(link.sibling_index)
                    if sib_entry is not None:
                        sib_block, sib_slice = sib_entry
                        sib_ep = sib_block.episode
                        if (
                            sib_ep.critic is not None
                            and t_star + 1 < len(episode.steps)
                            and len(sib_ep.steps) > 1
                        ):
                            v_parent_next = float(v_ep[t_star + 1])
                            v_child_next = float(values[sib_slice][1])
                            parent_won = 1.0 if y_a > y_b else 0.0
                            self.fork_rank_total += 1
                            if v_parent_next == v_child_next:
                                self.fork_rank_correct += 0.5
                            elif (v_parent_next > v_child_next) == (y_a > y_b):
                                self.fork_rank_correct += 1.0
                            self.fork_rank_pairs.append(ForkRankPair(
                                parent_episode_index=episode.index,
                                parent_step=episode.steps[t_star + 1],
                                parent_critic=data.inputs[t_star + 1],
                                child_step=sib_ep.steps[1],
                                child_critic=sib_ep.critic.inputs[1],
                                parent_won=parent_won,
                            ))
            else:
                # Forked child suffix (role == "child"): step 0 is s_{t*} with action a1 != a0.
                p0 = link.fork_p0
                y_c = data.terminal_y
                y_p = link.sibling_y
                adv_ep = combat_gae_numpy(
                    steps.in_combat, steps.battle, v_ep,
                    terminal_y=y_c, combat_lambda=options.combat_lambda,
                )
                adv_ep[0] = (1.0 - p0) * (y_c - y_p)
                # Exclude duplicate fork-point state s_{t*} from Critic calibration diagnostics.
                diag_keep[offset] = False
                if len(steps) > 1:
                    suffix_between = ~steps.in_combat[1:]
                    if bool(suffix_between.any()):
                        local_ctrl = options.fork_suffix_causal_beta * (y_p - v_ep[0])
                        adv_ep[1:][suffix_between] = y_c - v_ep[1:][suffix_between] - local_ctrl

            advantages[section] = adv_ep
            if len(steps) > 1:
                exits = steps.in_combat[:-1] & (~steps.in_combat[1:])
                if bool(exits.any()):
                    self.diagnostics.add_combat_exit_jumps(v_ep[1:][exits] - v_ep[:-1][exits])
            if link is None or link.role == "parent":
                between_choices = (~steps.in_combat) & episode.choice_mask
                if bool(between_choices.any()) and len(steps) > 0:
                    residuals = data.terminal_y - v_ep[between_choices]
                    controls = np.full(residuals.shape, data.mean_other_y - v_ep[0], dtype=np.float64)
                    self.diagnostics.add_between_control_variate(residuals, controls)
            self.advantages[episode.index] = advantages[section]
            offset += len(steps)

        if bool(diag_keep.all()):
            self.diagnostics.add_arrays(
                values=values, advantages=advantages, targets=terminal, in_combat=combat, choices=choices,
                acts=acts if has_acts else None,
            )
        elif bool(diag_keep.any()):
            self.diagnostics.add_arrays(
                values=values[diag_keep],
                advantages=advantages[diag_keep],
                targets=terminal[diag_keep],
                in_combat=combat[diag_keep],
                choices=choices[diag_keep],
                acts=acts[diag_keep] if has_acts else None,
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
                    if logits.shape != (len(chunk_inputs),):
                        raise RLOOError(
                            f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                            f"expected ({len(chunk_inputs)},)"
                        )
                    raw_logits.append(logits.float())
                    chunk_requests = []
                    chunk_inputs = []
                    chunk_len = 0
        if chunk_requests:
            logits = model.training_critic_values(chunk_requests, critic_inputs=chunk_inputs)
            if logits.shape != (len(chunk_inputs),):
                raise RLOOError(
                    f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                    f"expected ({len(chunk_inputs)},)"
                )
            raw_logits.append(logits.float())
    if not raw_logits:
        return np.empty(0, dtype=np.float32)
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
    return np.exp(-np.logaddexp(0.0, -logits_64)).astype(np.float32)


@torch.no_grad()
def _compute_round_credit(
    model: RecipePolicy,
    plan: _RecipeMemoryPlan,
    options: RLOOOptions,
    *,
    sampled_critic_values: Mapping[int, float] | None = None,
    curriculum_groups: Sequence[Sequence[Rollout[RecipeStep]]] = (),
) -> _RoundCredit:
    """Online rounds consume only sampling-time values. Offline tests can freeze the learner."""
    credit = _RoundCredit()
    blocks = [block for block in plan.episodes if block.episode.critic is not None]
    if not blocks:
        probabilities = np.empty(0, dtype=np.float64)
    elif sampled_critic_values is not None:
        probabilities = _assemble_sampled_critic_values(blocks, sampled_critic_values)
    else:
        probabilities = _offline_critic_values(model, blocks)
    credit.add(blocks, probabilities, options)
    if curriculum_groups:
        credit.curriculum_observations = collect_observations(curriculum_groups, probabilities)
    return credit
