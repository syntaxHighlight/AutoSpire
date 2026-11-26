"""GRPO reduction, behavior audit and optimizer update for whole-run groups."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import repeat, zip_longest
from math import isfinite, sqrt
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer, Muon, Optimizer
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

from autospire.config import ModelConfig, flag, integer, real, string
from autospire.json_types import JSONObject

if TYPE_CHECKING:
    from autospire.mlx_model.embedding import PreparedEntityGroupPlan
    from autospire.mlx_model.policy import ScenePolicy, TrainingBatchPlan
    from autospire.mlx_model.transitions import PolicyTrainingStep

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
type _ParameterTree = dict[str, _ParameterNode]
type _ParameterNode = mx.array | _ParameterTree | list[_ParameterNode] | tuple[_ParameterNode, ...]
type _LossReport = tuple[mx.array, ...]
type _ModelLosses = tuple[list[mx.array | None], list[mx.array | None]]
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]
type _BatchLosses[Step] = Callable[[Sequence[TrainingLossRequest[Step]]], Sequence[_ModelLosses]]
type _SceneWork = tuple[int, int, int]
type _EpisodeWork = tuple[tuple[int, ...], tuple[_SceneWork, ...]]
type _NumericNode = mx.array | tuple[_NumericNode, ...]
type _SceneHistoryQueries = Sequence[tuple[Sequence[PolicyTrainingStep], int]]


class GRPOError(ValueError):
    """A trajectory or model result fails the whole-run update contract."""


class GRPOBehaviorAuditError(GRPOError):
    """Frozen behavior disagrees at a choice in the original input order."""

    def __init__(
        self, episode_index: int, position: int, choice_index: int, error: float, tolerance: float,
        *, batch_context: JSONObject | None = None,
    ) -> None:
        self.episode_index = episode_index
        self.position = position
        self.choice_index = choice_index
        self.error = error
        self.tolerance = tolerance
        self.batch_context = batch_context
        super().__init__(
            "Recorded behavior log probability disagrees with frozen policy "
            f"(episode {episode_index}, step {position}, choice {choice_index}, "
            f"absolute error {error}, tolerance {tolerance})"
        )


class _ActionSpace(Protocol):
    @property
    def has_choice(self) -> bool: ...


class GRPOStep(Protocol):
    @property
    def space(self) -> _ActionSpace: ...

    @property
    def targets(self) -> Sized: ...


class GRPOModel[Step: GRPOStep](Protocol):
    def training_losses(
        self, steps: Sequence[Step], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> _ModelLosses: ...


@runtime_checkable
class _BatchModel[Step: GRPOStep](Protocol):
    def training_batch_losses(self, requests: Sequence[TrainingLossRequest[Step]]) -> Sequence[_ModelLosses]: ...


@runtime_checkable
class _AdjointModel[Step: GRPOStep](Protocol):
    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[mx.array]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array] | None = None,
    ) -> Sequence[_ModelLosses]: ...


@runtime_checkable
class _ModelDeviceWork[Step: GRPOStep](Protocol):
    def training_device_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> _EpisodeWork: ...


@dataclass(frozen=True, slots=True)
class GRPOOptions:
    clip_epsilon: float = 0.2
    difference_weight: float = 0.5
    kl_weight: float = 0
    behavior_log_probability_tolerance: float = 1e-4
    decisions_per_gradient_block: int = 16

    def __post_init__(self) -> None:
        if (not 0 < self.clip_epsilon < 1
                or any(not isfinite(value) or not 0 <= value <= _FLOAT32_MAX for value in
                       (self.difference_weight, self.kl_weight, self.behavior_log_probability_tolerance))
                or type(self.decisions_per_gradient_block) is not int
                or self.decisions_per_gradient_block <= 0):
            raise GRPOError("Invalid GRPO loss, behavior tolerance, or gradient block size")

    @classmethod
    def from_config(cls, fields: JSONObject) -> GRPOOptions:
        return cls(
            clip_epsilon=real(fields, "clipEpsilon"),
            difference_weight=real(fields, "differenceWeight"),
            kl_weight=real(fields, "klWeight"),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
            decisions_per_gradient_block=integer(fields, "decisionsPerGradientBlock"),
        )


@dataclass(frozen=True, slots=True)
class _BatchBudget:
    episodes: int
    scene_tokens: int
    scene_pairs: int
    history_steps: int
    history_rows: int
    history_pairs: int
    scene_activation_bytes: int
    history_recurrent_cells: int

    @classmethod
    def from_config(cls, fields: JSONObject) -> _BatchBudget:
        return cls(
            integer(fields, "maximumEpisodes", 4),
            integer(fields, "maximumSceneTokens", 16_384),
            integer(fields, "maximumSceneAttentionPairs", 2_097_152),
            integer(fields, "maximumHistorySteps", 256),
            integer(fields, "maximumHistoryFieldRows", 262_144),
            integer(fields, "maximumHistoryAttentionPairs", 32_768),
            integer(fields, "maximumSceneActivationBytes", 1 << 30),
            integer(fields, "maximumHistoryRecurrentCells", 512),
        )


@dataclass(frozen=True, slots=True)
class Rollout[Step: GRPOStep]:
    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    reference_log_probabilities: Sequence[float] | None = None


@dataclass(slots=True)
class GRPODeviceProfile:
    """Synchronized stage timing and active MLX bytes for one GRPO update."""

    phases: dict[str, float] = field(default_factory=dict)
    intervals: list[JSONObject] = field(default_factory=list)
    peak_active_bytes: int = 0

    def start(self) -> tuple[float, int]:
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        return perf_counter(), active

    def record(
        self, phase: str, start: tuple[float, int], evaluation: float, *, episodes: int = 0, decisions: int = 0,
    ) -> None:
        finished = perf_counter()
        graph_seconds, evaluation_seconds = evaluation - start[0], finished - evaluation
        active = mx.get_active_memory()
        peak = max(start[1], active, mx.get_peak_memory())
        self.peak_active_bytes = max(self.peak_active_bytes, peak)
        for name, elapsed in ((f"{phase}_graph", graph_seconds), (f"{phase}_evaluation", evaluation_seconds)):
            self.phases[name] = self.phases.get(name, 0.0) + elapsed
        self.intervals.append({
            "phase": phase, "episodes": episodes, "decisions": decisions,
            "graph_seconds": graph_seconds, "evaluation_seconds": evaluation_seconds,
            "initial_active_bytes": start[1], "peak_active_bytes": peak, "evaluated_active_bytes": active,
        })

    def to_json(self) -> JSONObject:
        return {"phase_seconds": self.phases, "intervals": list(self.intervals), "peak_active_bytes": self.peak_active_bytes}


@dataclass(frozen=True, slots=True)
class GRPOMetrics:
    loss: float
    policy_loss: float
    difference_loss: float
    reference_kl: float
    max_behavior_log_probability_error: float | None
    clip_fraction: float
    group_count: int
    tied_group_count: int
    policy_decision_count: int
    policy_objective_decision_count: int
    difference_decision_count: int
    difference_only_decision_count: int
    did_update: bool
    device_batch_count: int = 0
    multi_episode_batch_count: int = 0
    max_episode_batch_width: int = 0
    budget_overflow_block_count: int = 0
    history_adjoint_cohort_count: int = 0
    device_profile: GRPODeviceProfile | None = None
    budget_split_reasons: dict[str, int] = field(default_factory=dict)
    prefetch_training_batches: bool = False

    def to_json(self) -> JSONObject:
        return {
            "loss": self.loss, "policyLoss": self.policy_loss,
            "differenceLoss": self.difference_loss, "referenceKL": self.reference_kl,
            "maxBehaviorLogProbabilityError": self.max_behavior_log_probability_error,
            "clipFraction": self.clip_fraction, "groupCount": self.group_count,
            "tiedGroupCount": self.tied_group_count, "policyDecisionCount": self.policy_decision_count,
            "policyObjectiveDecisionCount": self.policy_objective_decision_count,
            "differenceDecisionCount": self.difference_decision_count,
            "differenceOnlyDecisionCount": self.difference_only_decision_count,
            "didUpdate": self.did_update,
            "deviceBatchCount": self.device_batch_count, "multiEpisodeBatchCount": self.multi_episode_batch_count,
            "maxEpisodeBatchWidth": self.max_episode_batch_width,
            "budgetOverflowBlockCount": self.budget_overflow_block_count,
            "historyAdjointCohortCount": self.history_adjoint_cohort_count,
            "budgetSplitReasons": dict(self.budget_split_reasons),
            "prefetchTrainingBatches": self.prefetch_training_batches,
        }


def group_advantages(rewards: Sequence[float]) -> tuple[float, ...]:
    """Normalize all episode rewards by population deviation, including forced-only runs."""
    if len(rewards) < 2 or not all(isfinite(reward) for reward in rewards):
        raise GRPOError("A GRPO group requires at least two finite episode rewards")
    lowest, highest = min(rewards), max(rewards)
    if lowest == highest:
        return (0.0,) * len(rewards)

    # Scaling first preserves both close scores and endpoints whose difference overflows.
    span = highest - lowest
    if isfinite(span):
        scaled = [(reward - lowest) / span for reward in rewards]
    else:
        magnitude = max(abs(lowest), abs(highest))
        scaled = [reward / magnitude for reward in rewards]
    mean = sum(scaled) / len(scaled)
    centered = [value - mean for value in scaled]
    deviation = sqrt(sum(value * value for value in centered) / len(centered))
    return tuple(value / deviation for value in centered)


def clipped_policy_loss(ratio: mx.array, advantage: float, epsilon: float) -> mx.array:
    return -mx.minimum(ratio * advantage, mx.clip(ratio, 1 - epsilon, 1 + epsilon) * advantage)


@dataclass(frozen=True, slots=True)
class _Episode[Step: GRPOStep]:
    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    covered: tuple[bool, ...]
    behavior_logs: Sequence[float]
    reference_logs: Sequence[float] | None
    advantage: float
    policy_scale: float
    policy_signal: bool


def _valid_logs(logs: Sequence[float], choices: tuple[bool, ...]) -> bool:
    return len(logs) == len(choices) and all(
        not selected or -_FLOAT32_MAX <= log_probability <= 0
        for selected, log_probability in zip(choices, logs, strict=True)
    )


def _prepare[Step: GRPOStep](
    groups: Sequence[Sequence[Rollout[Step]]], auxiliary: Sequence[Sequence[Step]], options: GRPOOptions,
    *, debug_validation: bool,
) -> tuple[list[_Episode[Step]], int]:
    choice_flags = [[tuple(step.space.has_choice for step in run.steps) for run in group] for group in groups]
    active_groups = sum(any(any(choices) for choices in group) for group in choice_flags)
    episodes: list[_Episode[Step]] = []
    tied_groups = 0
    use_difference = options.difference_weight > 0
    for group, by_run in zip(groups, choice_flags, strict=True):
        advantages = group_advantages([run.reward for run in group])
        tied_groups += not any(advantages)
        active_episodes = sum(any(choices) for choices in by_run)
        for run, choices, advantage in zip(group, by_run, advantages, strict=True):
            if debug_validation and not _valid_logs(run.behavior_log_probabilities, choices):
                raise GRPOError("GRPO rollout requires settled steps and their behavior log probabilities")
            choice_count = sum(choices)
            if options.kl_weight > 0 and choice_count and (
                run.reference_log_probabilities is None
                or (debug_validation and not _valid_logs(run.reference_log_probabilities, choices))
            ):
                raise GRPOError("GRPO reference KL requires frozen reference log probabilities")
            scale = 1 / (active_groups * active_episodes * choice_count) if choice_count else 0.0
            episodes.append(_Episode(
                len(episodes), run.steps, choices, tuple(use_difference and bool(step.targets) for step in run.steps),
                run.behavior_log_probabilities, run.reference_log_probabilities, advantage,
                scale, bool(choice_count and (advantage or options.kl_weight > 0)),
            ))
    if use_difference:
        for steps in auxiliary:
            episodes.append(_Episode(
                len(episodes), steps, (False,) * len(steps), tuple(bool(step.targets) for step in steps),
                (), None, 0.0, 0.0, False,
            ))
    return episodes, tied_groups


@dataclass(frozen=True, slots=True)
class _DeviceWork:
    scene_tokens: int = 0
    scene_pairs: int = 0
    scene_bytes: int = 0
    history_steps: int = 0
    history_rows: int = 0
    longest_history: int = 0
    histories: int = 0

    def __add__(self, other: _DeviceWork) -> _DeviceWork:
        return _DeviceWork(
            self.scene_tokens + other.scene_tokens, self.scene_pairs + other.scene_pairs,
            self.scene_bytes + other.scene_bytes, self.history_steps + other.history_steps,
            self.history_rows + other.history_rows, max(self.longest_history, other.longest_history),
            self.histories + other.histories,
        )

    def exceeded(self, budget: _BatchBudget, *, recurrent: bool) -> tuple[str, ...]:
        history_work = self.longest_history * self.histories
        history = history_work if recurrent else history_work * self.longest_history
        return tuple(name for name, actual, limit in (
            ("history_recurrent_cells" if recurrent else "history_pairs", history,
             budget.history_recurrent_cells if recurrent else budget.history_pairs),
            ("history_steps", self.history_steps, budget.history_steps),
            ("history_rows", self.history_rows, budget.history_rows),
            ("scene_tokens", self.scene_tokens, budget.scene_tokens),
            ("scene_pairs", self.scene_pairs, budget.scene_pairs),
            ("scene_activation_bytes", self.scene_bytes, budget.scene_activation_bytes),
        ) if actual > limit)

    def fits(self, budget: _BatchBudget, *, recurrent: bool) -> bool:
        return not self.exceeded(budget, recurrent=recurrent)

    @property
    def history_only(self) -> _DeviceWork:
        return _DeviceWork(
            history_steps=self.history_steps, history_rows=self.history_rows,
            longest_history=self.longest_history, histories=self.histories,
        )


@dataclass(frozen=True, slots=True)
class _Block[Step: GRPOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]
    work: _DeviceWork | None = None

    @property
    def has_signal(self) -> bool:
        return any(self.episode.covered[position] or (self.episode.policy_signal and self.episode.choices[position])
                   for position in self.positions)

    @property
    def request(self) -> TrainingLossRequest[Step]:
        return (self.episode.steps, self.positions, tuple(self.episode.choices[position] for position in self.positions),
                any(self.episode.covered[position] for position in self.positions))


type _SceneBatch[Step: GRPOStep] = tuple[tuple[_Block[Step], ...], bool]


def _episode_blocks[Step: GRPOStep](
    episode: _Episode[Step], size: int, budget: _BatchBudget | None,
    work: _EpisodeWork | None = None, *, recurrent: bool = False, split_counts: Counter[str] | None = None,
) -> Iterator[_Block[Step]]:
    prefix_rows = [0]
    if work is not None:
        history_rows, view_work = work
        if len(history_rows) != len(episode.steps) or len(view_work) != len(episode.steps):
            raise GRPOError("GRPO device work must have one history and scene estimate per step")
        for count in history_rows:
            prefix_rows.append(prefix_rows[-1] + count)
    for start in range(0, len(episode.steps), size):
        positions = tuple(position for position in range(start, min(start + size, len(episode.steps)))
                          if episode.choices[position] or episode.covered[position])
        if not positions:
            continue
        if work is None or budget is None:
            yield _Block(episode, positions)
            continue
        pending: list[int] = []
        block_work = _DeviceWork()
        for position in positions:
            tokens, pairs, activation = view_work[position]
            # The model packs nonempty histories to the longest causal prefix.
            next_work = _DeviceWork(tokens, pairs, activation, position, prefix_rows[position], position, int(position > 0))
            combined = _DeviceWork(
                block_work.scene_tokens + tokens, block_work.scene_pairs + pairs, block_work.scene_bytes + activation,
                next_work.history_steps, next_work.history_rows, next_work.longest_history, next_work.histories,
            )
            if pending and not combined.fits(budget, recurrent=recurrent):
                if split_counts is not None:
                    split_counts.update(combined.exceeded(budget, recurrent=recurrent))
                yield _Block(episode, tuple(pending), block_work)
                pending.clear()
                combined = next_work
            pending.append(position)
            block_work = combined
        yield _Block(episode, tuple(pending), block_work)


def _episode_plans[Step: GRPOStep](
    episodes: Sequence[_Episode[Step]], size: int, budget: _BatchBudget | None, model: GRPOModel[Step],
    configuration: ModelConfig | None, *, recurrent: bool, split_counts: Counter[str] | None = None,
) -> Iterator[tuple[_Block[Step], ...]]:
    custom_work = model.training_device_work if isinstance(model, _ModelDeviceWork) else None
    for episode in episodes:
        work = None
        if budget is not None and custom_work is not None and (any(episode.choices) or any(episode.covered)):
            work = custom_work(episode.steps, include_policy=episode.choices, include_difference=episode.covered)
        blocks = tuple(_episode_blocks(episode, size, budget, work, recurrent=recurrent, split_counts=split_counts))
        if blocks:
            yield blocks


def _device_batches[Item](
    items: Iterable[Item], work: Callable[[Item], _DeviceWork | None], budget: _BatchBudget, *, recurrent: bool,
    split_counts: Counter[str] | None = None,
) -> Iterator[tuple[tuple[Item, ...], bool]]:
    pending: list[Item] = []
    resident = _DeviceWork()
    for item in items:
        cost = work(item)
        if cost is None or not cost.fits(budget, recurrent=recurrent):
            if split_counts is not None and cost is not None:
                split_counts.update(f"oversize_{reason}" for reason in cost.exceeded(budget, recurrent=recurrent))
            if pending:
                yield tuple(pending), False
                pending.clear()
                resident = _DeviceWork()
            yield (item,), cost is not None
            continue

        candidate = resident + cost
        if pending and (len(pending) >= budget.episodes or not candidate.fits(budget, recurrent=recurrent)):
            if split_counts is not None:
                split_counts.update(candidate.exceeded(budget, recurrent=recurrent))
                if len(pending) >= budget.episodes:
                    split_counts["episodes"] += 1
            yield tuple(pending), False
            pending.clear()
            candidate = cost
        pending.append(item)
        resident = candidate
    if pending:
        yield tuple(pending), False


def _scene_batches[Step: GRPOStep](
    plans: Iterable[tuple[_Block[Step], ...]], budget: _BatchBudget | None, *, recurrent: bool,
    split_counts: Counter[str] | None = None,
) -> Iterator[_SceneBatch[Step]]:
    if budget is None:
        for plan in plans:
            for block in plan:
                yield (block,), False
        return
    # One block from each independent episode can share a device invocation.
    for wave in zip_longest(*plans):
        yield from _device_batches((block for block in wave if block is not None), lambda block: block.work, budget,
                                   recurrent=recurrent, split_counts=split_counts)


def _prepare_scene_batch[Step: GRPOStep](
    model: ScenePolicy, blocks: tuple[_Block[Step], ...], *, include_history: bool, debug_validation: bool,
) -> TrainingBatchPlan:
    requests = tuple(block.request for block in blocks)
    # ScenePolicy's training input contract narrows the generic GRPO step type.
    return model.prepare_training_batch(cast("Sequence[TrainingLossRequest[PolicyTrainingStep]]", requests),
                                        include_history=include_history, debug_validation=debug_validation)


def _prefetch_scene_batches[Step: GRPOStep](
    model: ScenePolicy, batches: Iterator[_SceneBatch[Step]], worker: ThreadPoolExecutor, *, include_history: bool,
) -> Iterator[tuple[_SceneBatch[Step], TrainingBatchPlan]]:
    current = next(batches, None)
    if current is None:
        return
    plan = _prepare_scene_batch(model, current[0], include_history=include_history, debug_validation=False)
    for following in batches:
        pending = worker.submit(_prepare_scene_batch, model, following[0],
                                include_history=include_history, debug_validation=False)
        yield current, plan
        del plan
        current, plan = following, pending.result()
    yield current, plan


def _block_loss[Step: GRPOStep](
    block: _Block[Step], losses: _ModelLosses, difference_scale: float, options: GRPOOptions,
    *, debug_validation: bool, audit_behavior: bool,
) -> tuple[_LossReport, mx.array | None]:
    episode = block.episode
    positions = block.positions
    output, differences = losses
    if debug_validation and (len(output) != len(positions) or len(differences) != len(positions)):
        raise GRPOError("GRPO model results must correspond to the requested decision positions")
    scores: list[mx.array] = []
    score_positions: list[int] = []
    difference_losses: list[mx.array] = []
    for position, score, difference in zip(positions, output, differences, strict=True):
        if episode.choices[position]:
            if score is None or (debug_validation and score.ndim != 0):
                raise GRPOError("Missing scalar GRPO log probability for a requested decision")
            scores.append(score.astype(mx.float32))
            score_positions.append(position)
        if episode.covered[position]:
            if difference is None or (debug_validation and difference.ndim != 0):
                raise GRPOError("Missing scalar GRPO loss for a covered difference decision")
            difference_losses.append(difference.astype(mx.float32))

    zero = mx.array(0.0, dtype=mx.float32)
    policy_loss, reference_kl, max_error, clipped = zero, zero, zero, zero
    worst_position = None
    difference_loss = mx.sum(mx.stack(difference_losses)) * difference_scale if difference_losses else zero
    if scores:
        current = mx.stack(scores)
        behavior = mx.array([episode.behavior_logs[position] for position in score_positions], dtype=mx.float32)
        log_ratio = current - behavior
        ratio = mx.exp(log_ratio)
        if episode.advantage:
            policy_loss = mx.sum(clipped_policy_loss(ratio, episode.advantage, options.clip_epsilon)) * episode.policy_scale
        if audit_behavior:
            error = mx.stop_gradient(mx.abs(log_ratio))
            worst = mx.argmax(error)
            max_error = mx.where(mx.all(mx.isfinite(error)), error[worst], mx.inf)
            worst_position = mx.array(score_positions, dtype=mx.int32)[worst]
        clipped = mx.sum((ratio < 1 - options.clip_epsilon) | (ratio > 1 + options.clip_epsilon)).astype(mx.float32)
        if options.kl_weight > 0 and episode.reference_logs is not None:
            reference = mx.array([episode.reference_logs[position] for position in score_positions], dtype=mx.float32)
            log_reference_ratio = reference - current
            reference_kl = mx.sum(mx.expm1(log_reference_ratio) - log_reference_ratio) * episode.policy_scale
    total = policy_loss + options.difference_weight * difference_loss + options.kl_weight * reference_kl
    report = (total, policy_loss, difference_loss, reference_kl, clipped)
    if audit_behavior:
        return (*report, max_error), worst_position if worst_position is not None else mx.array(-1, dtype=mx.int32)
    return report, None


def _stack_reports[Step: GRPOStep](
    blocks: tuple[_Block[Step], ...], losses: Sequence[_ModelLosses], difference_scale: float, options: GRPOOptions,
    *, debug_validation: bool, audit_behavior: bool,
) -> tuple[mx.array, mx.array | None]:
    reports, worst = zip(*(_block_loss(block, loss, difference_scale, options,
                                      debug_validation=debug_validation, audit_behavior=audit_behavior)
                          for block, loss in zip(blocks, losses, strict=True)), strict=True)
    return mx.stack([mx.stack(report) for report in reports]), (
        mx.stack([position for position in worst if position is not None]) if audit_behavior else None
    )


def _batch_report[Step: GRPOStep](
    model: GRPOModel[Step], batch_losses: _BatchLosses[Step] | None, blocks: tuple[_Block[Step], ...],
    difference_scale: float, options: GRPOOptions, *,
    adjoint_model: _AdjointModel[Step] | None = None, readouts: Sequence[mx.array] = (),
    prepared_losses: Callable[[Sequence[mx.array]], Sequence[_ModelLosses]] | None = None,
    debug_validation: bool, audit_behavior: bool,
) -> tuple[mx.array, mx.array | None]:
    if prepared_losses is not None:
        losses = prepared_losses(readouts)
    else:
        requests = tuple(block.request for block in blocks)
        if adjoint_model is not None:
            losses = adjoint_model.training_batch_losses(requests, readout_rows=[row for pack in readouts for row in pack])
        elif batch_losses is not None and len(requests) > 1:
            losses = batch_losses(requests)
        else:
            steps, positions, choices, difference = requests[0]
            losses = (model.training_losses(steps, positions=positions, include_policy=choices, include_difference=difference),)
    if debug_validation and len(losses) != len(blocks):
        raise GRPOError("GRPO device results must correspond to the requested episode blocks")
    return _stack_reports(blocks, losses, difference_scale, options,
                          debug_validation=debug_validation, audit_behavior=audit_behavior)


def _float32(gradient: mx.array) -> mx.array:
    return gradient.astype(mx.float32)


def _add_gradient(total: mx.array, gradient: mx.array) -> mx.array:
    return total + gradient.astype(mx.float32)


def _accumulate(total: _ParameterTree | None, gradients: _ParameterTree) -> _ParameterTree:
    if total is None:
        return tree_map(_float32, gradients)
    return total | {
        name: tree_map(_add_gradient, total[name], gradient) if name in total else tree_map(_float32, gradient)
        for name, gradient in gradients.items()
    }


def _pack_history_steps(vectors: mx.array, lengths: tuple[int, ...], longest: int) -> mx.array:
    from autospire.mlx_model.layers import pad_tokens

    episodes: list[mx.array] = []
    start = 0
    for length in lengths:
        if length:
            episodes.append(pad_tokens(vectors[start:start + length], longest))
            start += length
    return mx.stack(episodes)


@dataclass(slots=True)
class _CompiledHistoryAdjoint:
    model: ScenePolicy
    prepared: PreparedEntityGroupPlan
    lengths: tuple[int, ...]
    vectors: mx.array

    @classmethod
    def prepare(
        cls, model: ScenePolicy, queries: _SceneHistoryQueries, *, prepared: PreparedEntityGroupPlan | None = None,
    ) -> tuple[_CompiledHistoryAdjoint | None, list[mx.array]]:
        if prepared is None:
            prepared = model._prepare_training_history(queries)
        empty = model.history.empty_history(mx.float32)[None]
        if prepared is None:
            return None, [empty] * len(queries)
        lengths = tuple(length for _, length in queries)
        vectors = _pack_history_steps(model._pool_training_history(prepared), lengths, max(lengths))
        readouts = iter(model.history.read_prefix_batch(vectors).astype(mx.float32))
        return cls(model, prepared, lengths, vectors), [
            mx.concatenate([empty, next(readouts)[:length]]) if length else empty for length in lengths
        ]

    def gradient(
        self, cotangents: Sequence[mx.array | None], params: _ParameterTree, history_params: _ParameterTree,
    ) -> tuple[mx.array, _ParameterTree]:
        longest = self.vectors.shape[1]
        history = self.model.history
        packed = mx.stack([
            mx.pad(value[1:], [(0, longest - length), (0, 0), (0, 0)]) if value is not None
            else mx.zeros((longest, history.slots, history.width), dtype=mx.float32)
            for length, value in zip(self.lengths, cotangents, strict=True) if length
        ])
        active_lengths = mx.array([
            length if value is not None else 0
            for length, value in zip(self.lengths, cotangents, strict=True) if length
        ], dtype=mx.int32)
        active = mx.arange(longest)[None, :] < active_lengths[:, None]
        # Concrete arrays cross this boundary only after every scene cotangent has been evaluated.
        contraction, d_vectors, recurrent = history.recurrent_readout_vjp(self.vectors, packed, active)
        history_params_group = history_params.get("history", {})
        assert isinstance(history_params_group, dict)
        pooling: _ParameterTree = {name: value for name, value in history_params_group.items() if name not in recurrent}
        upstream: _ParameterTree = {"history": pooling} if pooling else {}
        if "encoder" in history_params:
            upstream["encoder"] = history_params["encoder"]

        def pooling_objective(bound: _ParameterTree) -> mx.array:
            self.model.update(bound)
            vectors = _pack_history_steps(self.model._pool_training_history(self.prepared), self.lengths, longest)
            return mx.sum(vectors.astype(mx.float32) * d_vectors.astype(mx.float32))

        gradients: _ParameterTree = {}
        if upstream:
            try:
                _, gradients = mx.value_and_grad(pooling_objective)(upstream)
            finally:
                self.model.update(params)
        recurrent_leaves = dict(tree_flatten(recurrent))
        history_gradient = dict(tree_flatten(gradients.pop("history", {})))
        history_gradient.update({
            name: recurrent_leaves[name] for name, _ in tree_flatten(history_params_group) if name in recurrent_leaves
        })
        if history_gradient:
            # Traverse the trainable layout so empty frozen-layer entries survive.
            gradients["history"] = tree_map_with_path(lambda path, _: history_gradient[path], history_params_group)
        return contraction, gradients


@dataclass(slots=True)
class _CohortAdjoint[Step: GRPOStep]:
    model: _AdjointModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[mx.array]
    cotangents: list[mx.array | None]
    compiled: _CompiledHistoryAdjoint | None = None
    history_plan: PreparedEntityGroupPlan | None = None
    debug_validation: bool = False

    @classmethod
    def prepare(
        cls, model: _AdjointModel[Step], plans: Sequence[tuple[_Block[Step], ...]], profile: GRPODeviceProfile | None,
        *, compile_history: bool = False, debug_validation: bool = False,
    ) -> _CohortAdjoint[Step]:
        started = profile.start() if profile is not None else None
        queries = tuple((plan[-1].episode.steps, plan[-1].positions[-1]) for plan in plans)
        compiled = None
        history_plan = None
        from autospire.mlx_model.policy import ScenePolicy

        if isinstance(model, ScenePolicy):
            history_plan = model._prepare_training_history(cast(_SceneHistoryQueries, queries))
        if compile_history:
            from autospire.mlx_model.policy import ScenePolicy

            assert isinstance(model, ScenePolicy)
            # Narrow the generic Step with ScenePolicy's training input contract.
            compiled, readouts = _CompiledHistoryAdjoint.prepare(model, cast(_SceneHistoryQueries, queries), prepared=history_plan)
        else:
            if isinstance(model, ScenePolicy):
                readouts = model.training_history_readouts(cast(_SceneHistoryQueries, queries), prepared=history_plan,
                                                           debug_validation=debug_validation)
            else:
                readouts = [readout.astype(mx.float32) for readout in model.training_history_readouts(queries)]
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise GRPOError("GRPO history readouts must cover every position in its requested causal prefix")
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(readouts)
        if profile is not None and started is not None:
            profile.record("history_forward", started, evaluating, episodes=len(plans))
        indices = {id(plan[-1].episode): index for index, plan in enumerate(plans)}
        return cls(model, queries, indices, readouts, [None] * len(plans), compiled, history_plan, debug_validation)

    def select(self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array]) -> tuple[mx.array, ...]:
        return tuple(self.readouts[self.episode_indices[id(block.episode)]][rows]
                     for block, rows in zip(blocks, positions, strict=True))

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array], gradients: Sequence[mx.array],
    ) -> list[mx.array]:
        updated: list[mx.array] = []
        for block, rows, grad in zip(blocks, positions, gradients, strict=True):
            if not block.has_signal:
                continue
            index = self.episode_indices[id(block.episode)]
            total = self.cotangents[index]
            if total is None:
                total = mx.zeros_like(self.readouts[index])
            total = total.at[rows].add(grad.astype(mx.float32))
            self.cotangents[index] = total
            updated.append(total)
        return updated

    def gradient(
        self, module: nn.Module, params: _ParameterTree, history_params: _ParameterTree,
    ) -> tuple[mx.array, _ParameterTree] | None:
        if not any(value is not None for value in self.cotangents):
            return None
        if self.compiled is not None:
            return self.compiled.gradient(self.cotangents, params, history_params)

        def objective(bound_params: _ParameterTree) -> mx.array:
            module.update(bound_params)
            from autospire.mlx_model.policy import ScenePolicy

            if isinstance(self.model, ScenePolicy):
                readouts = self.model.training_history_readouts(cast(_SceneHistoryQueries, self.queries), prepared=self.history_plan,
                                                               debug_validation=self.debug_validation)
            else:
                readouts = self.model.training_history_readouts(self.queries)
            terms = [mx.sum(readout.astype(mx.float32) * cotangent)
                     for readout, cotangent in zip(readouts, self.cotangents, strict=True) if cotangent is not None]
            return mx.sum(mx.stack(terms))

        try:
            return mx.value_and_grad(objective)(history_params)
        finally:
            module.update(params)


def _compiled_scene_gradient(
    model: ScenePolicy, module: nn.Module, params: _ParameterTree, scene_params: _ParameterTree,
    plan: TrainingBatchPlan, blocks: tuple[_Block[PolicyTrainingStep], ...], selected: Sequence[mx.array],
    difference_scale: float, options: GRPOOptions, *, use_history_adjoint: bool, debug_validation: bool,
    audit_behavior: bool,
) -> tuple[tuple[mx.array, mx.array, mx.array | None], tuple[_ParameterTree, Sequence[mx.array]]]:
    """Three concrete boundaries keep compiled scene AD outside MLX transforms."""
    rows = [row for pack in selected for row in pack] if use_history_adjoint else None
    inputs = model.training_numeric_inputs(plan, rows, debug_validation=debug_validation)
    execution = model.backbone.prepare_execution(inputs.views, plan.geometry, validate_plan=debug_validation)
    encoded = model.backbone.forward_numeric(execution)
    mx.eval(encoded, inputs.features, inputs.suffixes)
    head_names = {"rootCandidate", "rootEnergy", "objectContext", "suffixQuery", "suffixCandidate", "action_decoder"}
    heads = {name: value for name, value in scene_params.items() if name in head_names}
    upstream = {name: value for name, value in scene_params.items() if name not in head_names}

    def downstream(
        bound: _ParameterTree, outputs: tuple[mx.array, ...], features: tuple[mx.array, ...], suffixes: tuple[mx.array, ...],
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        module.update(bound)
        losses = model.training_losses_from_numeric(
            plan, features, suffixes, model.backbone.read_numeric_outputs(plan.geometry, outputs),
        )
        values, worst = _stack_reports(blocks, losses, difference_scale, options,
                                       debug_validation=debug_validation, audit_behavior=audit_behavior)
        return mx.sum(values[:, 0]), values, worst

    try:
        report, (d_heads, d_encoded, d_features, d_suffixes) = mx.value_and_grad(
            downstream, argnums=(0, 1, 2, 3),
        )(heads, encoded, inputs.features, inputs.suffixes)
    finally:
        module.update(params)
    mx.eval(d_heads, d_encoded, d_features, d_suffixes, report)
    d_values = model.backbone.numeric_vjp(execution, d_encoded)
    mx.eval(d_values)

    def contraction(values: _NumericNode, cotangents: _NumericNode) -> mx.array:
        if isinstance(values, mx.array) and isinstance(cotangents, mx.array):
            return mx.sum(values.astype(mx.float32) * cotangents.astype(mx.float32))
        if not isinstance(values, tuple) or not isinstance(cotangents, tuple) or len(values) != len(cotangents):
            raise GRPOError("Scene adjoint changed its numeric parameter layout")
        terms = [contraction(value, gradient) for value, gradient in zip(values, cotangents, strict=True)]
        return mx.sum(mx.stack(terms)) if terms else mx.array(0.0)

    def assembly(bound: _ParameterTree, readouts: Sequence[mx.array]) -> mx.array:
        module.update(bound)
        selected_rows = [row for pack in readouts for row in pack] if use_history_adjoint else None
        current = model.training_numeric_inputs(plan, selected_rows, debug_validation=debug_validation)
        values = model.backbone.execution_values(current.views, plan.geometry, validate_plan=debug_validation)
        return (contraction(values, d_values) + contraction(current.features, d_features)
                + contraction(current.suffixes, d_suffixes))

    try:
        _, (d_upstream, d_readouts) = mx.value_and_grad(assembly, argnums=(0, 1))(upstream, selected)
    finally:
        module.update(params)
    return report, (d_upstream | d_heads, d_readouts)


def _differentiate_device_batch[Step: GRPOStep](
    model: GRPOModel[Step], module: nn.Module, params: _ParameterTree, scene_params: _ParameterTree,
    batch_losses: _BatchLosses[Step] | None, blocks: tuple[_Block[Step], ...], difference_scale: float,
    options: GRPOOptions, adjoint: _CohortAdjoint[Step] | None, gradients: _ParameterTree | None,
    profile: GRPODeviceProfile | None, *, debug_validation: bool, audit_behavior: bool,
    scene_plan: TrainingBatchPlan | None = None,
) -> tuple[mx.array, _ParameterTree | None, float | None]:
    started = profile.start() if profile is not None else None
    positions = () if adjoint is None else tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
    selected = () if adjoint is None else adjoint.select(blocks, positions)
    adjoint_model = adjoint.model if adjoint is not None else None
    prepared_losses = None
    preparation_checkpoint = None
    # The concrete ScenePolicy has an explicit CPU preparation boundary. Other
    # models retain the small protocol used by tests and alternative trainers.
    from autospire.mlx_model.policy import ScenePolicy

    if isinstance(model, ScenePolicy):
        plan = scene_plan if scene_plan is not None else _prepare_scene_batch(
            model, blocks, include_history=adjoint is None, debug_validation=debug_validation,
        )
        scene_plan = plan
        if debug_validation or profile is not None:
            preparation_checkpoint = model.host.preparation_checkpoint()

        def prepared_losses(readouts: Sequence[mx.array]) -> Sequence[_ModelLosses]:
            selected_rows = [row for pack in readouts for row in pack] if adjoint is not None else None
            return model.training_batch_losses(plan.requests, readout_rows=selected_rows, plan=plan,
                                               debug_validation=debug_validation)

    def report(readouts: Sequence[mx.array]) -> tuple[mx.array, mx.array | None]:
        return _batch_report(model, batch_losses, blocks, difference_scale, options,
                             adjoint_model=adjoint_model, readouts=readouts, prepared_losses=prepared_losses,
                             debug_validation=debug_validation, audit_behavior=audit_behavior)

    try:
        flags = None
        if not any(block.has_signal for block in blocks):
            values, worst_positions = report(selected)
            phase = "audit_batch" if audit_behavior else "metrics_batch"
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(values, worst_positions)
        else:
            def objective(
                bound_params: _ParameterTree, readouts: Sequence[mx.array],
            ) -> tuple[mx.array, mx.array, mx.array | None]:
                module.update(bound_params)
                values, worst_positions = report(readouts)
                return mx.sum(values[:, 0]), values, worst_positions

            cotangents: list[mx.array] = []
            try:
                if (isinstance(model, ScenePolicy) and model.scene_execution == "compiled"
                        and model.configuration.precision == "bfloat16" and scene_plan is not None):
                    objective_report, (block_gradients, d_readouts) = _compiled_scene_gradient(
                        model, module, params, scene_params, scene_plan,
                        cast("tuple[_Block[PolicyTrainingStep], ...]", blocks), selected, difference_scale, options,
                        use_history_adjoint=adjoint is not None, debug_validation=debug_validation,
                        audit_behavior=audit_behavior,
                    )
                    if adjoint is not None:
                        cotangents = adjoint.accumulate(blocks, positions, d_readouts)
                elif adjoint is None:
                    objective_report, block_gradients = mx.value_and_grad(objective)(params, selected)
                else:
                    objective_report, (block_gradients, d_readouts) = mx.value_and_grad(
                        objective, argnums=(0, 1),
                    )(scene_params, selected)
                    cotangents = adjoint.accumulate(blocks, positions, d_readouts)
            finally:
                module.update(params)

            total, values, worst_positions = objective_report
            gradients = _accumulate(gradients, block_gradients)
            if debug_validation:
                flags = mx.stack((mx.isfinite(total), _finite({"historyCotangents": cotangents})))
            phase = "gradient_batch"
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(gradients, cotangents, values, worst_positions, flags)

        if profile is not None and started is not None:
            profile.record(phase, started, evaluating, episodes=len(blocks),
                           decisions=sum(len(block.positions) for block in blocks))

        if flags is not None:
            total_finite, cotangents_finite = flags.tolist()
            if not total_finite:
                raise GRPOError("Nonfinite GRPO objective or metrics")
            if not cotangents_finite:
                raise GRPOError("Nonfinite GRPO history cotangent")
        if debug_validation and not mx.all(mx.isfinite(values)).item():
            raise GRPOError("Nonfinite GRPO objective or metrics")

        max_error = None
        if worst_positions is not None:
            # The packed report is FP32 and this slice selects one column.
            errors = cast(list[float], values[:, 5].tolist())
            max_error = max(errors)
            if max_error > options.behavior_log_probability_tolerance:
                row = next(row for row, error in enumerate(errors) if error > options.behavior_log_probability_tolerance)
                episode = blocks[row].episode
                position = int(cast(int, worst_positions[row].item()))
                context = _batch_context(model, blocks, scene_plan)
                raise GRPOBehaviorAuditError(episode.index, position, sum(episode.choices[:position]),
                                             errors[row], options.behavior_log_probability_tolerance,
                                             batch_context=context)
        return values, gradients, max_error

    finally:
        if preparation_checkpoint is not None:
            assert isinstance(model, ScenePolicy)
            model.host.record_loss_preparation(preparation_checkpoint)


def _batch_context[Step: GRPOStep](
    model: GRPOModel[Step], blocks: tuple[_Block[Step], ...], plan: TrainingBatchPlan | None,
) -> JSONObject:
    from autospire.mlx_model.policy import ScenePolicy

    context: JSONObject = {
        "members": [{"episode": block.episode.index, "positions": list(block.positions),
                     "first": block.positions[0], "last": block.positions[-1]} for block in blocks],
    }
    if isinstance(model, ScenePolicy) and plan is not None:
        context.update({
            "execution": model.scene_execution, "precision": model.configuration.precision,
            "views": [{"history": geometry.history_length, "scene": geometry.scene_length,
                       "tail": geometry.tail_length, "length": geometry.length,
                       "edges": len(geometry.edges)} for geometry in plan.geometry.geometries],
            "packs": [{"views": list(pack.indices), "tokens": pack.work.tokens, "pairs": pack.work.pairs,
                       "segments": pack.work.segments, "edges": pack.work.edges,
                       "split_reasons": list(pack.split_reasons), "oversize_reasons": list(pack.oversize_reasons)}
                      for pack in plan.geometry.packs],
            "physical_limits": {"tokens": model.scene_pack_limits.tokens, "pairs": model.scene_pack_limits.pairs,
                                "segments": model.scene_pack_limits.segments, "edges": model.scene_pack_limits.edges},
        })
    return context


def _finite(tree: _ParameterTree) -> mx.array:
    checks = [mx.all(mx.isfinite(leaf)) for _, leaf in tree_flatten(tree)]
    return mx.all(mx.stack(checks)) if checks else mx.array(True)


def _publish_update(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, grads: _ParameterTree, profile: GRPODeviceProfile | None,
) -> None:
    started = profile.start() if profile is not None else None
    # Optimizers replace slots while building their lazy update. Preserve the
    # prior tree until that update materializes and the model can take ownership.
    original_state = tree_map(lambda array: array, optimizer.state)
    try:
        next_params = optimizer.apply_gradients(grads, params)
        finite = _finite({"parameters": next_params, "optimizer": optimizer.state})
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(next_params, optimizer.state, finite)
        if not finite.item():
            raise GRPOError("Nonfinite GRPO optimizer update")
        model.update(next_params)
        if profile is not None and started is not None:
            profile.record("optimizer", started, evaluating)
    except BaseException:
        model.update(params)
        optimizer.state = original_state
        raise


def train_grpo[Step: GRPOStep](
    model: GRPOModel[Step], optimizer: Optimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: GRPOOptions, auxiliary: Sequence[Sequence[Step]] = (), debug_validation: bool = False,
    verify_behavior: bool = True,
    device_batch_budget: JSONObject | None = None, history_episode_adjoint: bool = False,
    profile_device_memory: bool = False, compile_history_adjoint: bool = False,
    prefetch_training_batches: bool = False,
) -> GRPOMetrics:
    """Publish one accumulated update from fixed behavior trajectories.

    Debug validation audits behavior unless the caller is updating a later epoch.
    Debug validation and device profiling keep host preparation serial for per-batch diagnostics.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("GRPO model must be an MLX module")
    episodes, tied_groups = _prepare(groups, auxiliary, options, debug_validation=debug_validation)
    policy_decisions = sum(sum(episode.choices) for episode in episodes)
    audit_behavior = debug_validation and verify_behavior and policy_decisions > 0
    policy_objective_decisions = sum(sum(episode.choices) for episode in episodes if episode.policy_signal)
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    difference_only_decisions = sum(
        target and not (episode.policy_signal and choice)
        for episode in episodes for target, choice in zip(episode.covered, episode.choices, strict=True)
    )
    difference_scale = 1 / difference_decisions if difference_decisions else 0.0
    params: _ParameterTree = model.trainable_parameters()
    profile = GRPODeviceProfile() if profile_device_memory else None
    gradients: _ParameterTree | None = None
    metrics_batches: list[mx.array] = []
    max_error: float | None = None
    budget = None if device_batch_budget is None else _BatchBudget.from_config(device_batch_budget)
    batch_losses: _BatchLosses[Step] | None = model.training_batch_losses if isinstance(model, _BatchModel) else None
    use_adjoint = history_episode_adjoint or compile_history_adjoint
    adjoint_model: _AdjointModel[Step] | None = model if use_adjoint and isinstance(model, _AdjointModel) else None
    if compile_history_adjoint:
        from autospire.mlx_model.policy import ScenePolicy

        if type(model) is not ScenePolicy or model.configuration.history_architecture != "gru":
            raise ValueError("Compiled history adjoint requires a GRU scene policy")
    scene_params = history_params = params
    if adjoint_model is not None:
        from autospire.mlx_model.policy import ScenePolicy

        if type(model) is ScenePolicy:
            scene_params = {name: value for name, value in params.items() if name != "history"}
            history_params = {name: value for name, value in params.items() if name in ("encoder", "history")}
        if budget is None:
            budget = _BatchBudget.from_config({"maximumEpisodes": 1})
    if batch_losses is None:
        budget = None
    model_config = getattr(model, "configuration", None)
    configuration = model_config if isinstance(model_config, ModelConfig) else None
    recurrent = configuration is not None and configuration.history_architecture == "gru"
    from autospire.mlx_model.policy import ScenePolicy

    if budget is not None and isinstance(model, ScenePolicy):
        for episode in episodes:
            model.prepare_training_work(episode.steps, include_policy=episode.choices, include_difference=episode.covered)
    split_counts: Counter[str] = Counter()
    plans = _episode_plans(episodes, options.decisions_per_gradient_block, budget, model, configuration,
                           recurrent=recurrent, split_counts=split_counts)

    cohorts: Iterable[Iterable[tuple[_Block[Step], ...]]]
    if adjoint_model is not None and budget is not None:
        def history_work(plan: tuple[_Block[Step], ...]) -> _DeviceWork | None:
            work = plan[-1].work
            return work.history_only if work is not None else None

        cohorts = (cohort for cohort, _ in _device_batches(plans, history_work, budget, recurrent=recurrent, split_counts=split_counts))
    else:
        cohorts = (plans,)

    prefetch = prefetch_training_batches and isinstance(model, ScenePolicy) and not (debug_validation or profile_device_memory)
    device_batches = multi_episode_batches = max_width = overflow_blocks = adjoint_cohorts = 0
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-prefetch") if prefetch else nullcontext()) as worker:
        for cohort in cohorts:
            adjoint = None
            if adjoint_model is not None:
                cohort = tuple(cohort)
                adjoint = _CohortAdjoint.prepare(adjoint_model, cohort, profile, compile_history=compile_history_adjoint,
                                                 debug_validation=debug_validation)

            try:
                scene_batches = _scene_batches(cohort, budget, recurrent=recurrent, split_counts=split_counts)
                batches: Iterable[tuple[_SceneBatch[Step], TrainingBatchPlan | None]]
                if worker is None:
                    batches = zip(scene_batches, repeat(None))
                else:
                    assert isinstance(model, ScenePolicy)
                    batches = _prefetch_scene_batches(model, scene_batches, worker, include_history=adjoint is None)
                for (blocks, overflow), scene_plan in batches:
                    device_batches += 1
                    multi_episode_batches += len(blocks) > 1
                    max_width = max(max_width, len(blocks))
                    overflow_blocks += overflow
                    values, gradients, batch_error = _differentiate_device_batch(
                        model, model, params, scene_params, batch_losses, blocks, difference_scale, options, adjoint, gradients, profile,
                        debug_validation=debug_validation, audit_behavior=audit_behavior, scene_plan=scene_plan,
                    )
                    # Release this plan before waiting for or submitting another batch.
                    del scene_plan
                    metrics_batches.append(values)
                    if batch_error is not None:
                        max_error = batch_error if max_error is None else max(max_error, batch_error)

                started = profile.start() if profile is not None and adjoint is not None else None
                history_gradient = None if adjoint is None else adjoint.gradient(model, params, history_params)
                if history_gradient is not None:
                    contraction, contribution = history_gradient
                    gradients = _accumulate(gradients, contribution)
                    evaluating = perf_counter() if started is not None else 0.0
                    mx.eval(gradients)
                    if debug_validation and not isfinite(contraction.item()):
                        raise GRPOError("Nonfinite GRPO history gradient")
                    adjoint_cohorts += 1
                    if profile is not None and started is not None and adjoint is not None:
                        profile.record("history_backward", started, evaluating, episodes=len(adjoint.queries))
            finally:
                del adjoint
    policy_loss = difference_loss = reference_kl = clipped = 0.0
    # Batch graphs materialize as they finish. Transfer the small metric rows
    # together and keep the original episode order and Python sum precision.
    if metrics_batches:
        # Reports are stacked FP32 rows; MLX's stub does not track tensor rank.
        rows = cast(list[list[float]], mx.concatenate(metrics_batches).tolist())
        for _, policy, difference, kl, outside, *_ in rows:
            policy_loss += policy
            difference_loss += difference
            reference_kl += kl
            clipped += outside
    objective_value = policy_loss + options.difference_weight * difference_loss + options.kl_weight * reference_kl
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, difference_loss, reference_kl, clipped)):
        raise GRPOError("Nonfinite GRPO objective or metrics")
    if gradients is not None:
        # Each contribution only adds to the FP32 buffer. An infinity or NaN
        # therefore remains nonfinite until the final pre-optimizer audit.
        started = profile.start() if profile is not None else None
        finite = _finite(gradients)
        evaluating = perf_counter() if started is not None else 0.0
        if not finite.item():
            raise GRPOError("Nonfinite GRPO gradient")
        if profile is not None and started is not None:
            profile.record("gradient_validation", started, evaluating)
        # A history-free cohort has zero history derivatives. Preserve the
        # optimizer's momentum and decay semantics for those trainable leaves.
        missing = {name: tree_map(lambda parameter: mx.zeros(parameter.shape, dtype=mx.float32), value)
                   for name, value in params.items() if name not in gradients}
        gradients |= missing
        _publish_update(model, optimizer, params, gradients, profile)
    return GRPOMetrics(
        objective_value, policy_loss, difference_loss, reference_kl, max_error,
        clipped / max(1, policy_decisions), len(groups), tied_groups, policy_decisions,
        policy_objective_decisions, difference_decisions, difference_only_decisions,
        gradients is not None, device_batches, multi_episode_batches, max_width, overflow_blocks, adjoint_cohorts, profile, dict(split_counts),
        prefetch_training_batches=prefetch,
    )


_HIDDEN_LINEAR_PREFIXES = (
    "backbone.layers.blocks.", "action_decoder.layers.blocks.",
    "history.temporal.blocks.", "history.pooling_attention.",
)
_HIDDEN_LINEAR_PATHS = ("history.pool_in", "history.pool_out")
_MUON_CONFIG_FIELDS = ("adamWLearningRate", "weightDecay", "muonWeightDecay", "momentum", "nesterov", "nsSteps")


def muon_parameter_names(model: nn.Module) -> frozenset[str]:
    """Hidden projections and GRU gate matrices use Muon; the remaining leaves use AdamW."""
    names: set[str] = set()
    for path, module in model.named_modules():
        if path.startswith("history.gru.layers.") and isinstance(module, nn.GRU):
            names.update(f"{path}.{gate}" for gate in ("Wx", "Wh") if module[gate].ndim == 2)
        elif isinstance(module, nn.Linear) and module.weight.ndim == 2 and (
            path.startswith(_HIDDEN_LINEAR_PREFIXES) or path in _HIDDEN_LINEAR_PATHS
        ):
            names.add(f"{path}.weight")
    return frozenset(names)


def make_optimizer(model: nn.Module, config: JSONObject) -> Optimizer:
    """Build an MLX optimizer from the canonical training/checkpoint settings."""
    name = string(config, "kind")
    learning_rate = real(config, "learningRate")
    beta1, beta2 = real(config, "beta1", 0.9), real(config, "beta2", 0.999)
    epsilon = real(config, "epsilon", 1e-8)
    bias_correction = flag(config, "biasCorrection")
    if (not 0 < learning_rate <= _FLOAT32_MAX or not 0 < epsilon <= _FLOAT32_MAX
            or beta1 >= 1 or beta2 >= 1):
        raise GRPOError("Expected positive Adam learning rate and epsilon, and betas in [0, 1)")
    betas = [beta1, beta2]
    if name == "adam":
        if any(key in config for key in _MUON_CONFIG_FIELDS):
            raise GRPOError("Adam does not take Muon or AdamW options")
        return Adam(learning_rate, betas=betas, eps=epsilon, bias_correction=bias_correction)
    if name != "muon":
        raise GRPOError(f"Unknown GRPO optimizer {name!r}")
    adam_rate = real(config, "adamWLearningRate")
    adam_decay = real(config, "weightDecay", 0.01)
    muon_decay = real(config, "muonWeightDecay", 0)
    momentum = real(config, "momentum", 0.95)
    if not 0 < adam_rate <= _FLOAT32_MAX or max(adam_decay, muon_decay) > _FLOAT32_MAX or momentum >= 1:
        raise GRPOError("Invalid GRPO Muon or companion AdamW settings")
    names = muon_parameter_names(model)
    return MultiOptimizer(
        [
            Muon(learning_rate, momentum=momentum, weight_decay=muon_decay,
                 nesterov=flag(config, "nesterov", True), ns_steps=integer(config, "nsSteps", 5)),
            AdamW(adam_rate, betas=betas, eps=epsilon, weight_decay=adam_decay, bias_correction=bias_correction),
        ],
        [lambda path, _gradient: path in names],
    )
