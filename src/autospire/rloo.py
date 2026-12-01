"""On-policy REINFORCE with a leave-one-out baseline for whole-run groups."""

from collections.abc import Iterator, Sequence, Sized
from dataclasses import dataclass, field, replace
from itertools import groupby
from math import fsum, isfinite
from time import perf_counter
from typing import Protocol, cast

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer, Muon, Optimizer
from mlx.utils import tree_flatten, tree_map

from autospire.batch_planning import BatchCandidate, plan_batches
from autospire.config import flag, integer, real, string
from autospire.json_types import JSONObject
from autospire.mlx_model.recipe_batching import RecipeDecisionWork, RecipeTrainingMemory

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
type _ParameterTree = dict[str, _ParameterNode]
type _ParameterNode = mx.array | _ParameterTree | list[_ParameterNode] | tuple[_ParameterNode, ...]
type _LossReport = tuple[mx.array, ...]
type _ModelLosses = tuple[list[mx.array | None], list[mx.array | None]]
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]


class RLOOError(ValueError):
    """A trajectory or model result fails the whole-run update contract."""


class RLOOBehaviorAuditError(RLOOError):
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


class RLOOStep(Protocol):
    @property
    def space(self) -> _ActionSpace: ...

    @property
    def targets(self) -> Sized: ...


class RLOOModel[Step: RLOOStep](Protocol):
    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[mx.array]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
    ) -> Sequence[_ModelLosses]: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    difference_weight: float = 0.5
    behavior_log_probability_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        if any(not isfinite(value) or not 0 <= value <= _FLOAT32_MAX for value in
               (self.difference_weight, self.behavior_log_probability_tolerance)):
            raise RLOOError("Invalid RLOO loss or behavior tolerance")

    @classmethod
    def from_config(cls, fields: JSONObject) -> RLOOOptions:
        return cls(
            difference_weight=real(fields, "differenceWeight"),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
        )


@dataclass(frozen=True, slots=True)
class Rollout[Step: RLOOStep]:
    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]


@dataclass(slots=True)
class RLOODeviceProfile:
    """Synchronized stage timing and active MLX bytes for one RLOO update."""

    phases: dict[str, float] = field(default_factory=dict)
    intervals: list[JSONObject] = field(default_factory=list)
    peak_active_bytes: int = 0

    def start(self) -> tuple[float, int]:
        active = mx.get_active_memory()
        # The device also serves inference between training packets.
        self.peak_active_bytes = max(self.peak_active_bytes, mx.get_peak_memory())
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
            "started_monotonic_seconds": start[0], "finished_monotonic_seconds": finished,
            "graph_seconds": graph_seconds, "evaluation_seconds": evaluation_seconds,
            "initial_active_bytes": start[1], "peak_active_bytes": peak, "evaluated_active_bytes": active,
        })

    def to_json(self) -> JSONObject:
        return {"phase_seconds": self.phases, "intervals": list(self.intervals), "peak_active_bytes": self.peak_active_bytes}


@dataclass(frozen=True, slots=True)
class RLOOMetrics:
    loss: float
    policy_loss: float
    difference_loss: float
    max_behavior_log_probability_error: float | None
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
    history_adjoint_cohort_count: int = 0
    device_profile: RLOODeviceProfile | None = None
    estimated_peak_active_bytes: int | None = None
    mean_abs_advantage: float | None = None
    nonzero_advantage_fraction: float | None = None

    def to_json(self) -> JSONObject:
        return {
            "loss": self.loss, "policyLoss": self.policy_loss,
            "differenceLoss": self.difference_loss,
            "maxBehaviorLogProbabilityError": self.max_behavior_log_probability_error,
            "groupCount": self.group_count,
            "tiedGroupCount": self.tied_group_count, "policyDecisionCount": self.policy_decision_count,
            "policyObjectiveDecisionCount": self.policy_objective_decision_count,
            "differenceDecisionCount": self.difference_decision_count,
            "differenceOnlyDecisionCount": self.difference_only_decision_count,
            "didUpdate": self.did_update,
            "deviceBatchCount": self.device_batch_count, "multiEpisodeBatchCount": self.multi_episode_batch_count,
            "maxEpisodeBatchWidth": self.max_episode_batch_width,
            "historyAdjointCohortCount": self.history_adjoint_cohort_count,
            "estimatedPeakActiveBytes": self.estimated_peak_active_bytes,
            "meanAbsAdvantage": self.mean_abs_advantage,
            "nonzeroAdvantageFraction": self.nonzero_advantage_fraction,
        }


def group_advantages(rewards: Sequence[float]) -> tuple[float, ...]:
    """Subtract the mean reward of the other rollouts from each reward."""
    size = len(rewards)
    if size < 2 or not all(isfinite(reward) for reward in rewards):
        raise RLOOError("A RLOO group requires at least two finite episode rewards")
    lowest, highest = min(rewards), max(rewards)
    if lowest == highest:
        return (0.0,) * size
    # Center first to preserve small score differences when averaging.
    origin = lowest / 2 + highest / 2
    centered = tuple(reward - origin for reward in rewards)
    mean = fsum(value / size for value in centered)
    # Subtracting the mean of the other scores is equivalent to this correction.
    leave_one_out = size / (size - 1)
    advantages = tuple((value - mean) * leave_one_out for value in centered)
    if not all(isfinite(advantage) for advantage in advantages):
        raise RLOOError("Nonfinite RLOO advantage")
    return advantages


@dataclass(frozen=True, slots=True)
class _Episode[Step: RLOOStep]:
    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    covered: tuple[bool, ...]
    behavior_logs: Sequence[float]
    advantage: float
    policy_scale: float
    policy_signal: bool


def _valid_logs(logs: Sequence[float], choices: tuple[bool, ...]) -> bool:
    return len(logs) == len(choices) and all(
        not selected or -_FLOAT32_MAX <= log_probability <= 0
        for selected, log_probability in zip(choices, logs, strict=True)
    )


def _prepare[Step: RLOOStep](
    groups: Sequence[Sequence[Rollout[Step]]], auxiliary: Sequence[Sequence[Step]], options: RLOOOptions,
    *, debug_validation: bool,
) -> tuple[list[_Episode[Step]], int, int]:
    episodes: list[_Episode[Step]] = []
    tied_groups = 0
    policy_decisions = 0
    group_count = len(groups)
    use_difference = options.difference_weight > 0
    for group in groups:
        advantages = group_advantages([run.reward for run in group])
        tied_groups += not any(advantages)
        scale = 1 / (group_count * len(group))
        for run, advantage in zip(group, advantages, strict=True):
            choices = tuple(step.space.has_choice for step in run.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            policy_signal = advantage != 0 and choice_count != 0
            if debug_validation and not _valid_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("RLOO rollout requires settled steps and their behavior log probabilities")
            # A zero-advantage rollout needs action scores only for the audit.
            if not (policy_signal or debug_validation):
                choices = (False,) * len(choices)
            episodes.append(_Episode(
                len(episodes), run.steps, choices, tuple(use_difference and bool(step.targets) for step in run.steps),
                run.behavior_log_probabilities, advantage, scale, policy_signal,
            ))
    if use_difference:
        for steps in auxiliary:
            episodes.append(_Episode(
                len(episodes), steps, (False,) * len(steps), tuple(bool(step.targets) for step in steps),
                (), 0.0, 0.0, False,
            ))
    return episodes, tied_groups, policy_decisions


@dataclass(frozen=True, slots=True)
class _Block[Step: RLOOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]

    @property
    def has_signal(self) -> bool:
        return any(self.episode.covered[position] or (self.episode.policy_signal and self.episode.choices[position])
                   for position in self.positions)

    @property
    def request(self) -> TrainingLossRequest[Step]:
        return (self.episode.steps, self.positions, tuple(self.episode.choices[position] for position in self.positions),
                any(self.episode.covered[position] for position in self.positions))


@dataclass(frozen=True, slots=True)
class _RecipeEpisodeWork[Step: RLOOStep]:
    block: _Block[Step]
    positions: tuple[tuple[int, RecipeDecisionWork], ...]
    history_rows: int
    history_pool_length: int
    largest_scene: int
    has_signal: bool


@dataclass(frozen=True, slots=True)
class _RecipeCohort[Step: RLOOStep]:
    episodes: tuple[_Block[Step], ...]
    batches: tuple[tuple[_Block[Step], ...], ...]


@dataclass(frozen=True, slots=True)
class _RecipeMemoryPlan[Step: RLOOStep]:
    cohorts: tuple[_RecipeCohort[Step], ...]
    peak_bytes: int


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then consecutive scenes within each cohort."""
    work: list[_RecipeEpisodeWork[Step]] = []
    for episode in episodes:
        positions = tuple(i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
                          if choice or covered)
        if not positions:
            continue
        estimates = model.training_memory_work(episode.steps, include_policy=episode.choices,
                                               include_difference=episode.covered)
        scenes = tuple((position, estimates[position]) for position in positions)
        largest_scene = max(memory.scene(0, shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows, 0).peak_bytes
                            for _, shape in scenes)
        history = estimates[:positions[-1]]
        rows = sum(estimate.history_rows for estimate in history)
        pool_length = max((estimate.history_pool_rows for estimate in history), default=0)
        block = _Block(episode, positions)
        work.append(_RecipeEpisodeWork(block, scenes, rows, pool_length, largest_scene, block.has_signal))

    peak = memory.active_bytes
    if any(row.has_signal for row in work):
        peak = optimizer_peak_bytes
        if peak > budget_bytes:
            raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

    def history_candidates(start: int) -> Iterator[BatchCandidate]:
        rows = steps = longest = largest_scene = pool_length = 0
        backward = False
        for index in range(start, len(work)):
            item = work[index]
            length = item.block.positions[-1]
            width = index - start + 1
            rows += item.history_rows
            steps += length
            longest = max(longest, length)
            largest_scene = max(largest_scene, item.largest_scene)
            pool_length = max(pool_length, item.history_pool_length)
            backward |= item.has_signal
            resident = memory.history_resident_bytes(width, longest)
            history_peak, padded_work = memory.history_peak(width, longest, rows, steps, pool_length, backward=backward)
            required = max(history_peak, largest_scene + resident)
            if required > budget_bytes:
                # Both the padded history and the largest singleton are monotone.
                if width == 1:
                    raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit episode "
                                    f"{item.block.episode.index} with its causal history and smallest scene batches "
                                    f"(estimated {required} bytes)")
                break
            yield BatchCandidate(index + 1, required, 512 + padded_work)

    history = plan_batches(tuple(history_candidates(i) for i in range(len(work))), budget_bytes)
    assert history is not None  # Each history candidate row admits its singleton or raises.
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        start = history_batch.stop
        resident = memory.history_resident_bytes(len(cohort), max(row.block.positions[-1] for row in cohort))
        positions = tuple((row.block.episode, position, shape) for row in cohort for position, shape in row.positions)

        scene = memory.plan_scenes(tuple(shape for _, _, shape in positions), resident_bytes=resident, budget_bytes=budget_bytes)
        assert scene is not None  # Cohort admission checked its largest singleton.
        first = 0
        batches = []
        for batch in scene:
            blocks = tuple(_Block(episode, tuple(position for _, position, _ in entries))
                           for episode, entries in groupby(positions[first:batch.stop], key=lambda entry: entry[0]))
            batches.append(blocks)
            first = batch.stop
            peak = max(peak, batch.peak_bytes)
        peak = max(peak, history_batch.peak_bytes)
        cohorts.append(_RecipeCohort(tuple(row.block for row in cohort), tuple(batches)))
    return _RecipeMemoryPlan(tuple(cohorts), peak)


def _block_loss[Step: RLOOStep](
    block: _Block[Step], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
) -> tuple[_LossReport, mx.array | None]:
    episode = block.episode
    positions = block.positions
    output, differences = losses
    if debug_validation and (len(output) != len(positions) or len(differences) != len(positions)):
        raise RLOOError("RLOO model results must correspond to the requested decision positions")
    scores: list[mx.array] = []
    score_positions: list[int] = []
    difference_losses: list[mx.array] = []
    for position, score, difference in zip(positions, output, differences, strict=True):
        if episode.choices[position]:
            if score is None or (debug_validation and score.ndim != 0):
                raise RLOOError("Missing scalar RLOO log probability for a requested decision")
            scores.append(score.astype(mx.float32))
            if audit_behavior:
                score_positions.append(position)
        if episode.covered[position]:
            if difference is None or (debug_validation and difference.ndim != 0):
                raise RLOOError("Missing scalar RLOO loss for a covered difference decision")
            difference_losses.append(difference.astype(mx.float32))

    zero = mx.array(0.0, dtype=mx.float32)
    policy_loss, max_error = zero, zero
    worst_position = None
    difference_loss = mx.sum(mx.stack(difference_losses)) * difference_scale if difference_losses else zero
    if scores:
        current = mx.stack(scores)
        if episode.policy_signal:
            policy_loss = -mx.sum(current) * (episode.advantage * episode.policy_scale)
        if audit_behavior:
            behavior = mx.array([episode.behavior_logs[position] for position in score_positions], dtype=mx.float32)
            errors = mx.stop_gradient(mx.abs(current - behavior))
            errors = mx.where(mx.isfinite(errors), errors, mx.inf)
            worst = mx.argmax(errors)
            max_error = errors[worst]
            worst_position = mx.array(score_positions, dtype=mx.int32)[worst]
    total = policy_loss + options.difference_weight * difference_loss
    report = (total, policy_loss, difference_loss)
    if audit_behavior:
        return (*report, max_error), worst_position if worst_position is not None else mx.array(-1, dtype=mx.int32)
    return report, None


def _stack_reports[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...], losses: Sequence[_ModelLosses], difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
) -> tuple[mx.array, mx.array | None]:
    reports, worst = zip(*(_block_loss(block, loss, difference_scale, options,
                                      debug_validation=debug_validation, audit_behavior=audit_behavior)
                          for block, loss in zip(blocks, losses, strict=True)), strict=True)
    return mx.stack([mx.stack(report) for report in reports]), (
        mx.stack([position for position in worst if position is not None]) if audit_behavior else None
    )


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


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[mx.array]
    cotangents: list[mx.array | None]

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], episodes: Sequence[_Block[Step]], profile: RLOODeviceProfile | None,
        *, debug_validation: bool,
    ) -> _CohortAdjoint[Step]:
        started = profile.start() if profile is not None else None
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        readouts = [readout.astype(mx.float32) for readout in model.training_history_readouts(queries)]
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise RLOOError("RLOO history readouts must cover every position in its requested causal prefix")
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(readouts)
        if profile is not None and started is not None:
            profile.record("history_forward", started, evaluating, episodes=len(episodes))
        indices = {block.episode.index: index for index, block in enumerate(episodes)}
        return cls(model, queries, indices, readouts, [None] * len(episodes))

    def select(self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array]) -> tuple[mx.array, ...]:
        return tuple(self.readouts[self.episode_indices[block.episode.index]][rows]
                     for block, rows in zip(blocks, positions, strict=True))

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array], gradients: Sequence[mx.array],
    ) -> list[mx.array]:
        updated: list[mx.array] = []
        for block, rows, grad in zip(blocks, positions, gradients, strict=True):
            if not block.has_signal:
                continue
            index = self.episode_indices[block.episode.index]
            total = self.cotangents[index]
            if total is None:
                total = mx.zeros_like(self.readouts[index])
            total = total.at[rows].add(grad.astype(mx.float32))
            self.cotangents[index] = total
            updated.append(total)
        return updated

    def gradient(self, module: nn.Module, params: _ParameterTree) -> tuple[mx.array, _ParameterTree] | None:
        if not any(value is not None for value in self.cotangents):
            return None

        def objective(bound_params: _ParameterTree) -> mx.array:
            module.update(bound_params)
            readouts = self.model.training_history_readouts(self.queries)
            terms = [mx.sum(readout.astype(mx.float32) * cotangent)
                     for readout, cotangent in zip(readouts, self.cotangents, strict=True) if cotangent is not None]
            return mx.sum(mx.stack(terms))

        try:
            return mx.value_and_grad(objective)(params)
        finally:
            module.update(params)


def _differentiate_device_batch[Step: RLOOStep](
    module: nn.Module, params: _ParameterTree, blocks: tuple[_Block[Step], ...], difference_scale: float,
    options: RLOOOptions, adjoint: _CohortAdjoint[Step], gradients: _ParameterTree | None,
    profile: RLOODeviceProfile | None, *, debug_validation: bool, audit_behavior: bool,
) -> tuple[mx.array, _ParameterTree | None, float | None]:
    started = profile.start() if profile is not None else None
    positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
    selected = adjoint.select(blocks, positions)
    requests = tuple(block.request for block in blocks)

    def report(readouts: Sequence[mx.array]) -> tuple[mx.array, mx.array | None]:
        losses = adjoint.model.training_batch_losses(requests, readout_rows=[row for pack in readouts for row in pack])
        if debug_validation and len(losses) != len(blocks):
            raise RLOOError("RLOO device results must correspond to the requested episode blocks")
        return _stack_reports(blocks, losses, difference_scale, options,
                              debug_validation=debug_validation, audit_behavior=audit_behavior)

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

        try:
            (total, values, worst_positions), (block_gradients, d_readouts) = mx.value_and_grad(
                objective, argnums=(0, 1),
            )(params, selected)
            cotangents = adjoint.accumulate(blocks, positions, d_readouts)
        finally:
            module.update(params)

        gradients = _accumulate(gradients, block_gradients)
        if debug_validation:
            flags = mx.stack((mx.isfinite(total), _finite({"historyCotangents": cotangents})))
        phase = "gradient_batch"
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(gradients, cotangents, values, worst_positions, flags)

    if profile is not None and started is not None:
        profile.record(phase, started, evaluating, episodes=len(blocks),
                       decisions=sum(len(block.positions) for block in blocks))

    max_error = None
    if worst_positions is not None:
        # The packed report is FP32 and this slice selects one column.
        errors = cast(list[float], values[:, -1].tolist())
        max_error = max(errors)
        if max_error > options.behavior_log_probability_tolerance:
            row = next(row for row, error in enumerate(errors) if error > options.behavior_log_probability_tolerance)
            episode = blocks[row].episode
            position = int(cast(int, worst_positions[row].item()))
            context = _batch_context(blocks)
            raise RLOOBehaviorAuditError(episode.index, position, sum(episode.choices[:position]),
                                         errors[row], options.behavior_log_probability_tolerance,
                                         batch_context=context)
    if flags is not None:
        total_finite, cotangents_finite = flags.tolist()
        if not total_finite:
            raise RLOOError("Nonfinite RLOO objective or metrics")
        if not cotangents_finite:
            raise RLOOError("Nonfinite RLOO history cotangent")
    if debug_validation and not mx.all(mx.isfinite(values)).item():
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return values, gradients, max_error


def _batch_context[Step: RLOOStep](blocks: tuple[_Block[Step], ...]) -> JSONObject:
    return {
        "members": [{"episode": block.episode.index, "positions": list(block.positions),
                     "first": block.positions[0], "last": block.positions[-1]} for block in blocks],
    }


def _finite(tree: _ParameterTree) -> mx.array:
    checks = [mx.all(mx.isfinite(leaf)) for _, leaf in tree_flatten(tree)]
    return mx.all(mx.stack(checks)) if checks else mx.array(True)


def _publish_update(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, grads: _ParameterTree, profile: RLOODeviceProfile | None,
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
            raise RLOOError("Nonfinite RLOO optimizer update")
        model.update(next_params)
        if profile is not None and started is not None:
            profile.record("optimizer", started, evaluating)
    except BaseException:
        model.update(params)
        optimizer.state = original_state
        raise


@dataclass(slots=True)
class _ComputedUpdate:
    metrics: RLOOMetrics
    gradients: _ParameterTree | None


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool, profile: RLOODeviceProfile | None,
    memory_plan: _RecipeMemoryPlan[Step],
) -> _ComputedUpdate:
    """Accumulate all device batches at the sampling weights."""
    assert isinstance(model, nn.Module)
    audit_behavior = debug_validation and policy_decisions > 0
    policy_objective_decisions = sum(sum(episode.choices) for episode in episodes if episode.policy_signal)
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    difference_only_decisions = sum(
        target and not (episode.policy_signal and choice)
        for episode in episodes for target, choice in zip(episode.covered, episode.choices, strict=True)
    )
    difference_scale = 1 / difference_decisions if difference_decisions else 0.0
    params: _ParameterTree = model.trainable_parameters()
    gradients: _ParameterTree | None = None
    metrics_batches: list[mx.array] = []
    max_error: float | None = None
    device_batches = multi_episode_batches = max_width = adjoint_cohorts = 0
    for cohort in memory_plan.cohorts:
        adjoint = _CohortAdjoint.prepare(model, cohort.episodes, profile, debug_validation=debug_validation)
        for blocks in cohort.batches:
            device_batches += 1
            multi_episode_batches += len(blocks) > 1
            max_width = max(max_width, len(blocks))
            values, gradients, batch_error = _differentiate_device_batch(
                model, params, blocks, difference_scale, options, adjoint, gradients, profile,
                debug_validation=debug_validation, audit_behavior=audit_behavior,
            )
            metrics_batches.append(values)
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)

        started = profile.start() if profile is not None else None
        history_gradient = adjoint.gradient(model, params)
        if history_gradient is not None:
            contraction, contribution = history_gradient
            gradients = _accumulate(gradients, contribution)
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(gradients)
            if debug_validation and not isfinite(contraction.item()):
                raise RLOOError("Nonfinite RLOO history gradient")
            adjoint_cohorts += 1
            if profile is not None and started is not None:
                profile.record("history_backward", started, evaluating, episodes=len(adjoint.queries))
            del history_gradient, contraction, contribution
        del adjoint
    policy_loss = difference_loss = 0.0
    # Batch graphs materialize as they finish. Transfer the small metric rows
    # together and keep the original episode order and Python sum precision.
    if metrics_batches:
        # Reports are stacked FP32 rows; MLX's stub does not track tensor rank.
        rows = cast(list[list[float]], mx.concatenate(metrics_batches).tolist())
        for _, policy, difference, *_ in rows:
            policy_loss += policy
            difference_loss += difference
    objective_value = _checked_objective(options, policy_loss, difference_loss)
    return _ComputedUpdate(RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions, difference_decisions, difference_only_decisions,
        gradients is not None, device_batches, multi_episode_batches, max_width, adjoint_cohorts, profile,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
    ), gradients)


def _checked_objective(options: RLOOOptions, policy_loss: float, difference_loss: float) -> float:
    objective_value = policy_loss + options.difference_weight * difference_loss
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, difference_loss)):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return objective_value


def _validate_and_publish(
    model: nn.Module, optimizer: Optimizer, gradients: _ParameterTree | None, profile: RLOODeviceProfile | None,
) -> None:
    if gradients is not None:
        params: _ParameterTree = model.trainable_parameters()
        # Each contribution only adds to the FP32 buffer. An infinity or NaN
        # therefore remains nonfinite until the final pre-optimizer audit.
        started = profile.start() if profile is not None else None
        finite = _finite(gradients)
        evaluating = perf_counter() if started is not None else 0.0
        if not finite.item():
            raise RLOOError("Nonfinite RLOO gradient")
        if profile is not None and started is not None:
            profile.record("gradient_validation", started, evaluating)
        # A history-free cohort has zero history derivatives. Preserve the
        # optimizer's momentum and decay semantics for those trainable leaves.
        missing = {name: tree_map(lambda parameter: mx.zeros(parameter.shape, dtype=mx.float32), value)
                   for name, value in params.items() if name not in gradients}
        gradients |= missing
        _publish_update(model, optimizer, params, gradients, profile)


def train_rloo[Step: RLOOStep](
    model: RLOOModel[Step], optimizer: Optimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[Step]] = (),
    debug_validation: bool = False, profile_device_memory: bool = False,
) -> RLOOMetrics:
    """Apply one optimizer update to trajectories sampled at the current policy."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be an MLX module")
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    episodes, tied_groups, policy_decisions = _prepare(groups, auxiliary, options, debug_validation=debug_validation)
    profile = RLOODeviceProfile() if profile_device_memory else None
    planning = perf_counter() if profile is not None else 0.0
    mx.eval(model.parameters(), optimizer.state)
    gradients = 4 * sum(array.size for _, array in tree_flatten(model.trainable_parameters()))
    memory = model.training_memory(mx.get_active_memory(), gradients)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MultiOptimizer)),
    )
    if profile is not None:
        profile.phases["batch_planning"] = perf_counter() - planning
    computed = _compute_update(
        model, episodes, group_count=len(groups), tied_groups=tied_groups,
        policy_decisions=policy_decisions, options=options,
        debug_validation=debug_validation, profile=profile, memory_plan=memory_plan,
    )
    _validate_and_publish(model, optimizer, computed.gradients, profile)
    qualified = sum(map(len, groups))
    advantages = tuple(episode.advantage for episode in episodes[:qualified])
    return replace(
        computed.metrics,
        mean_abs_advantage=fsum(map(abs, advantages)) / qualified if qualified else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / qualified if qualified else None,
    )


_HIDDEN_LINEAR_PREFIXES = (
    "backbone.layers.blocks.", "action_decoder.layers.blocks.",
    "history.temporal.blocks.", "history.pooling_attention.",
    "history.mingru.layers.", "scene.blocks.", "prefix_layers.",
)
_HIDDEN_LINEAR_PATHS = ("history.pool_in", "history.pool_out")
_MUON_CONFIG_FIELDS = ("adamWLearningRate", "weightDecay", "muonWeightDecay", "momentum", "nesterov", "nsSteps")


def muon_parameter_names(model: nn.Module) -> frozenset[str]:
    """Hidden projections and recurrent matrices use Muon; the remaining leaves use AdamW."""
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
        raise RLOOError("Expected positive Adam learning rate and epsilon, and betas in [0, 1)")
    betas = [beta1, beta2]
    if name == "adam":
        if any(key in config for key in _MUON_CONFIG_FIELDS):
            raise RLOOError("Adam does not take Muon or AdamW options")
        return Adam(learning_rate, betas=betas, eps=epsilon, bias_correction=bias_correction)
    if name != "muon":
        raise RLOOError(f"Unknown RLOO optimizer {name!r}")
    adam_rate = real(config, "adamWLearningRate")
    adam_decay = real(config, "weightDecay", 0.01)
    muon_decay = real(config, "muonWeightDecay", 0)
    momentum = real(config, "momentum", 0.95)
    if not 0 < adam_rate <= _FLOAT32_MAX or max(adam_decay, muon_decay) > _FLOAT32_MAX or momentum >= 1:
        raise RLOOError("Invalid RLOO Muon or companion AdamW settings")
    names = muon_parameter_names(model)
    return MultiOptimizer(
        [
            Muon(learning_rate, momentum=momentum, weight_decay=muon_decay,
                 nesterov=flag(config, "nesterov", True), ns_steps=integer(config, "nsSteps", 5)),
            AdamW(adam_rate, betas=betas, eps=epsilon, weight_decay=adam_decay, bias_correction=bias_correction),
        ],
        [lambda path, _gradient: path in names],
    )
