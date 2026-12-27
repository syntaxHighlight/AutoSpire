"""Deterministic training targets and per-character ascension progression."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import count, islice
from math import ceil, exp, isfinite, log
from random import Random
from statistics import fmean
from typing import Self

from autospire.config import (
    CurriculumConfig,
    TrainingConfig,
    integer,
    normalize_character_name,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, json_object

_RECENT_GROUPS = 8
_ROLE_GROUPS_PER_WINDOW = 8
_ROLE_ASCENSION_GAP_WEIGHT = 0.20
_ROLE_NEED_TEMPERATURE = 0.35
_ROLE_MAX_SHARE = 0.35
_PREVIEW_MIN_WIN_RATE = 0.35
_PREVIEW_MIN_VERIFIED = 16
type _OutcomeWindow = tuple[tuple[int, int], ...]


def is_complete_evaluation_panel(wins: int, verified: int, attempts: int, *, expected_attempts: int) -> bool:
    """True iff every configured held-out seed reached a verified terminal run."""
    return (
        type(wins) is int
        and type(verified) is int
        and type(attempts) is int
        and expected_attempts >= 1
        and attempts == expected_attempts
        and verified == attempts
        and 0 <= wins <= verified
    )


@dataclass(frozen=True, slots=True)
class BlockedPromotion:
    character: str
    ascension: int
    wins: int
    verified: int
    attempts: int


@dataclass(frozen=True, slots=True)
class CurriculumObservation:
    target: RunTarget
    wins: int
    verified: int
    mean_decisions: float | None = None


@dataclass(frozen=True, slots=True)
class _CharacterProgress:
    target: RunTarget
    eval_history: tuple[tuple[int, int], ...] = ()
    outcomes: tuple[_OutcomeWindow, ...] = ((),)
    assigned_groups: int = 0
    last_group: int = 0  # One-based, with zero for a character that has never been picked.
    decision_history: tuple[tuple[float, ...], ...] = ((),)
    preview_visits: int = 0

    def sampling_weights(self) -> tuple[float, ...]:
        weights: list[float] = []
        for window in self.outcomes:
            wins = sum(wins for wins, _ in window)
            verified = sum(verified for _, verified in window)
            win_rate = (wins + 1) / (verified + 2)
            weights.append(4 * win_rate * (1 - win_rate))
        return tuple(weights)

    def frontier_win_rate(self) -> float:
        window = self.outcomes[-1]
        wins = sum(w for w, _ in window)
        verified = sum(v for _, v in window)
        return (wins + 1.0) / (verified + 2.0)

    def frontier_verified(self) -> int:
        return sum(v for _, v in self.outcomes[-1])

    def frontier_mean_decisions(self) -> float | None:
        recent = self.decision_history[-1]
        return fmean(recent) if recent else None


def _clamped_softmax(needs: list[float], temperature: float, min_share: float, max_share: float) -> list[float]:
    """KL-project softmax(needs / temperature) onto {p in [min_share, max_share]^n : sum(p) = 1}."""
    n = len(needs)
    if n == 0:
        raise ValueError("needs must be non-empty")
    if not isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")
    if (
        not isfinite(min_share)
        or not isfinite(max_share)
        or min_share < -1e-12
        or min_share > max_share + 1e-12
        or min_share * n > 1.0 + 1e-12
        or max_share * n < 1.0 - 1e-12
    ):
        raise ValueError("Infeasible share bounds")
    if not all(isfinite(need) for need in needs):
        raise ValueError("needs must be finite")
    if n == 1:
        return [1.0]

    lo = max(0.0, min_share)
    hi = min(1.0, max_share)
    if lo * n >= 1.0 - 1e-15 or hi * n <= 1.0 + 1e-15 or hi - lo <= 1e-15:
        return [1.0 / n] * n

    max_need = max(needs)
    z = [(need - max_need) / temperature for need in needs]
    log_hi = log(hi)
    log_lo = log(lo) if lo > 0.0 else None
    tau_hi = [log_hi - zi for zi in z]
    tau_lo = [log_lo - zi for zi in z] if log_lo is not None else None

    def _sum_at(tau: float) -> float:
        total = 0.0
        for i, zi in enumerate(z):
            if tau >= tau_hi[i]:
                total += hi
            elif tau_lo is not None and tau <= tau_lo[i]:
                total += lo
            else:
                val = exp(zi + tau)
                if val < lo:
                    val = lo
                elif val > hi:
                    val = hi
                total += val
        return total

    breakpoints = list(tau_hi)
    if tau_lo is not None:
        breakpoints.extend(tau_lo)
    taus = sorted(set(breakpoints))

    if tau_lo is None and _sum_at(taus[0]) >= 1.0:
        exps = [exp(zi) for zi in z]
        total = sum(exps)
        shares = [min(hi, max(lo, val / total)) for val in exps]
    else:
        lo_idx = 0
        hi_idx = len(taus) - 1
        while hi_idx - lo_idx > 1:
            mid = (lo_idx + hi_idx) // 2
            if _sum_at(taus[mid]) < 1.0:
                lo_idx = mid
            else:
                hi_idx = mid
        tau_left = taus[lo_idx]
        tau_right = taus[hi_idx]
        upper = [i for i in range(n) if tau_hi[i] <= tau_left]
        lower = [i for i in range(n) if tau_lo is not None and tau_lo[i] >= tau_right]
        free = [
            i for i in range(n)
            if tau_hi[i] > tau_left and (tau_lo is None or tau_lo[i] < tau_right)
        ]
        shares = [0.0] * n
        for i in upper:
            shares[i] = hi
        for i in lower:
            shares[i] = lo
        if free:
            remaining = 1.0 - len(upper) * hi - len(lower) * lo
            z_max = max(z[i] for i in free)
            weights = [exp(z[i] - z_max) for i in free]
            weight_sum = sum(weights)
            for i, weight in zip(free, weights, strict=True):
                shares[i] = min(hi, max(lo, remaining * (weight / weight_sum)))

    err = 1.0 - sum(shares)
    if abs(err) > 1e-15:
        slacks = [hi - share if err > 0.0 else share - lo for share in shares]
        total_slack = sum(slacks)
        if total_slack > 0.0:
            for i in range(n):
                if slacks[i] > 0.0:
                    shares[i] = min(hi, max(lo, shares[i] + err * (slacks[i] / total_slack)))
    return shares


@dataclass(frozen=True, slots=True)
class CurriculumState:
    _settings: CurriculumConfig | None
    _initial_ascension: int
    _evaluation_size: int
    _training_seed: int
    _characters: tuple[_CharacterProgress, ...]

    @classmethod
    def initial(cls, configuration: TrainingConfig) -> Self:
        settings = configuration.curriculum
        ascension = configuration.engine_ascension
        initial_ascension = ascension or 0
        evaluation_size = 0
        if settings is not None:
            assert configuration.evaluation is not None
            evaluation_size = len(configuration.evaluation.seeds)
            ascension = initial_ascension
        return cls(settings, initial_ascension, evaluation_size, configuration.training_seed, tuple(
            _CharacterProgress(RunTarget(character, ascension)) for character in configuration.rollout_characters
        ))

    def targets(self, round_number: int, groups: int) -> tuple[RunTarget, ...]:
        """Assign targets to a round's fresh groups using one-based round numbers."""
        return self.plan_targets(round_number, groups)[0]

    def plan_targets(
        self,
        round_number: int,
        groups: int,
        *,
        preview_offsets: Mapping[str, int] | None = None,
    ) -> tuple[tuple[RunTarget, ...], dict[str, int]]:
        """Assign targets and report per-character frontier/preview visits allocated for in-flight tracking."""
        allocated: dict[str, int] = {}
        assigned = tuple(islice(
            self._targets(
                round_number,
                (round_number - 1) * groups,
                preview_offsets=preview_offsets,
                allocated_preview=allocated,
            ),
            groups,
        ))
        return assigned, allocated

    def _targets(
        self,
        round_number: int,
        start: int,
        *,
        preview_offsets: Mapping[str, int] | None = None,
        allocated_preview: dict[str, int] | None = None,
    ) -> Iterator[RunTarget]:
        role_count = len(self._characters)
        if self._settings is None:
            for index in count(start):
                yield self._characters[index % role_count].target
            return

        retention = Fraction(str(self._settings.retention_fraction))
        frontier_share = Fraction(str(self._settings.frontier_min_fraction)) / (1 - retention)
        preview = Fraction(str(self._settings.frontier_preview_fraction))
        weights = tuple(progress.sampling_weights() for progress in self._characters)
        preview_eligible = tuple(
            (
                preview > 0
                and progress.target.ascension is not None
                and progress.target.ascension < self._settings.max_ascension
                and progress.frontier_verified() >= _PREVIEW_MIN_VERIFIED
                and progress.frontier_win_rate() >= _PREVIEW_MIN_WIN_RATE
            )
            for progress in self._characters
        )
        frontier_visits = [
            progress.preview_visits + (preview_offsets.get(progress.target.character, 0) if preview_offsets else 0)
            for progress in self._characters
        ]
        exploration = self._settings.role_exploration_fraction
        if exploration is None:
            assignments = (
                (index, index // role_count, index % role_count)
                for index in count(start)
            )
        else:
            assignments = self._adaptive_assignments(exploration, round_number)
        for index, visit, role in assignments:
            frontier_target = self._characters[role].target
            assert frontier_target.ascension is not None
            target = frontier_target
            earlier_levels = frontier_target.ascension - self._initial_ascension
            if earlier_levels:
                retained = int(visit * retention)
                if int((visit + 1) * retention) > retained:
                    target = RunTarget(frontier_target.character, self._initial_ascension + retained % earlier_levels)
                else:
                    # Rounding up the frontier count keeps its minimum while old slots round down.
                    available = visit - retained
                    if ceil((available + 1) * frontier_share) == ceil(available * frontier_share):
                        rng = Random((self._training_seed << 64) + index)
                        level = rng.choices(range(earlier_levels + 1), weights=weights[role])[0]
                        target = RunTarget(frontier_target.character, self._initial_ascension + level)
            if (
                preview > 0
                and frontier_target.ascension < self._settings.max_ascension
                and target.ascension == frontier_target.ascension
            ):
                fv = frontier_visits[role]
                frontier_visits[role] = fv + 1
                if allocated_preview is not None:
                    allocated_preview[frontier_target.character] = (
                        allocated_preview.get(frontier_target.character, 0) + 1
                    )
                if preview_eligible[role] and int((fv + 1) * preview) > int(fv * preview):
                    target = RunTarget(frontier_target.character, frontier_target.ascension + 1)
            yield target

    def _adaptive_assignments(
        self, exploration: float, round_number: int,
    ) -> Iterator[tuple[int, int, int]]:
        roles = range(len(self._characters))
        n_roles = len(roles)
        max_asc = max(
            (progress.target.ascension for progress in self._characters if progress.target.ascension is not None),
            default=self._initial_ascension,
        )
        needs = [
            (1.0 - progress.frontier_win_rate())
            + _ROLE_ASCENSION_GAP_WEIGHT * (max_asc - (progress.target.ascension or 0))
            for progress in self._characters
        ]
        min_share = 0.5 / n_roles
        max_share = max(_ROLE_MAX_SHARE, 1.0 / n_roles)
        progress_weights = _clamped_softmax(needs, _ROLE_NEED_TEMPERATURE, min_share, max_share)
        visits = [progress.assigned_groups for progress in self._characters]
        last_groups = [progress.last_group for progress in self._characters]
        start = sum(visits)
        rng = Random(f"curriculum-role:{self._training_seed}:{round_number}")
        for index in count(start):
            ages = [index + 1 - last_group for last_group in last_groups]
            total_age = sum(ages)
            weights = [
                (1 - exploration) * progress_weight + exploration * age / total_age
                for progress_weight, age in zip(progress_weights, ages, strict=True)
            ]
            role = rng.choices(roles, weights=weights)[0]
            yield index, visits[role], role
            visits[role] += 1
            last_groups[role] = index + 1

    def evaluation_targets(self) -> tuple[RunTarget, ...]:
        return tuple(character.target for character in self._characters)

    def frontier_mean_decisions(self) -> dict[tuple[str, int], float]:
        result: dict[tuple[str, int], float] = {}
        for progress in self._characters:
            mean = progress.frontier_mean_decisions()
            if mean is not None and progress.target.ascension is not None:
                result[progress.target.character, progress.target.ascension] = mean
        return result

    def observe(self, groups: Iterable[CurriculumObservation]) -> Self:
        """A complete RLOO group provides both an assignment and an outcome."""
        settings = self._settings
        if settings is None:
            return self

        roles = {
            normalize_character_name(progress.target.character): role
            for role, progress in enumerate(self._characters)
        }
        characters = list(self._characters)
        group_number = sum(progress.assigned_groups for progress in characters)
        adaptive_roles = settings.role_exploration_fraction is not None
        track_preview = settings.frontier_preview_fraction > 0
        for group in groups:
            if not adaptive_roles and not track_preview and group.verified < 2:
                continue
            target = group.target
            role = roles[normalize_character_name(target.character)]
            progress = characters[role]
            assert target.ascension is not None
            assert progress.target.ascension is not None
            level = target.ascension - self._initial_ascension
            assert 0 <= level <= len(progress.outcomes) and 0 <= group.wins <= group.verified
            outcomes = progress.outcomes
            if group.verified >= 2 and level < len(progress.outcomes):
                recent = (*outcomes[level], (group.wins, group.verified))[-_RECENT_GROUPS:]
                outcomes = (*outcomes[:level], recent, *outcomes[level + 1:])
            preview_visits = progress.preview_visits
            if (
                track_preview
                and progress.target.ascension < settings.max_ascension
                and target.ascension >= progress.target.ascension
            ):
                preview_visits += 1
            if not adaptive_roles:
                characters[role] = replace(progress, outcomes=outcomes, preview_visits=preview_visits)
            else:
                group_number += 1
                history = progress.decision_history
                if (
                    group.verified >= 2 and group.mean_decisions is not None and group.mean_decisions > 0
                    and target.ascension == progress.target.ascension
                ):
                    recent_decisions = (*history[-1], group.mean_decisions)[-2 * _ROLE_GROUPS_PER_WINDOW:]
                    history = (*history[:-1], recent_decisions)
                characters[role] = replace(
                    progress, outcomes=outcomes, assigned_groups=progress.assigned_groups + 1,
                    last_group=group_number,
                    decision_history=history,
                    preview_visits=preview_visits,
                )
        return replace(self, _characters=tuple(characters))

    def advance_with_report(
        self, results: Mapping[str, tuple[int, int, int]],
    ) -> tuple[Self, tuple[BlockedPromotion, ...]]:
        settings = self._settings
        if settings is None:
            return self, ()

        min_eval_wr = max(0.0, settings.promotion_win_rate - 0.05)
        characters: list[_CharacterProgress] = []
        blocked: list[BlockedPromotion] = []
        for progress in self._characters:
            target = progress.target
            assert target.ascension is not None
            if target.ascension == settings.max_ascension:
                characters.append(progress)
                continue
            wins, verified, attempts = results[target.character]
            if not is_complete_evaluation_panel(wins, verified, attempts, expected_attempts=self._evaluation_size):
                if verified > 0 and wins / verified >= settings.promotion_win_rate:
                    blocked.append(BlockedPromotion(target.character, target.ascension, wins, verified, attempts))
                characters.append(progress)
                continue
            history = (*progress.eval_history, (wins, attempts))[-settings.consecutive_passes:]
            pooled_wins = sum(w for w, _ in history)
            pooled_attempts = sum(a for _, a in history)
            promote = (
                len(history) == settings.consecutive_passes
                and pooled_wins / pooled_attempts >= settings.promotion_win_rate
                and all(w / a >= min_eval_wr for w, a in history)
            )
            if promote:
                characters.append(replace(
                    progress, target=RunTarget(target.character, target.ascension + 1), eval_history=(),
                    outcomes=(*progress.outcomes, ()),
                    decision_history=(
                        (*progress.decision_history, ())
                        if settings.role_exploration_fraction is not None
                        else progress.decision_history
                    ),
                    preview_visits=0,
                ))
            else:
                characters.append(replace(progress, eval_history=history))
        return replace(self, _characters=tuple(characters)), tuple(blocked)

    def advance(self, results: Mapping[str, tuple[int, int, int]]) -> Self:
        return self.advance_with_report(results)[0]

    def progress_json(self) -> JSONObject:
        return {
            progress.target.character: {
                "ascension": progress.target.ascension,
                "evalHistory": [[wins, attempts] for wins, attempts in progress.eval_history],
            }
            for progress in self._characters
        }

    def to_json(self) -> JSONObject:
        if self._settings is None:
            return {}
        data: JSONObject = {
            "progress": self.progress_json(),
            "observations": {
                progress.target.character: {
                    str(level): [{"wins": wins, "verified": verified} for wins, verified in window]
                    for level, window in enumerate(progress.outcomes, self._initial_ascension) if window
                }
                for progress in self._characters
            },
        }
        if self._settings.role_exploration_fraction is not None:
            data["roleSampling"] = {
                progress.target.character: {
                    "assignedGroups": progress.assigned_groups,
                    "lastGroup": progress.last_group,
                    "decisionHistory": {
                        str(level): list(window)
                        for level, window in enumerate(progress.decision_history, self._initial_ascension) if window
                    },
                }
                for progress in self._characters
            }
        if self._settings.frontier_preview_fraction > 0:
            data["previewVisits"] = {
                progress.target.character: progress.preview_visits
                for progress in self._characters
            }
        return data

    @classmethod
    def from_json(cls, configuration: TrainingConfig, data: JSONObject) -> Self:
        state = cls.initial(configuration)
        settings = state._settings
        if settings is None:
            if data:
                raise ValueError("Fixed training cannot restore curriculum progress")
            return state
        progress = json_object(data.get("progress"), "curriculum.progress")
        observations = json_object(data.get("observations"), "curriculum.observations")
        if progress.keys() != set(configuration.rollout_characters) or observations.keys() != progress.keys():
            raise ValueError("Checkpoint curriculum characters differ from rolloutCharacters")
        adaptive_roles = settings.role_exploration_fraction is not None
        role_sampling = json_object(data.get("roleSampling"), "curriculum.roleSampling") if adaptive_roles else {}
        if adaptive_roles and role_sampling.keys() != progress.keys():
            raise ValueError("Checkpoint role sampling characters differ from rolloutCharacters")
        preview_visits_map: JSONObject | None = None
        if data.get("previewVisits") is not None:
            preview_visits_map = json_object(data["previewVisits"], "curriculum.previewVisits")
            if preview_visits_map.keys() != progress.keys():
                raise ValueError("Checkpoint preview visits characters differ from rolloutCharacters")
        characters: list[_CharacterProgress] = []
        for character in configuration.rollout_characters:
            fields = json_object(progress[character], f"curriculum.progress.{character}")
            ascension = integer(fields, "ascension", minimum=state._initial_ascension)
            raw_history = fields.get("evalHistory", [])
            if not isinstance(raw_history, list) or len(raw_history) > settings.consecutive_passes:
                raise ValueError(f"Invalid checkpoint curriculum progress for {character}")
            eval_history: list[tuple[int, int]] = []
            for entry in raw_history:
                if (
                    not isinstance(entry, list)
                    or len(entry) != 2
                    or type(entry[0]) is not int
                    or type(entry[1]) is not int
                    or entry[1] < 1
                    or not 0 <= entry[0] <= entry[1]
                ):
                    raise ValueError(f"Invalid checkpoint curriculum progress for {character}")
                eval_history.append((entry[0], entry[1]))
            if ascension > settings.max_ascension or (ascension == settings.max_ascension and eval_history):
                raise ValueError(f"Invalid checkpoint curriculum progress for {character}")
            by_level = json_object(observations[character], f"curriculum.observations.{character}")
            levels = [str(level) for level in range(state._initial_ascension, ascension + 1)]
            if by_level.keys() - set(levels):
                raise ValueError(f"Checkpoint curriculum observations include locked levels for {character}")
            windows: list[_OutcomeWindow] = []
            for level in levels:
                window = by_level.get(level, [])
                if not isinstance(window, list) or len(window) > _RECENT_GROUPS:
                    raise ValueError(f"Invalid checkpoint curriculum observations for {character} ascension {level}")
                groups: list[tuple[int, int]] = []
                for group in window:
                    counts = json_object(group, f"curriculum.observations.{character}.{level}")
                    verified = integer(counts, "verified", minimum=2)
                    wins = integer(counts, "wins", minimum=0)
                    if wins > verified:
                        raise ValueError(f"Checkpoint curriculum wins exceed verified runs for {character} ascension {level}")
                    groups.append((wins, verified))
                windows.append(tuple(groups))
            preview_visits = (
                integer(preview_visits_map, character, minimum=0)
                if preview_visits_map is not None
                else 0
            )
            current = _CharacterProgress(
                RunTarget(character, ascension), tuple(eval_history), tuple(windows),
                preview_visits=preview_visits if settings.frontier_preview_fraction > 0 else 0,
            )
            if adaptive_roles:
                fields = json_object(role_sampling[character], f"curriculum.roleSampling.{character}")
                current = _restore_role_sampling(current, fields, levels, _ROLE_GROUPS_PER_WINDOW)
            characters.append(current)
        if adaptive_roles:
            total = sum(progress.assigned_groups for progress in characters)
            last_groups = [progress.last_group for progress in characters if progress.assigned_groups]
            if max(last_groups, default=0) != total or len(set(last_groups)) != len(last_groups):
                raise ValueError("Invalid checkpoint role sampling group order")
        return replace(state, _characters=tuple(characters))


def _restore_role_sampling(
    progress: _CharacterProgress, fields: JSONObject, levels: list[str], window_size: int,
) -> _CharacterProgress:
    character = progress.target.character
    assigned_groups = integer(fields, "assignedGroups", minimum=0)
    last_group = integer(fields, "lastGroup", minimum=assigned_groups)
    by_level = json_object(fields.get("decisionHistory"), f"curriculum.roleSampling.{character}.decisionHistory")
    if by_level.keys() - set(levels):
        raise ValueError(f"Checkpoint curriculum decision history includes locked levels for {character}")
    windows: list[tuple[float, ...]] = []
    for level in levels:
        window = by_level.get(level, [])
        if not isinstance(window, list) or len(window) > 2 * window_size:
            raise ValueError(f"Invalid checkpoint curriculum decision history for {character} ascension {level}")
        decisions: list[float] = []
        for value in window:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid checkpoint curriculum mean decisions for {character} ascension {level}")
            decisions.append(float(value))
        windows.append(tuple(decisions))
    if (assigned_groups == 0 and last_group != 0) or sum(map(len, windows)) > assigned_groups:
        raise ValueError(f"Invalid checkpoint role sampling group counts for {character}")
    return replace(progress, assigned_groups=assigned_groups, last_group=last_group, decision_history=tuple(windows))


class PreviewQuotaTracker:
    """Decouple allocated in-flight preview quota from committed policy versions across Lag-1 pipelining."""

    __slots__ = ("_in_flight",)

    def __init__(self) -> None:
        self._in_flight: dict[int, dict[str, int]] = {}

    def plan(
        self,
        curriculum: CurriculumState,
        round_number: int,
        groups: int,
        *,
        committed_round: int,
    ) -> tuple[RunTarget, ...]:
        """Plan one round's targets while accounting for allocated but not-yet-committed rounds."""
        for finished in [r for r in self._in_flight if r <= committed_round]:
            del self._in_flight[finished]
        offsets: dict[str, int] = {}
        for pending_round, deltas in self._in_flight.items():
            if pending_round > committed_round and pending_round != round_number:
                for character, count_val in deltas.items():
                    offsets[character] = offsets.get(character, 0) + count_val
        targets, allocated = curriculum.plan_targets(
            round_number, groups, preview_offsets=offsets or None,
        )
        self._in_flight[round_number] = allocated
        return targets

    def rollback(self, round_number: int) -> None:
        """Release a planned round's in-flight preview reservation if capture fails before commit."""
        self._in_flight.pop(round_number, None)

    def clear(self) -> None:
        """Clear all in-flight reservations after a full pipeline drain (e.g. evaluation)."""
        self._in_flight.clear()
