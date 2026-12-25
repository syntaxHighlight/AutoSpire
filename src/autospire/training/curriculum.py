"""Deterministic training targets and per-character ascension progression."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import count, islice
from math import ceil, exp, isfinite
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
    n = len(needs)
    if n == 1:
        return [1.0]
    max_need = max(needs)
    exps = [exp((need - max_need) / temperature) for need in needs]
    total = sum(exps)
    shares = [value / total for value in exps]
    fixed: dict[int, float] = {}
    free = list(range(n))
    while free:
        remaining = 1.0 - sum(fixed.values())
        free_total = sum(shares[i] for i in free)
        if free_total > 0:
            scaled = {i: remaining * (shares[i] / free_total) for i in free}
        else:
            scaled = {i: remaining / len(free) for i in free}
        over = [i for i in free if scaled[i] > max_share + 1e-12]
        if over:
            for i in over:
                fixed[i] = max_share
            free = [i for i in free if i not in fixed]
            continue
        under = [i for i in free if scaled[i] < min_share - 1e-12]
        if under:
            for i in under:
                fixed[i] = min_share
            free = [i for i in free if i not in fixed]
            continue
        for i in free:
            fixed[i] = scaled[i]
        break
    return [fixed[i] for i in range(n)]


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
        return tuple(islice(self._targets(round_number, (round_number - 1) * groups), groups))

    def _targets(self, round_number: int, start: int) -> Iterator[RunTarget]:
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
        frontier_visits = [0] * role_count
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
            if preview_eligible[role] and target.ascension == frontier_target.ascension:
                fv = frontier_visits[role]
                frontier_visits[role] = fv + 1
                if int((fv + 1) * preview) > int(fv * preview):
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
        for group in groups:
            if not adaptive_roles and group.verified < 2:
                continue
            target = group.target
            role = roles[normalize_character_name(target.character)]
            progress = characters[role]
            assert target.ascension is not None
            level = target.ascension - self._initial_ascension
            assert 0 <= level <= len(progress.outcomes) and 0 <= group.wins <= group.verified
            outcomes = progress.outcomes
            if group.verified >= 2 and level < len(progress.outcomes):
                recent = (*outcomes[level], (group.wins, group.verified))[-_RECENT_GROUPS:]
                outcomes = (*outcomes[:level], recent, *outcomes[level + 1:])
            if not adaptive_roles:
                characters[role] = replace(progress, outcomes=outcomes)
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
            if verified != attempts or attempts != self._evaluation_size:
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
            current = _CharacterProgress(RunTarget(character, ascension), tuple(eval_history), tuple(windows))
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
