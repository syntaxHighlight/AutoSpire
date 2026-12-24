"""Deterministic training targets and per-character ascension progression."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import count, islice
from math import ceil, isfinite
from random import Random
from statistics import fmean
from typing import Self

from autospire.config import (
    CurriculumConfig,
    RoleSamplingConfig,
    TrainingConfig,
    integer,
    normalize_character_name,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, json_object

_RECENT_GROUPS = 8
type _OutcomeWindow = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CurriculumObservation:
    target: RunTarget
    wins: int
    verified: int
    mean_decisions: float | None = None


@dataclass(frozen=True, slots=True)
class _CharacterProgress:
    target: RunTarget
    consecutive_passes: int = 0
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

    def frontier_mean_decisions(self) -> float | None:
        recent = self.decision_history[-1]
        return fmean(recent) if recent else None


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
        weights = tuple(progress.sampling_weights() for progress in self._characters)
        sampling = self._settings.role_sampling
        if sampling is None:
            assignments = (
                (index, index // role_count, index % role_count)
                for index in count(start)
            )
        else:
            assignments = self._adaptive_assignments(sampling, round_number)
        for index, visit, role in assignments:
            target = self._characters[role].target
            assert target.ascension is not None
            earlier_levels = target.ascension - self._initial_ascension
            if earlier_levels:
                retained = int(visit * retention)
                if int((visit + 1) * retention) > retained:
                    target = RunTarget(target.character, self._initial_ascension + retained % earlier_levels)
                else:
                    # Rounding up the frontier count keeps its minimum while old slots round down.
                    available = visit - retained
                    if ceil((available + 1) * frontier_share) == ceil(available * frontier_share):
                        rng = Random((self._training_seed << 64) + index)
                        level = rng.choices(range(earlier_levels + 1), weights=weights[role])[0]
                        target = RunTarget(target.character, self._initial_ascension + level)
            yield target

    def _adaptive_assignments(
        self, sampling: RoleSamplingConfig, round_number: int,
    ) -> Iterator[tuple[int, int, int]]:
        roles = range(len(self._characters))
        n_roles = len(roles)
        needs = [max(0.05, 1.0 - progress.frontier_win_rate()) for progress in self._characters]
        decs = [progress.frontier_mean_decisions() for progress in self._characters]
        known_decs = [d for d in decs if d is not None and d > 0]
        ref_dec = fmean(known_decs) if known_decs else 1.0
        cost_ratios = [
            min(max((d / ref_dec) if (d is not None and d > 0) else 1.0, 0.5), 2.0)
            for d in decs
        ]
        raw = [need / cost for need, cost in zip(needs, cost_ratios, strict=True)]
        total_raw = sum(raw)
        # Floor protection: guarantee every character retains at least 50% of uniform share.
        min_share = 0.5 / n_roles
        progress_weights = [
            min_share + (1.0 - n_roles * min_share) * (score / total_raw)
            for score in raw
        ]
        visits = [progress.assigned_groups for progress in self._characters]
        last_groups = [progress.last_group for progress in self._characters]
        start = sum(visits)
        rng = Random(f"curriculum-role:{self._training_seed}:{round_number}")
        exploration = sampling.exploration_fraction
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
        sampling = settings.role_sampling
        for group in groups:
            if sampling is None and group.verified < 2:
                continue
            target = group.target
            role = roles[normalize_character_name(target.character)]
            progress = characters[role]
            assert target.ascension is not None
            level = target.ascension - self._initial_ascension
            assert 0 <= level < len(progress.outcomes) and 0 <= group.wins <= group.verified
            outcomes = progress.outcomes
            if group.verified >= 2:
                recent = (*outcomes[level], (group.wins, group.verified))[-_RECENT_GROUPS:]
                outcomes = (*outcomes[:level], recent, *outcomes[level + 1:])
            if sampling is None:
                characters[role] = replace(progress, outcomes=outcomes)
            else:
                group_number += 1
                history = progress.decision_history
                if (
                    group.verified >= 2 and group.mean_decisions is not None and group.mean_decisions > 0
                    and target.ascension == progress.target.ascension
                ):
                    recent_decisions = (*history[-1], group.mean_decisions)[-2 * sampling.groups_per_window:]
                    history = (*history[:-1], recent_decisions)
                characters[role] = replace(
                    progress, outcomes=outcomes, assigned_groups=progress.assigned_groups + 1,
                    last_group=group_number,
                    decision_history=history,
                )
        return replace(self, _characters=tuple(characters))

    def advance(self, results: Mapping[str, tuple[int, int, int]]) -> Self:
        settings = self._settings
        if settings is None:
            return self

        characters: list[_CharacterProgress] = []
        for progress in self._characters:
            target = progress.target
            assert target.ascension is not None
            if target.ascension == settings.max_ascension:
                characters.append(progress)
                continue
            wins, verified, attempts = results[target.character]
            passed = verified == attempts == self._evaluation_size and wins / attempts >= settings.promotion_win_rate
            consecutive = progress.consecutive_passes + 1 if passed else 0
            if consecutive == settings.consecutive_passes:
                characters.append(replace(
                    progress, target=RunTarget(target.character, target.ascension + 1), consecutive_passes=0,
                    outcomes=(*progress.outcomes, ()),
                    decision_history=(*progress.decision_history, ()) if settings.role_sampling else progress.decision_history,
                ))
            else:
                characters.append(replace(progress, consecutive_passes=consecutive))
        return replace(self, _characters=tuple(characters))

    def progress_json(self) -> JSONObject:
        return {
            progress.target.character: {
                "ascension": progress.target.ascension, "consecutivePasses": progress.consecutive_passes,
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
        if self._settings.role_sampling is not None:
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
        sampling = settings.role_sampling
        role_sampling = json_object(data.get("roleSampling"), "curriculum.roleSampling") if sampling else {}
        if sampling is not None and role_sampling.keys() != progress.keys():
            raise ValueError("Checkpoint role sampling characters differ from rolloutCharacters")
        characters: list[_CharacterProgress] = []
        for character in configuration.rollout_characters:
            fields = json_object(progress[character], f"curriculum.progress.{character}")
            ascension = integer(fields, "ascension", minimum=state._initial_ascension)
            consecutive = integer(fields, "consecutivePasses", minimum=0)
            if ascension > settings.max_ascension or consecutive >= settings.consecutive_passes or (
                ascension == settings.max_ascension and consecutive
            ):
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
            current = _CharacterProgress(RunTarget(character, ascension), consecutive, tuple(windows))
            if sampling is not None:
                fields = json_object(role_sampling[character], f"curriculum.roleSampling.{character}")
                current = _restore_role_sampling(current, fields, levels, sampling.groups_per_window)
            characters.append(current)
        if sampling is not None:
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
