"""Smooth adjacent-ascension curriculum with promotion cooldown and collapse backoff."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Self

from autospire.config import (
    CurriculumConfig,
    TrainingConfig,
    integer,
    normalize_character_name,
    string,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training.checkpoint import evaluation_budget_exhausted, validate_evaluation_counts
from autospire.training.rloo_math import CurriculumObservation

_RECENT_GROUPS = 64
type _Window = tuple[tuple[int, int], ...]

_COOLDOWN_QUOTAS: tuple[Fraction, Fraction, Fraction, Fraction] = (
    Fraction(45, 100), Fraction(40, 100), Fraction(5, 100), Fraction(10, 100),
)
_BACKOFF_QUOTAS: tuple[Fraction, Fraction, Fraction, Fraction] = (
    Fraction(35, 100), Fraction(55, 100), Fraction(0, 100), Fraction(10, 100),
)


def _smoothed_rate(window: _Window) -> float:
    return (1 + sum(wins for wins, _ in window)) / (2 + sum(count for _, count in window))


def _window_stats(window: _Window) -> tuple[int, int]:
    return sum(wins for wins, _ in window), sum(count for _, count in window)


@dataclass(frozen=True, slots=True)
class _Progress:
    character: str
    outcomes: tuple[_Window, ...]  # Indexed from A0 through current frontier level.
    passes: int = 0
    preview_outcomes: _Window = ()
    promoted_round: int | None = None
    peak_eval_win_rate: float | None = None
    in_backoff: bool = False
    eval_backoff: bool = False

    @property
    def level(self) -> int:
        return len(self.outcomes) - 1

    @property
    def any_backoff(self) -> bool:
        return self.in_backoff or self.eval_backoff

    def in_cooldown(self, round_number: int, settings: CurriculumConfig) -> bool:
        return (
            self.level > 0
            and self.promoted_round is not None
            and settings.cooldown_rounds > 0
            and 0 < round_number - self.promoted_round <= settings.cooldown_rounds
        )

    def quotas(self, round_number: int, settings: CurriculumConfig) -> tuple[Fraction, Fraction, Fraction, Fraction]:
        """Return (frontier, previous, preview, retention) rational fractions summing to 1."""
        if self.level > 0 and self.any_backoff:
            w_front, w_prev, w_prevw, w_ret = _BACKOFF_QUOTAS
        elif self.in_cooldown(round_number, settings):
            w_front, w_prev, w_prevw, w_ret = _COOLDOWN_QUOTAS
        else:
            w_front = Fraction(str(settings.frontier_fraction))
            w_prev = Fraction(str(settings.previous_fraction))
            w_prevw = Fraction(str(settings.preview_fraction))
            w_ret = Fraction(str(settings.retention_fraction))

        # Collapse unavailable edge buckets cleanly into frontier.
        if self.level >= settings.max_ascension:
            w_front += w_prevw
            w_prevw = Fraction(0)
        if self.level == 0:
            w_front += w_prev + w_ret
            w_prev = Fraction(0)
            w_ret = Fraction(0)
        return w_front, w_prev, w_prevw, w_ret

    def observe(self, group: CurriculumObservation, settings: CurriculumConfig) -> Self:
        level = group.ascension
        assert 0 <= level <= self.level + 1
        if level > self.level:
            preview_history = (*self.preview_outcomes, (group.wins, group.verified))[-_RECENT_GROUPS:]
            return replace(self, preview_outcomes=preview_history)
        history = list(self.outcomes)
        history[level] = (*history[level], (group.wins, group.verified))[-_RECENT_GROUPS:]
        in_backoff = self.in_backoff
        if level == self.level and self.level > 0:
            wins, verified = _window_stats(history[level])
            if verified >= settings.backoff_min_verified:
                rate = wins / verified
                if not in_backoff and rate < settings.backoff_win_rate:
                    in_backoff = True
                elif in_backoff and rate >= settings.backoff_recovery_win_rate:
                    in_backoff = False
        return replace(self, outcomes=tuple(history), in_backoff=in_backoff)


def _select_visit_ascension(
    role: _Progress, visit: int, round_number: int, settings: CurriculumConfig,
) -> int:
    """Stateless, exact hierarchical Bresenham allocation over (retention, previous, preview, frontier)."""
    _, w_prev, w_prevw, w_ret = role.quotas(round_number, settings)
    level = role.level

    # 1. Retention bucket (strictly below previous when level >= 2, else A0).
    if w_ret > 0:
        ret_idx = int(visit * w_ret)
        if int((visit + 1) * w_ret) > ret_idx:
            pool_size = max(1, level - 1)
            return ret_idx % pool_size
        v1 = visit - ret_idx
        m1 = 1 - w_ret
    else:
        v1 = visit
        m1 = Fraction(1)

    # 2. Previous bucket (f - 1).
    if w_prev > 0 and m1 > 0:
        p_prev = w_prev / m1
        prev_idx = int(v1 * p_prev)
        if int((v1 + 1) * p_prev) > prev_idx:
            return level - 1
        v2 = v1 - prev_idx
        m2 = m1 - w_prev
    else:
        v2 = v1
        m2 = m1

    # 3. Preview bucket (f + 1).
    if w_prevw > 0 and m2 > 0:
        p_prevw = w_prevw / m2
        prevw_idx = int(v2 * p_prevw)
        if int((v2 + 1) * p_prevw) > prevw_idx:
            return level + 1

    # 4. Frontier bucket (f).
    return level


@dataclass(frozen=True, slots=True)
class CurriculumState:
    _settings: CurriculumConfig
    _evaluation_size: int
    _training_seed: int
    _characters: tuple[_Progress, ...]

    @classmethod
    def initial(cls, config: TrainingConfig) -> Self:
        settings = config.curriculum
        assert settings is not None and config.evaluation is not None
        characters = tuple(
            _Progress(name, ((),) * (settings.initial_ascension + 1))
            for name in config.rollout_characters
        )
        return cls(settings, len(config.evaluation.seeds), config.training_seed, characters)

    def evaluation_targets(self) -> tuple[RunTarget, ...]:
        return tuple(RunTarget(role.character, role.level) for role in self._characters)

    def recent_win_rate(self, character: str, ascension: int) -> tuple[float, int] | None:
        """Return (Laplace-smoothed win rate, verified run count) for a (character, ascension) pair."""
        norm = normalize_character_name(character)
        role = next((r for r in self._characters if normalize_character_name(r.character) == norm), None)
        if role is None or ascension < 0:
            return None
        if ascension < len(role.outcomes):
            window = role.outcomes[ascension]
            _, verified = _window_stats(window)
            return _smoothed_rate(window), verified
        if ascension == len(role.outcomes):
            _, verified = _window_stats(role.preview_outcomes)
            return _smoothed_rate(role.preview_outcomes), verified
        return None

    def targets_slice(self, start_index: int, count: int, round_number: int) -> tuple[RunTarget, ...]:
        """Assign deterministic role-balanced targets for an arbitrary `[start_index, start_index + count)` slice."""
        roles = self._characters
        targets: list[RunTarget] = []
        for index in range(start_index, start_index + count):
            visit, slot = divmod(index, len(roles))
            role = roles[slot]
            level = _select_visit_ascension(role, visit, round_number, self._settings)
            targets.append(RunTarget(role.character, level))
        return tuple(targets)

    def targets(self, round_number: int, groups: int) -> tuple[RunTarget, ...]:
        """Assign deterministic role-balanced targets with exact ascension quotas."""
        start = (round_number - 1) * groups
        return self.targets_slice(start, groups, round_number)

    def observe(self, observations: Sequence[CurriculumObservation]) -> Self:
        roles = {normalize_character_name(role.character): role for role in self._characters}
        for group in observations:
            if group.verified >= 1:
                name = normalize_character_name(group.character)
                roles[name] = roles[name].observe(group, self._settings)
        return replace(self, _characters=tuple(roles.values()))

    def advance(
        self,
        reports: Sequence[JSONObject],
        *,
        characters: Sequence[str] | None = None,
        round_index: int | None = None,
    ) -> tuple[Self, list[JSONObject]]:
        """Close one evaluation period (or cascade pass for a character subset)."""
        panels = {
            (normalize_character_name(string(report, "character")), report["target_ascension"]): report
            for report in reports
        }
        active = (
            None if characters is None
            else {normalize_character_name(name) for name in characters}
        )
        roles: list[_Progress] = []
        decisions: list[JSONObject] = []
        for role in self._characters:
            norm = normalize_character_name(role.character)
            if active is not None and norm not in active:
                roles.append(role)
                continue
            panel = panels.get((norm, role.level))
            updated, row = _advance_character(
                role, panel, self._settings, self._evaluation_size, round_index=round_index,
            )
            roles.append(updated)
            decisions.append(row)
        return replace(self, _characters=tuple(roles)), decisions

    def to_json(self) -> JSONObject:
        return {
            "progress": {
                role.character: {
                    "ascension": role.level,
                    "passes": role.passes,
                    "outcomes": [
                        [{"wins": wins, "verified": verified} for wins, verified in window]
                        for window in role.outcomes
                    ],
                    "preview_outcomes": [
                        {"wins": wins, "verified": verified} for wins, verified in role.preview_outcomes
                    ],
                    "promoted_round": role.promoted_round,
                    "peak_eval_win_rate": role.peak_eval_win_rate,
                    "in_backoff": role.in_backoff,
                    "eval_backoff": role.eval_backoff,
                }
                for role in self._characters
            }
        }

    @classmethod
    def from_json(cls, config: TrainingConfig, data: JSONObject) -> Self:
        state = cls.initial(config)
        progress = json_object(data.get("progress"), "curriculum.progress")
        if progress.keys() != set(config.rollout_characters):
            raise ValueError("Checkpoint curriculum characters differ from rolloutCharacters")
        roles = tuple(
            _restore_character(name, json_object(progress[name], name), state._settings)
            for name in config.rollout_characters
        )
        return replace(state, _characters=roles)


def _advance_character(
    role: _Progress,
    report: JSONObject | None,
    settings: CurriculumConfig,
    evaluation_size: int,
    *,
    round_index: int | None = None,
) -> tuple[_Progress, JSONObject]:
    reasons: list[JSONValue] = []
    wins, verified, attempts = (0, 0, 0) if report is None else validate_evaluation_counts(report)
    budget = 0 if report is None else evaluation_budget_exhausted(report)
    complete = (verified + budget) == attempts == evaluation_size
    win_rate = wins / attempts if complete else None
    if role.level == settings.max_ascension:
        reasons.append("max_ascension")
    if not complete:
        reasons.append("incomplete_evaluation")
    elif report is not None and report.get("greedy") is not True:
        reasons.append("non_greedy")
    elif win_rate is not None and win_rate < settings.promotion_win_rate:
        reasons.append("win_rate")

    forced_by_win_rate = (
        role.level < settings.max_ascension
        and complete
        and report is not None
        and report.get("greedy") is True
        and win_rate is not None
        and win_rate >= settings.force_promotion_win_rate
    )
    passes = (
        0 if reasons
        else (settings.consecutive_passes if forced_by_win_rate else role.passes + 1)
    )
    promoted = passes >= settings.consecutive_passes

    if promoted:
        next_role = _Progress(
            role.character,
            (*role.outcomes, ()),
            passes=0,
            preview_outcomes=(),
            promoted_round=round_index,
            peak_eval_win_rate=None,
            in_backoff=False,
            eval_backoff=False,
        )
    else:
        peak = role.peak_eval_win_rate
        in_backoff = role.in_backoff
        eval_backoff = role.eval_backoff
        if complete and win_rate is not None and report is not None and report.get("greedy") is True:
            peak = win_rate if peak is None else max(peak, win_rate)
            if role.level > 0:
                if peak - win_rate > settings.backoff_eval_drop:
                    eval_backoff = True
                elif eval_backoff and win_rate >= settings.backoff_recovery_win_rate:
                    eval_backoff = False
                if in_backoff and win_rate >= settings.backoff_recovery_win_rate and peak - win_rate <= settings.backoff_eval_drop:
                    in_backoff = False
        next_role = replace(
            role,
            passes=passes,
            peak_eval_win_rate=peak,
            in_backoff=in_backoff,
            eval_backoff=eval_backoff,
        )

    return next_role, {
        "character": role.character,
        "ascension": role.level,
        "next_ascension": next_role.level,
        "wins": wins,
        "verified_terminal_runs": verified,
        "attempts": attempts,
        "win_rate": win_rate,
        "forced_by_win_rate": forced_by_win_rate,
        "passed": not reasons,
        "consecutive_passes": passes,
        "promoted": promoted,
        "in_backoff": next_role.any_backoff,
        "peak_eval_win_rate": next_role.peak_eval_win_rate,
        "promoted_round": next_role.promoted_round,
        "reasons": reasons,
    }


def merge_cascade_decision(steps: Sequence[JSONObject]) -> JSONObject:
    """Collapse per-level cascade evaluations for one character into a single round decision."""
    assert steps
    if len(steps) == 1:
        return dict(steps[0])
    first, last = steps[0], steps[-1]
    cascade: list[JSONValue] = []
    for step in steps:
        raw_reasons = step.get("reasons")
        cascade.append({
            "ascension": step["ascension"],
            "next_ascension": step["next_ascension"],
            "wins": step["wins"],
            "verified_terminal_runs": step["verified_terminal_runs"],
            "attempts": step["attempts"],
            "win_rate": step["win_rate"],
            "promoted": step["promoted"],
            "forced_by_win_rate": step["forced_by_win_rate"],
            "reasons": list(raw_reasons) if isinstance(raw_reasons, list) else [],
        })
    raw_last_reasons = last.get("reasons")
    terminal_reasons: list[JSONValue] = list(raw_last_reasons) if isinstance(raw_last_reasons, list) else []
    return {
        "character": first["character"],
        "ascension": first["ascension"],
        "source_ascension": first["ascension"],
        "landing_ascension": last["next_ascension"],
        "next_ascension": last["next_ascension"],
        "wins": last["wins"],
        "verified_terminal_runs": last["verified_terminal_runs"],
        "attempts": last["attempts"],
        "win_rate": last["win_rate"],
        "forced_by_win_rate": True,
        "passed": True,
        "consecutive_passes": first["consecutive_passes"],
        "promoted": True,
        "in_backoff": last["in_backoff"],
        "peak_eval_win_rate": last["peak_eval_win_rate"],
        "promoted_round": last["promoted_round"],
        "reasons": terminal_reasons,
        "cascade": cascade,
    }


def _parse_outcome_window(raw_window: JSONValue, name: str) -> _Window:
    if not isinstance(raw_window, list) or len(raw_window) > _RECENT_GROUPS:
        raise ValueError(f"Invalid checkpoint curriculum history for {name}")
    groups: list[tuple[int, int]] = []
    for raw in raw_window:
        counts = json_object(raw, "curriculum group")
        wins = integer(counts, "wins", minimum=0)
        verified = integer(counts, "verified", minimum=1)
        if wins > verified:
            raise ValueError(f"Checkpoint curriculum wins exceed verified runs for {name}")
        groups.append((wins, verified))
    return tuple(groups)


def _restore_character(name: str, data: JSONObject, settings: CurriculumConfig) -> _Progress:
    level = integer(data, "ascension", minimum=settings.initial_ascension)
    passes = integer(data, "passes", minimum=0)
    if (
        level > settings.max_ascension
        or passes >= settings.consecutive_passes
        or (level == settings.max_ascension and passes)
    ):
        raise ValueError(f"Invalid checkpoint curriculum progress for {name}")
    windows = data.get("outcomes")
    if not isinstance(windows, list) or len(windows) != level + 1:
        raise ValueError(f"Expected checkpoint curriculum outcomes from A0 through A{level} for {name}")
    outcomes = [_parse_outcome_window(window, name) for window in windows]
    raw_preview = data.get("preview_outcomes")
    preview_outcomes = _parse_outcome_window(raw_preview, name) if raw_preview is not None else ()
    raw_promoted_round = data.get("promoted_round")
    if raw_promoted_round is not None and (type(raw_promoted_round) is not int or raw_promoted_round < 0):
        raise ValueError(f"Invalid checkpoint curriculum promoted_round for {name}")
    raw_peak = data.get("peak_eval_win_rate")
    if raw_peak is not None and (isinstance(raw_peak, bool) or not isinstance(raw_peak, (int, float)) or not 0.0 <= raw_peak <= 1.0):
        raise ValueError(f"Invalid checkpoint curriculum peak_eval_win_rate for {name}")
    raw_backoff = data.get("in_backoff", False)
    if type(raw_backoff) is not bool:
        raise ValueError(f"Invalid checkpoint curriculum in_backoff for {name}")
    raw_eval_backoff = data.get("eval_backoff", False)
    if type(raw_eval_backoff) is not bool:
        raise ValueError(f"Invalid checkpoint curriculum eval_backoff for {name}")
    return _Progress(
        name,
        tuple(outcomes),
        passes=passes,
        preview_outcomes=preview_outcomes,
        promoted_round=raw_promoted_round,
        peak_eval_win_rate=None if raw_peak is None else float(raw_peak),
        in_backoff=raw_backoff,
        eval_backoff=raw_eval_backoff,
    )
