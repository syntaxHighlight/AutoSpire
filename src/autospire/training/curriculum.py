"""Role-balanced training targets and independent ascension gates."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil
from random import Random
from typing import Self

from autospire.config import CurriculumConfig, TrainingConfig, integer, normalize_character_name, string
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training.checkpoint import validate_evaluation_counts
from autospire.training.curriculum_metrics import CriticMoments, CurriculumObservation

_RECENT_GROUPS = 8
_PREVIEW_MIN_VERIFIED = 16
_PREVIEW_MIN_WIN_RATE = 0.35
type _Window = tuple[tuple[int, int], ...]


def _smoothed_rate(window: _Window) -> float:
    return (1 + sum(wins for wins, _ in window)) / (2 + sum(count for _, count in window))


@dataclass(frozen=True, slots=True)
class _Progress:
    character: str
    outcomes: tuple[_Window, ...]  # Indexed from A0 even when starting at a higher level.
    passes: int = 0
    critic: CriticMoments = CriticMoments()
    preview: CriticMoments = CriticMoments()
    preview_outcomes: _Window = ()

    @property
    def level(self) -> int:
        return len(self.outcomes) - 1

    def preview_enabled(self, limit: int) -> bool:
        recent = self.outcomes[-1]
        return (
            self.level < limit
            and sum(count for _, count in recent) >= _PREVIEW_MIN_VERIFIED
            and _smoothed_rate(recent) >= _PREVIEW_MIN_WIN_RATE
        )

    def weights(self) -> tuple[float, ...]:
        return tuple(4 * p * (1 - p) for p in map(_smoothed_rate, self.outcomes))

    def observe(self, group: CurriculumObservation) -> Self:
        level = group.target.ascension
        assert level is not None and 0 <= level <= self.level + 1
        if level > self.level:
            preview_history = (*self.preview_outcomes, (group.wins, group.verified))[-_RECENT_GROUPS:]
            return replace(
                self,
                preview=self.preview + group.critic,
                preview_outcomes=preview_history,
            )
        history = list(self.outcomes)
        history[level] = (*history[level], (group.wins, group.verified))[-_RECENT_GROUPS:]
        critic = self.critic + group.critic if level == self.level else self.critic
        return replace(self, outcomes=tuple(history), critic=critic)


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
            _Progress(name, ((),) * (settings.initial_ascension + 1)) for name in config.rollout_characters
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
            verified = sum(count for _, count in window)
            return _smoothed_rate(window), verified
        if ascension == len(role.outcomes):
            verified = sum(count for _, count in role.preview_outcomes)
            return _smoothed_rate(role.preview_outcomes), verified
        return None

    def targets(self, round_number: int, groups: int) -> tuple[RunTarget, ...]:
        """Use global role visits so Lag-1 planning and restart need no in-flight counter."""
        roles = self._characters
        retention = Fraction(str(self._settings.retention_fraction))
        frontier = Fraction(str(self._settings.frontier_min_fraction)) / (1 - retention)
        preview = Fraction(str(self._settings.frontier_preview_fraction))
        weights = [role.weights() for role in roles]
        enabled = [role.preview_enabled(self._settings.max_ascension) for role in roles]
        start = (round_number - 1) * groups
        targets: list[RunTarget] = []
        for index in range(start, start + groups):
            visit, slot = divmod(index, len(roles))
            role = roles[slot]
            # At A0 all slots are frontier slots. Otherwise first remove the
            # retention visits and index the guaranteed frontier share separately.
            before = visit
            if role.level:
                retained = int(visit * retention)
                if int((visit + 1) * retention) > retained:
                    targets.append(RunTarget(role.character, retained % role.level))
                    continue
                remaining = visit - retained
                before = ceil(remaining * frontier)
                if ceil((remaining + 1) * frontier) == before:
                    rng = Random((self._training_seed << 64) + index)
                    level = rng.choices(range(role.level + 1), weights=weights[slot])[0]
                    # Weighted frontier draws have no predictable visit count under Lag-1.
                    # Thin only those draws at the same expected preview rate using the
                    # per-group stream, leaving all other level draws unchanged.
                    if level == role.level and enabled[slot] and rng.random() < self._settings.frontier_preview_fraction:
                        level += 1
                    targets.append(RunTarget(role.character, level))
                    continue
            sample_next = enabled[slot] and int((before + 1) * preview) > int(before * preview)
            targets.append(RunTarget(role.character, role.level + int(sample_next)))
        return tuple(targets)

    def observe(self, observations: Sequence[CurriculumObservation]) -> Self:
        roles = {normalize_character_name(role.character): role for role in self._characters}
        for group in observations:
            if group.verified >= 2:
                name = normalize_character_name(group.target.character)
                roles[name] = roles[name].observe(group)
        return replace(self, _characters=tuple(roles.values()))

    def advance(
        self, reports: Sequence[JSONObject], *, characters: Sequence[str] | None = None,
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
            updated, row = _advance_character(role, panel, self._settings, self._evaluation_size)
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
                        [{"wins": wins, "verified": verified} for wins, verified in window] for window in role.outcomes
                    ],
                    "preview_outcomes": [
                        {"wins": wins, "verified": verified} for wins, verified in role.preview_outcomes
                    ],
                    "critic": role.critic.to_json(),
                    "preview": role.preview.to_json(),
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
    role: _Progress, report: JSONObject | None, settings: CurriculumConfig, evaluation_size: int,
) -> tuple[_Progress, JSONObject]:
    reasons: list[JSONValue] = []
    wins, verified, attempts = (0, 0, 0) if report is None else validate_evaluation_counts(report)
    complete = verified == attempts == evaluation_size
    win_rate = wins / verified if complete else None
    if role.level == settings.max_ascension:
        reasons.append("max_ascension")
    if not complete:
        reasons.append("incomplete_evaluation")
    elif report is not None and report.get("greedy") is not True:
        reasons.append("non_greedy")
    elif win_rate is not None and win_rate < settings.promotion_win_rate:
        reasons.append("win_rate")

    critic = role.critic
    ev, bss = critic.ev, critic.bss
    forced_by_win_rate = (
        role.level < settings.max_ascension
        and complete
        and report is not None
        and report.get("greedy") is True
        and win_rate is not None
        and win_rate >= settings.force_promotion_win_rate
    )
    if not forced_by_win_rate:
        if critic.runs == 0:
            reasons.append("missing_critic")
        elif ev is None or bss is None:
            reasons.append("single_class")
        else:
            if ev < settings.min_critic_ev:
                reasons.append("critic_ev")
            if bss <= 0:
                reasons.append("critic_bss")

    passes = (
        0 if reasons
        else (settings.consecutive_passes if forced_by_win_rate else role.passes + 1)
    )
    promoted = passes >= settings.consecutive_passes
    next_role = _Progress(
        role.character,
        (*role.outcomes, ()) if promoted else role.outcomes,
        0 if promoted else passes,
        preview_outcomes=() if promoted else role.preview_outcomes,
    )
    return next_role, {
        "character": role.character, "ascension": role.level, "next_ascension": next_role.level,
        "wins": wins, "verified_terminal_runs": verified, "attempts": attempts, "win_rate": win_rate,
        "critic_runs": critic.runs, "critic_ev": ev, "critic_bss": bss,
        "preview_runs": role.preview.runs, "preview_ev": role.preview.ev, "preview_bss": role.preview.bss,
        "forced_by_win_rate": forced_by_win_rate,
        "passed": not reasons, "consecutive_passes": passes, "promoted": promoted, "reasons": reasons,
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
        "critic_runs": first["critic_runs"],
        "critic_ev": first["critic_ev"],
        "critic_bss": first["critic_bss"],
        "preview_runs": first["preview_runs"],
        "preview_ev": first["preview_ev"],
        "preview_bss": first["preview_bss"],
        "forced_by_win_rate": True,
        "passed": True,
        "consecutive_passes": first["consecutive_passes"],
        "promoted": True,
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
        verified = integer(counts, "verified", minimum=2)
        if wins > verified:
            raise ValueError(f"Checkpoint curriculum wins exceed verified runs for {name}")
        groups.append((wins, verified))
    return tuple(groups)


def _restore_character(name: str, data: JSONObject, settings: CurriculumConfig) -> _Progress:
    level = integer(data, "ascension", minimum=settings.initial_ascension)
    passes = integer(data, "passes", minimum=0)
    if (
        level > settings.max_ascension or passes >= settings.consecutive_passes
        or (level == settings.max_ascension and passes)
    ):
        raise ValueError(f"Invalid checkpoint curriculum progress for {name}")
    windows = data.get("outcomes")
    if not isinstance(windows, list) or len(windows) != level + 1:
        raise ValueError(f"Expected checkpoint curriculum outcomes from A0 through A{level} for {name}")
    outcomes = [_parse_outcome_window(window, name) for window in windows]
    raw_preview_outcomes = data.get("preview_outcomes")
    preview_outcomes = (
        _parse_outcome_window(raw_preview_outcomes, name)
        if raw_preview_outcomes is not None
        else ()
    )
    return _Progress(
        name, tuple(outcomes), passes,
        CriticMoments.from_json(json_object(data.get("critic"), "curriculum.critic")),
        CriticMoments.from_json(json_object(data.get("preview"), "curriculum.preview")),
        preview_outcomes,
    )
