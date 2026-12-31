"""Smooth adjacent-ascension curriculum with promotion cooldown, style UCB, and plateau escape."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import log, sqrt
from typing import Literal, Self

from autospire.config import (
    CurriculumConfig,
    ExplorationConfig,
    PlateauConfig,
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
type PlateauPhase = Literal["normal", "explore_burst", "recover"]
_VALID_PLATEAU_PHASES = frozenset(("normal", "explore_burst", "recover"))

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
    style_outcomes: tuple[_Window, ...] = ()
    dead_option_ema: float | None = None
    plateau_state: PlateauPhase = "normal"
    plateau_state_round: int = 0
    plateau_cooldown_until: int = 0
    plateau_best_eval: float | None = None
    plateau_stagnant_evals: int = 0
    plateau_bursts_at_level: int = 0

    @property
    def level(self) -> int:
        return len(self.outcomes) - 1

    @property
    def any_backoff(self) -> bool:
        return self.in_backoff or self.eval_backoff

    def in_burst(self, round_number: int, plateau: PlateauConfig) -> bool:
        return (
            plateau.enabled
            and self.plateau_state == "explore_burst"
            and round_number <= self.plateau_state_round + plateau.burst_rounds
        )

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

    def observe(
        self,
        group: CurriculumObservation,
        settings: CurriculumConfig,
        exploration: ExplorationConfig,
    ) -> Self:
        level = group.ascension
        assert 0 <= level <= self.level + 1
        style_outcomes = self.style_outcomes
        num_styles = len(exploration.temperatures)
        if num_styles > 1 and 0 <= group.exploration_style < num_styles:
            styles_list = list(style_outcomes)
            if len(styles_list) < num_styles:
                styles_list.extend(((),) * (num_styles - len(styles_list)))
            sid = group.exploration_style
            styles_list[sid] = (*styles_list[sid], (group.wins, group.verified))[-exploration.window_size:]
            style_outcomes = tuple(styles_list)

        if level > self.level:
            preview_history = (*self.preview_outcomes, (group.wins, group.verified))[-_RECENT_GROUPS:]
            return replace(self, preview_outcomes=preview_history, style_outcomes=style_outcomes)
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
        return replace(self, outcomes=tuple(history), in_backoff=in_backoff, style_outcomes=style_outcomes)

    def advance_plateau_clock(
        self,
        round_index: int,
        plateau: PlateauConfig,
        *,
        dead_option: float | None = None,
    ) -> Self:
        dead_ema = self.dead_option_ema
        if dead_option is not None:
            dead_ema = dead_option if dead_ema is None else (0.9 * dead_ema + 0.1 * dead_option)
        state = self.plateau_state
        state_round = self.plateau_state_round
        cooldown_until = self.plateau_cooldown_until
        if plateau.enabled:
            if state == "explore_burst" and round_index >= state_round + plateau.burst_rounds:
                state = "recover"
                state_round = round_index
            elif state == "recover" and round_index >= state_round + plateau.recover_rounds:
                state = "normal"
                state_round = round_index
                cooldown_until = round_index + plateau.cooldown_rounds
        return replace(
            self,
            dead_option_ema=dead_ema,
            plateau_state=state,
            plateau_state_round=state_round,
            plateau_cooldown_until=cooldown_until,
        )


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


def _select_exploration_style(
    role: _Progress,
    visit: int,
    round_number: int,
    exploration: ExplorationConfig,
    plateau: PlateauConfig,
    pending_counts: list[int],
) -> int:
    """Allocate neutral (0) vs UCB exploration styles (1..K-1) with Batch-UCB virtual visits."""
    num_styles = len(exploration.temperatures)
    if num_styles <= 1:
        return 0
    frac = (
        exploration.burst_explore_fraction
        if role.in_burst(round_number, plateau)
        else exploration.explore_fraction
    )
    if frac <= 0.0:
        return 0
    f = Fraction(str(frac))
    exp_idx = int(visit * f)
    if int((visit + 1) * f) <= exp_idx:
        return 0

    # Batch-UCB over exploration styles 1..num_styles-1.
    wins_list = [0] * num_styles
    counts_list = [0] * num_styles
    for sid in range(1, num_styles):
        if sid < len(role.style_outcomes):
            w, n = _window_stats(role.style_outcomes[sid])
            wins_list[sid] = w
            counts_list[sid] = n
    total_n = sum(counts_list[1:]) + sum(pending_counts[1:])
    log_term = log(2.0 + total_n)
    best_style = 1
    best_score = -1.0
    for offset in range(num_styles - 1):
        sid = 1 + ((exp_idx + offset) % (num_styles - 1))
        eff_n = counts_list[sid] + pending_counts[sid]
        mean = (1.0 + wins_list[sid]) / (2.0 + counts_list[sid])
        bonus = exploration.ucb_c * sqrt(log_term / (1.0 + eff_n))
        score = mean + bonus
        if score > best_score:
            best_score = score
            best_style = sid
    pending_counts[best_style] += 1
    return best_style


@dataclass(frozen=True, slots=True)
class CurriculumState:
    _settings: CurriculumConfig
    _evaluation_size: int
    _training_seed: int
    _characters: tuple[_Progress, ...]
    _exploration: ExplorationConfig = ExplorationConfig()
    _plateau: PlateauConfig = PlateauConfig()

    @classmethod
    def initial(cls, config: TrainingConfig) -> Self:
        settings = config.curriculum
        assert settings is not None and config.evaluation is not None
        num_styles = len(config.exploration.temperatures)
        empty_styles = ((),) * num_styles if num_styles > 1 else ()
        characters = tuple(
            _Progress(name, ((),) * (settings.initial_ascension + 1), style_outcomes=empty_styles)
            for name in config.rollout_characters
        )
        return cls(
            settings,
            len(config.evaluation.seeds),
            config.training_seed,
            characters,
            config.exploration,
            config.plateau,
        )

    def evaluation_targets(self) -> tuple[RunTarget, ...]:
        return tuple(RunTarget(role.character, role.level) for role in self._characters)

    def burst_characters(self, round_number: int) -> frozenset[str]:
        """Characters currently inside a plateau EXPLORE_BURST window."""
        if not self._plateau.enabled:
            return frozenset()
        return frozenset(
            role.character for role in self._characters if role.in_burst(round_number, self._plateau)
        )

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

    def targets(self, round_number: int, groups: int) -> tuple[RunTarget, ...]:
        """Assign deterministic role-balanced targets with ascension quotas and UCB exploration styles."""
        roles = self._characters
        start = (round_number - 1) * groups
        num_styles = len(self._exploration.temperatures)
        pending_by_slot = [[0] * num_styles for _ in roles]
        targets: list[RunTarget] = []
        for index in range(start, start + groups):
            visit, slot = divmod(index, len(roles))
            role = roles[slot]
            level = _select_visit_ascension(role, visit, round_number, self._settings)
            style = _select_exploration_style(
                role, visit, round_number, self._exploration, self._plateau, pending_by_slot[slot],
            )
            targets.append(RunTarget(role.character, level, exploration_style=style))
        return tuple(targets)

    def observe(
        self,
        observations: Sequence[CurriculumObservation],
        *,
        round_index: int | None = None,
        dead_option_by_character: Mapping[str, float] | None = None,
    ) -> Self:
        roles = {normalize_character_name(role.character): role for role in self._characters}
        for group in observations:
            if group.verified >= 1:
                name = normalize_character_name(group.character)
                roles[name] = roles[name].observe(group, self._settings, self._exploration)
        if round_index is not None or dead_option_by_character:
            dead_norm = (
                {normalize_character_name(k): float(v) for k, v in dead_option_by_character.items()}
                if dead_option_by_character else {}
            )
            for norm, role in list(roles.items()):
                roles[norm] = role.advance_plateau_clock(
                    0 if round_index is None else round_index,
                    self._plateau,
                    dead_option=dead_norm.get(norm),
                )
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
                role, panel, self._settings, self._plateau, self._evaluation_size, round_index=round_index,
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
                    "style_outcomes": [
                        [{"wins": wins, "verified": verified} for wins, verified in window]
                        for window in role.style_outcomes
                    ],
                    "dead_option_ema": role.dead_option_ema,
                    "plateau_state": role.plateau_state,
                    "plateau_state_round": role.plateau_state_round,
                    "plateau_cooldown_until": role.plateau_cooldown_until,
                    "plateau_best_eval": role.plateau_best_eval,
                    "plateau_stagnant_evals": role.plateau_stagnant_evals,
                    "plateau_bursts_at_level": role.plateau_bursts_at_level,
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
            _restore_character(
                name, json_object(progress[name], name), state._settings, state._exploration,
            )
            for name in config.rollout_characters
        )
        return replace(state, _characters=roles)


def _advance_character(
    role: _Progress,
    report: JSONObject | None,
    settings: CurriculumConfig,
    plateau: PlateauConfig,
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
    plateau_adapter_reset = False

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
            style_outcomes=role.style_outcomes,
            dead_option_ema=role.dead_option_ema,
            plateau_state="normal",
            plateau_state_round=0 if round_index is None else round_index,
            plateau_cooldown_until=0,
            plateau_best_eval=None,
            plateau_stagnant_evals=0,
            plateau_bursts_at_level=0,
        )
    else:
        peak = role.peak_eval_win_rate
        in_backoff = role.in_backoff
        eval_backoff = role.eval_backoff
        p_state: PlateauPhase = role.plateau_state
        p_round = role.plateau_state_round
        p_cooldown = role.plateau_cooldown_until
        p_best = role.plateau_best_eval
        p_stagnant = role.plateau_stagnant_evals
        p_bursts = role.plateau_bursts_at_level
        cur_round = 0 if round_index is None else round_index

        if complete and win_rate is not None and report is not None and report.get("greedy") is True:
            peak = win_rate if peak is None else max(peak, win_rate)
            if role.level > 0:
                if peak - win_rate > settings.backoff_eval_drop:
                    eval_backoff = True
                elif eval_backoff and win_rate >= settings.backoff_recovery_win_rate:
                    eval_backoff = False
                if in_backoff and win_rate >= settings.backoff_recovery_win_rate and peak - win_rate <= settings.backoff_eval_drop:
                    in_backoff = False

            # Generic per-character plateau detection (requires greedy eval + cooldown clearance).
            if plateau.enabled and not (role.level == settings.max_ascension and win_rate >= settings.force_promotion_win_rate):
                if p_best is None or win_rate >= p_best + plateau.min_improvement:
                    p_best = win_rate
                    p_stagnant = 0
                    p_bursts = 0
                else:
                    p_stagnant += 1
                    dead_high = (
                        role.dead_option_ema is not None
                        and role.dead_option_ema >= plateau.dead_option_threshold
                    )
                    if (
                        p_state == "normal"
                        and cur_round >= p_cooldown
                        and p_stagnant >= plateau.stagnation_evals
                        and (dead_high or p_stagnant >= plateau.stagnation_evals + 2)
                    ):
                        p_state = "explore_burst"
                        p_round = cur_round
                        p_stagnant = 0
                        p_bursts += 1
                        if p_bursts > plateau.max_bursts_before_reset:
                            plateau_adapter_reset = True
                            p_bursts = 0

        next_role = replace(
            role,
            passes=passes,
            peak_eval_win_rate=peak,
            in_backoff=in_backoff,
            eval_backoff=eval_backoff,
            plateau_state=p_state,
            plateau_state_round=p_round,
            plateau_cooldown_until=p_cooldown,
            plateau_best_eval=p_best,
            plateau_stagnant_evals=p_stagnant,
            plateau_bursts_at_level=p_bursts,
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
        "plateau_state": next_role.plateau_state,
        "plateau_stagnant_evals": next_role.plateau_stagnant_evals,
        "plateau_adapter_reset": plateau_adapter_reset,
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
        "plateau_state": last.get("plateau_state", "normal"),
        "plateau_stagnant_evals": last.get("plateau_stagnant_evals", 0),
        "plateau_adapter_reset": any(bool(s.get("plateau_adapter_reset")) for s in steps),
        "reasons": terminal_reasons,
        "cascade": cascade,
    }


def _parse_outcome_window(raw_window: JSONValue, name: str, *, max_len: int = _RECENT_GROUPS) -> _Window:
    if not isinstance(raw_window, list) or len(raw_window) > max_len:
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


def _restore_character(
    name: str, data: JSONObject, settings: CurriculumConfig, exploration: ExplorationConfig,
) -> _Progress:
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

    num_styles = len(exploration.temperatures)
    raw_styles = data.get("style_outcomes")
    if raw_styles is not None:
        if not isinstance(raw_styles, list):
            raise ValueError(f"Invalid checkpoint curriculum style_outcomes for {name}")
        parsed_styles = [
            _parse_outcome_window(win, name, max_len=max(_RECENT_GROUPS, exploration.window_size))
            for win in raw_styles
        ]
        if num_styles > 1 and len(parsed_styles) < num_styles:
            parsed_styles.extend([()] * (num_styles - len(parsed_styles)))
        style_outcomes = tuple(parsed_styles[:num_styles]) if num_styles > 1 else ()
    else:
        style_outcomes = ((),) * num_styles if num_styles > 1 else ()

    raw_dead_ema = data.get("dead_option_ema")
    if raw_dead_ema is not None and (
        isinstance(raw_dead_ema, bool) or not isinstance(raw_dead_ema, (int, float)) or not 0.0 <= raw_dead_ema <= 1.0
    ):
        raise ValueError(f"Invalid checkpoint curriculum dead_option_ema for {name}")

    raw_pstate = data.get("plateau_state", "normal")
    if not isinstance(raw_pstate, str) or raw_pstate not in _VALID_PLATEAU_PHASES:
        raise ValueError(f"Invalid checkpoint curriculum plateau_state for {name}")
    p_state: PlateauPhase = raw_pstate  # type: ignore[assignment]
    p_round = integer(data, "plateau_state_round", 0, minimum=0)
    p_cooldown = integer(data, "plateau_cooldown_until", 0, minimum=0)
    raw_pbest = data.get("plateau_best_eval")
    if raw_pbest is not None and (
        isinstance(raw_pbest, bool) or not isinstance(raw_pbest, (int, float)) or not 0.0 <= raw_pbest <= 1.0
    ):
        raise ValueError(f"Invalid checkpoint curriculum plateau_best_eval for {name}")
    p_stagnant = integer(data, "plateau_stagnant_evals", 0, minimum=0)
    p_bursts = integer(data, "plateau_bursts_at_level", 0, minimum=0)

    return _Progress(
        name,
        tuple(outcomes),
        passes=passes,
        preview_outcomes=preview_outcomes,
        promoted_round=raw_promoted_round,
        peak_eval_win_rate=None if raw_peak is None else float(raw_peak),
        in_backoff=raw_backoff,
        eval_backoff=raw_eval_backoff,
        style_outcomes=style_outcomes,
        dead_option_ema=None if raw_dead_ema is None else float(raw_dead_ema),
        plateau_state=p_state,
        plateau_state_round=p_round,
        plateau_cooldown_until=p_cooldown,
        plateau_best_eval=None if raw_pbest is None else float(raw_pbest),
        plateau_stagnant_evals=p_stagnant,
        plateau_bursts_at_level=p_bursts,
    )
