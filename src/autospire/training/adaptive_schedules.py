"""Metric-driven adaptive schedules for successor annealing, progress betas, and causal GAE lambdas."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Self

from autospire.json_types import JSONObject, JSONValue

if TYPE_CHECKING:
    from autospire.training.critic_credit import CriticCreditStep

LAMBDA_MIN = 0.92
LAMBDA_MAX = 0.995

_REQUIRED_STATE_KEYS = frozenset(
    {
        "diffCosEma",
        "diffConflictEma",
        "diffAnnealTriggeredRound",
        "progressBetaEma",
        "criticEvEma",
        "criticEvPeak",
    }
)
_OPTIONAL_STATE_KEYS = frozenset(
    {
        "actMacroStepsEma",
        "battleStepsEma",
    }
)
_STATE_KEYS = _REQUIRED_STATE_KEYS | _OPTIONAL_STATE_KEYS

type StepScaleTable = tuple[tuple[tuple[str, int], float], ...]


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and isfinite(float(value))


def _as_finite_float(value: JSONValue, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{field_name} must be a finite number")
    return result


def _as_optional_finite_float(value: JSONValue, *, field_name: str) -> float | None:
    if value is None:
        return None
    return _as_finite_float(value, field_name=field_name)


def _as_optional_non_negative_int(value: JSONValue, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer or null")
    return value


def _as_progress_beta_tuple(value: JSONValue, *, field_name: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field_name} must be a list of 4 finite numbers in [0, 1]")
    return (
        _as_finite_float(value[0], field_name=f"{field_name}[0]"),
        _as_finite_float(value[1], field_name=f"{field_name}[1]"),
        _as_finite_float(value[2], field_name=f"{field_name}[2]"),
        _as_finite_float(value[3], field_name=f"{field_name}[3]"),
    )


def _as_step_scale_table(value: JSONValue, *, field_name: str) -> StepScaleTable:
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object mapping '<character>:<ascension>' to positive numbers")
    parsed: dict[tuple[str, int], float] = {}
    for raw_key, raw_val in value.items():
        if not isinstance(raw_key, str) or ":" not in raw_key:
            raise ValueError(f"{field_name} key must be '<character>:<ascension>', got {raw_key!r}")
        character, _, raw_asc = raw_key.rpartition(":")
        if not character or not raw_asc.isascii() or not raw_asc.isdigit():
            raise ValueError(f"{field_name} key must be '<character>:<ascension>', got {raw_key!r}")
        val = _as_finite_float(raw_val, field_name=f"{field_name}[{raw_key!r}]")
        if val <= 0.0:
            raise ValueError(f"{field_name}[{raw_key!r}] must be positive")
        parsed[(character, int(raw_asc))] = val
    return tuple(sorted(parsed.items()))


def _validate_step_scale_table(table: StepScaleTable, *, field_name: str) -> None:
    seen: set[tuple[str, int]] = set()
    for key, val in table:
        character, ascension = key
        if not isinstance(character, str) or not character:
            raise ValueError(f"{field_name} character must be a nonempty string")
        if isinstance(ascension, bool) or not isinstance(ascension, int) or ascension < 0:
            raise ValueError(f"{field_name} ascension must be a non-negative integer")
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValueError(f"{field_name} values must be finite positive numbers")
        if key in seen:
            raise ValueError(f"{field_name} contains duplicate key {key!r}")
        seen.add(key)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _lambda_from_horizon(horizon: float) -> float:
    return _clamp(0.5 ** (1.0 / max(horizon, 1.0)), LAMBDA_MIN, LAMBDA_MAX)


def _update_optional_ema(prev: float | None, sample: float | None, *, ema_decay: float) -> float | None:
    if sample is None or not _is_finite_number(sample):
        return prev
    val = float(sample)
    if prev is None:
        return val
    return ema_decay * prev + (1.0 - ema_decay) * val


def _update_step_scale_table(
    prev_table: StepScaleTable,
    samples_by_key: dict[tuple[str, int], list[float]],
    *,
    ema_decay: float,
) -> StepScaleTable:
    if not samples_by_key:
        return prev_table
    table = dict(prev_table)
    for key, samples in samples_by_key.items():
        if not samples:
            continue
        mean_sample = sum(samples) / len(samples)
        prev = table.get(key)
        table[key] = mean_sample if prev is None else ema_decay * prev + (1.0 - ema_decay) * mean_sample
    return tuple(sorted(table.items()))


@dataclass(frozen=True, slots=True)
class EpisodeStepScaleObservation:
    """Per-episode causal observation of single-act macro steps and single-battle combat steps."""

    character: str
    ascension: int
    act_macro_steps: float | None = None
    battle_steps: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.character, str) or not self.character:
            raise ValueError("character must be a nonempty string")
        if isinstance(self.ascension, bool) or not isinstance(self.ascension, int) or self.ascension < 0:
            raise ValueError("ascension must be a non-negative integer")
        if self.act_macro_steps is not None and (
            not _is_finite_number(self.act_macro_steps) or float(self.act_macro_steps) <= 0.0
        ):
            raise ValueError("act_macro_steps must be a finite positive number or None")
        if self.battle_steps is not None and (
            not _is_finite_number(self.battle_steps) or float(self.battle_steps) <= 0.0
        ):
            raise ValueError("battle_steps must be a finite positive number or None")


def observe_episode_step_scales(
    character: str,
    ascension: int,
    credit_steps: Sequence[CriticCreditStep],
    *,
    boss_cleared: Sequence[bool] | None = None,
) -> EpisodeStepScaleObservation:
    """Extract per-act non-combat step count and per-battle combat step count from one finished episode."""
    act_counts: Counter[int] = Counter()
    battle_counts: Counter[int] = Counter()
    for step in credit_steps:
        if step.in_combat:
            battle_counts[step.battle] += 1
        elif 0 <= step.act <= 2:
            act_counts[step.act] += 1

    act_macro_steps: float | None = None
    if act_counts:
        if boss_cleared is not None:
            completed = [
                count
                for act, count in act_counts.items()
                if 0 <= act < len(boss_cleared) and bool(boss_cleared[act])
            ]
            if completed:
                act_macro_steps = sum(completed) / len(completed)
        else:
            act_macro_steps = sum(act_counts.values()) / len(act_counts)

    battle_steps: float | None = None
    if battle_counts:
        battle_steps = sum(battle_counts.values()) / len(battle_counts)

    return EpisodeStepScaleObservation(
        character=character,
        ascension=ascension,
        act_macro_steps=act_macro_steps,
        battle_steps=battle_steps,
    )


@dataclass(frozen=True, slots=True)
class AdaptiveScheduleState:
    diff_cos_ema: float | None = None
    diff_conflict_ema: float | None = None
    diff_anneal_triggered_round: int | None = None
    progress_beta_ema: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    critic_ev_ema: float = 0.0
    critic_ev_peak: float = 0.0
    act_macro_steps_ema: StepScaleTable = ()
    battle_steps_ema: StepScaleTable = ()

    def __post_init__(self) -> None:
        if self.diff_cos_ema is not None and not _is_finite_number(self.diff_cos_ema):
            raise ValueError("diff_cos_ema must be a finite number or None")
        if self.diff_conflict_ema is not None and not _is_finite_number(self.diff_conflict_ema):
            raise ValueError("diff_conflict_ema must be a finite number or None")
        if self.diff_anneal_triggered_round is not None and (
            isinstance(self.diff_anneal_triggered_round, bool)
            or not isinstance(self.diff_anneal_triggered_round, int)
            or self.diff_anneal_triggered_round < 0
        ):
            raise ValueError("diff_anneal_triggered_round must be a non-negative int or None")
        if len(self.progress_beta_ema) != 4 or not all(
            _is_finite_number(v) and 0.0 <= float(v) <= 1.0 for v in self.progress_beta_ema
        ):
            raise ValueError("progress_beta_ema must be a 4-tuple of finite numbers in [0, 1]")
        if not _is_finite_number(self.critic_ev_ema):
            raise ValueError("critic_ev_ema must be a finite number")
        if not _is_finite_number(self.critic_ev_peak) or self.critic_ev_peak < 0.0:
            raise ValueError("critic_ev_peak must be a finite number >= 0.0")
        _validate_step_scale_table(self.act_macro_steps_ema, field_name="act_macro_steps_ema")
        _validate_step_scale_table(self.battle_steps_ema, field_name="battle_steps_ema")

    @classmethod
    def initial(cls) -> Self:
        return cls()

    @staticmethod
    def observe_episode_step_scales(
        character: str,
        ascension: int,
        credit_steps: Sequence[CriticCreditStep],
        *,
        boss_cleared: Sequence[bool] | None = None,
    ) -> EpisodeStepScaleObservation:
        return observe_episode_step_scales(
            character, ascension, credit_steps, boss_cleared=boss_cleared,
        )

    @staticmethod
    def _lookup_step_ema(
        table: StepScaleTable, character: str, ascension: int, *, default: float,
    ) -> float:
        target = (character, ascension)
        for key, value in table:
            if key == target:
                return value
        return default

    def effective_difference_grad_cap(
        self,
        round_index: int,
        *,
        base_cap: float,
        min_cold_start_rounds: int | None,
        anneal_rounds: int = 256,
    ) -> float:
        if base_cap <= 0.0:
            return 0.0
        if min_cold_start_rounds is None or self.diff_anneal_triggered_round is None:
            return float(base_cap)
        if anneal_rounds <= 0:
            return 0.0 if round_index >= self.diff_anneal_triggered_round else float(base_cap)
        progress = (round_index - self.diff_anneal_triggered_round) / anneal_rounds
        return _clamp(float(base_cap) * (1.0 - progress), 0.0, float(base_cap))

    def progress_betas(self) -> tuple[float, float, float, float]:
        return self.progress_beta_ema

    def effective_critic_lambda(self, target_lambda: float, *, ramp_ev: float = 0.50) -> float:
        if ramp_ev <= 0.0:
            return float(target_lambda)
        ramp_fraction = _clamp(self.critic_ev_peak / ramp_ev, 0.0, 1.0)
        return 1.0 - (1.0 - float(target_lambda)) * ramp_fraction

    def effective_critic_lambda_for(
        self,
        character: str,
        ascension: int,
        *,
        explicit: float | None = None,
        default_horizon: float = 45.0,
    ) -> float:
        """Read-only causal Critic TD(lambda) derived from prior-round per-act macro step EMA."""
        if explicit is not None:
            return float(explicit)
        horizon = self._lookup_step_ema(
            self.act_macro_steps_ema, character, ascension, default=default_horizon,
        )
        return _lambda_from_horizon(horizon)

    def effective_combat_lambda_for(
        self,
        character: str,
        ascension: int,
        *,
        explicit: float | None = None,
        default_horizon: float = 30.0,
    ) -> float:
        """Read-only causal Combat GAE lambda derived from 2x prior-round single-battle step EMA."""
        if explicit is not None:
            return float(explicit)
        battle_steps = self._lookup_step_ema(
            self.battle_steps_ema, character, ascension, default=default_horizon,
        )
        return _lambda_from_horizon(2.0 * battle_steps)

    def update(
        self,
        round_index: int,
        *,
        diff_grad_cos: float | None = None,
        diff_grad_conflict: float | None = None,
        critic_ev: float | None = None,
        progress_betas: Sequence[float | None] | None = None,
        step_scale_observations: Sequence[EpisodeStepScaleObservation] | None = None,
        min_cold_start_rounds: int | None = None,
        conflict_threshold: float = 0.45,
        cos_threshold: float = 5e-5,
        ema_decay: float = 0.90,
    ) -> AdaptiveScheduleState:
        new_cos = _update_optional_ema(self.diff_cos_ema, diff_grad_cos, ema_decay=ema_decay)
        new_conflict = _update_optional_ema(self.diff_conflict_ema, diff_grad_conflict, ema_decay=ema_decay)

        new_triggered_round = self.diff_anneal_triggered_round
        if (
            new_triggered_round is None
            and min_cold_start_rounds is not None
            and round_index >= min_cold_start_rounds
        ):
            conflict_triggered = new_conflict is not None and new_conflict >= conflict_threshold
            cos_triggered = new_cos is not None and new_cos <= cos_threshold
            if conflict_triggered or cos_triggered:
                new_triggered_round = round_index

        if critic_ev is not None and _is_finite_number(critic_ev):
            new_critic_ev_ema = ema_decay * self.critic_ev_ema + (1.0 - ema_decay) * float(critic_ev)
        else:
            new_critic_ev_ema = self.critic_ev_ema
        new_critic_ev_peak = max(self.critic_ev_peak, max(0.0, new_critic_ev_ema))

        if progress_betas is None:
            new_progress_beta_ema = self.progress_beta_ema
        else:
            if len(progress_betas) != 4:
                raise ValueError(f"progress_betas must have length 4, got {len(progress_betas)}")
            updated: list[float] = []
            for prev_beta, sample_beta in zip(self.progress_beta_ema, progress_betas, strict=True):
                if sample_beta is not None and _is_finite_number(sample_beta):
                    clamped = _clamp(float(sample_beta), 0.0, 1.0)
                    updated.append(_clamp(ema_decay * prev_beta + (1.0 - ema_decay) * clamped, 0.0, 1.0))
                else:
                    updated.append(prev_beta)
            new_progress_beta_ema = (updated[0], updated[1], updated[2], updated[3])

        act_samples: dict[tuple[str, int], list[float]] = defaultdict(list)
        battle_samples: dict[tuple[str, int], list[float]] = defaultdict(list)
        if step_scale_observations is not None:
            for obs in step_scale_observations:
                key = (obs.character, obs.ascension)
                if obs.act_macro_steps is not None and _is_finite_number(obs.act_macro_steps):
                    act_samples[key].append(float(obs.act_macro_steps))
                if obs.battle_steps is not None and _is_finite_number(obs.battle_steps):
                    battle_samples[key].append(float(obs.battle_steps))
        new_act_macro_ema = _update_step_scale_table(
            self.act_macro_steps_ema, act_samples, ema_decay=ema_decay,
        )
        new_battle_steps_ema = _update_step_scale_table(
            self.battle_steps_ema, battle_samples, ema_decay=ema_decay,
        )

        return AdaptiveScheduleState(
            diff_cos_ema=new_cos,
            diff_conflict_ema=new_conflict,
            diff_anneal_triggered_round=new_triggered_round,
            progress_beta_ema=new_progress_beta_ema,
            critic_ev_ema=new_critic_ev_ema,
            critic_ev_peak=new_critic_ev_peak,
            act_macro_steps_ema=new_act_macro_ema,
            battle_steps_ema=new_battle_steps_ema,
        )

    def to_json(self) -> JSONObject:
        return {
            "diffCosEma": self.diff_cos_ema,
            "diffConflictEma": self.diff_conflict_ema,
            "diffAnnealTriggeredRound": self.diff_anneal_triggered_round,
            "progressBetaEma": list(self.progress_beta_ema),
            "criticEvEma": self.critic_ev_ema,
            "criticEvPeak": self.critic_ev_peak,
            "actMacroStepsEma": {
                f"{character}:{ascension}": value
                for (character, ascension), value in self.act_macro_steps_ema
            },
            "battleStepsEma": {
                f"{character}:{ascension}": value
                for (character, ascension), value in self.battle_steps_ema
            },
        }

    @classmethod
    def from_json(cls, data: JSONObject) -> Self:
        unknown = sorted(set(data) - _STATE_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive schedule state keys: {', '.join(unknown)}")
        missing = sorted(_REQUIRED_STATE_KEYS - set(data))
        if missing:
            raise ValueError(f"Missing adaptive schedule state keys: {', '.join(missing)}")
        return cls(
            diff_cos_ema=_as_optional_finite_float(data["diffCosEma"], field_name="diffCosEma"),
            diff_conflict_ema=_as_optional_finite_float(
                data["diffConflictEma"], field_name="diffConflictEma"
            ),
            diff_anneal_triggered_round=_as_optional_non_negative_int(
                data["diffAnnealTriggeredRound"], field_name="diffAnnealTriggeredRound"
            ),
            progress_beta_ema=_as_progress_beta_tuple(data["progressBetaEma"], field_name="progressBetaEma"),
            critic_ev_ema=_as_finite_float(data["criticEvEma"], field_name="criticEvEma"),
            critic_ev_peak=_as_finite_float(data["criticEvPeak"], field_name="criticEvPeak"),
            act_macro_steps_ema=_as_step_scale_table(
                data.get("actMacroStepsEma"), field_name="actMacroStepsEma"
            ),
            battle_steps_ema=_as_step_scale_table(
                data.get("battleStepsEma"), field_name="battleStepsEma"
            ),
        )
