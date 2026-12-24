"""Metric-driven adaptive schedules for successor annealing, progress betas, and critic lambda."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Self

from autospire.json_types import JSONObject, JSONValue

_STATE_KEYS = frozenset(
    {
        "diffCosEma",
        "diffConflictEma",
        "diffAnnealTriggeredRound",
        "progressEvEma",
        "criticEvEma",
        "criticEvPeak",
    }
)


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


def _as_progress_ev_tuple(value: JSONValue, *, field_name: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field_name} must be a list of 4 finite numbers")
    return (
        _as_finite_float(value[0], field_name=f"{field_name}[0]"),
        _as_finite_float(value[1], field_name=f"{field_name}[1]"),
        _as_finite_float(value[2], field_name=f"{field_name}[2]"),
        _as_finite_float(value[3], field_name=f"{field_name}[3]"),
    )


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _update_optional_ema(prev: float | None, sample: float | None, *, ema_decay: float) -> float | None:
    if sample is None or not _is_finite_number(sample):
        return prev
    val = float(sample)
    if prev is None:
        return val
    return ema_decay * prev + (1.0 - ema_decay) * val


@dataclass(frozen=True, slots=True)
class AdaptiveScheduleState:
    diff_cos_ema: float | None = None
    diff_conflict_ema: float | None = None
    diff_anneal_triggered_round: int | None = None
    progress_ev_ema: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    critic_ev_ema: float = 0.0
    critic_ev_peak: float = 0.0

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
        if len(self.progress_ev_ema) != 4 or not all(_is_finite_number(v) for v in self.progress_ev_ema):
            raise ValueError("progress_ev_ema must be a 4-tuple of finite numbers")
        if not _is_finite_number(self.critic_ev_ema):
            raise ValueError("critic_ev_ema must be a finite number")
        if not _is_finite_number(self.critic_ev_peak) or self.critic_ev_peak < 0.0:
            raise ValueError("critic_ev_peak must be a finite number >= 0.0")

    @classmethod
    def initial(cls) -> Self:
        return cls()

    def effective_difference_weight(
        self,
        round_index: int,
        *,
        base_weight: float,
        min_cold_start_rounds: int | None,
        anneal_rounds: int = 256,
    ) -> float:
        if base_weight <= 0.0:
            return 0.0
        if min_cold_start_rounds is None or self.diff_anneal_triggered_round is None:
            return float(base_weight)
        if anneal_rounds <= 0:
            return 0.0 if round_index >= self.diff_anneal_triggered_round else float(base_weight)
        progress = (round_index - self.diff_anneal_triggered_round) / anneal_rounds
        return _clamp(float(base_weight) * (1.0 - progress), 0.0, float(base_weight))

    def progress_betas(self, *, target_ev: float = 0.65) -> tuple[float, float, float, float]:
        if target_ev <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            _clamp(1.0 - max(0.0, self.progress_ev_ema[0]) / target_ev, 0.0, 1.0),
            _clamp(1.0 - max(0.0, self.progress_ev_ema[1]) / target_ev, 0.0, 1.0),
            _clamp(1.0 - max(0.0, self.progress_ev_ema[2]) / target_ev, 0.0, 1.0),
            _clamp(1.0 - max(0.0, self.progress_ev_ema[3]) / target_ev, 0.0, 1.0),
        )

    def effective_critic_lambda(self, target_lambda: float, *, ramp_ev: float = 0.50) -> float:
        if ramp_ev <= 0.0:
            return float(target_lambda)
        ramp_fraction = _clamp(self.critic_ev_peak / ramp_ev, 0.0, 1.0)
        return 1.0 - (1.0 - float(target_lambda)) * ramp_fraction

    def update(
        self,
        round_index: int,
        *,
        diff_grad_cos: float | None = None,
        diff_grad_conflict: float | None = None,
        critic_ev: float | None = None,
        progress_evs: Sequence[float | None] | None = None,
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

        if progress_evs is None:
            new_progress_ev_ema = self.progress_ev_ema
        else:
            if len(progress_evs) != 4:
                raise ValueError(f"progress_evs must have length 4, got {len(progress_evs)}")
            updated: list[float] = []
            for prev_ev, sample_ev in zip(self.progress_ev_ema, progress_evs, strict=True):
                if sample_ev is not None and _is_finite_number(sample_ev):
                    updated.append(ema_decay * prev_ev + (1.0 - ema_decay) * float(sample_ev))
                else:
                    updated.append(prev_ev)
            new_progress_ev_ema = (updated[0], updated[1], updated[2], updated[3])

        return AdaptiveScheduleState(
            diff_cos_ema=new_cos,
            diff_conflict_ema=new_conflict,
            diff_anneal_triggered_round=new_triggered_round,
            progress_ev_ema=new_progress_ev_ema,
            critic_ev_ema=new_critic_ev_ema,
            critic_ev_peak=new_critic_ev_peak,
        )

    def to_json(self) -> JSONObject:
        return {
            "diffCosEma": self.diff_cos_ema,
            "diffConflictEma": self.diff_conflict_ema,
            "diffAnnealTriggeredRound": self.diff_anneal_triggered_round,
            "progressEvEma": list(self.progress_ev_ema),
            "criticEvEma": self.critic_ev_ema,
            "criticEvPeak": self.critic_ev_peak,
        }

    @classmethod
    def from_json(cls, data: JSONObject) -> Self:
        unknown = sorted(set(data) - _STATE_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive schedule state keys: {', '.join(unknown)}")
        missing = sorted(_STATE_KEYS - set(data))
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
            progress_ev_ema=_as_progress_ev_tuple(data["progressEvEma"], field_name="progressEvEma"),
            critic_ev_ema=_as_finite_float(data["criticEvEma"], field_name="criticEvEma"),
            critic_ev_peak=_as_finite_float(data["criticEvPeak"], field_name="criticEvPeak"),
        )
