"""Per-phase SAC-style adaptive target-entropy dual controller."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log
from typing import Self

from autospire.json_types import JSONObject, JSONValue

DEFAULT_DUAL_LR = 0.05
DEFAULT_COMBAT_ALPHA_INIT = 0.0025
DEFAULT_BETWEEN_COMBAT_ALPHA_INIT = 0.006
COMBAT_ALPHA_MIN = 0.0005
COMBAT_ALPHA_MAX = 0.02
BETWEEN_COMBAT_ALPHA_MIN = 0.001
BETWEEN_COMBAT_ALPHA_MAX = 0.05

_CONFIG_KEYS = frozenset({"combatTarget", "betweenCombatTarget"})
_STATE_KEYS = frozenset({"combatAlpha", "betweenCombatAlpha"})


def _as_float(value: JSONValue, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{field_name} must be a finite number")
    return result


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _update_alpha(
    alpha: float,
    observed: float | None,
    *,
    target: float,
    dual_lr: float,
    min_alpha: float,
    max_alpha: float,
    field_name: str,
) -> float:
    if observed is None:
        return alpha
    if isinstance(observed, bool) or not isfinite(observed):
        raise ValueError(f"{field_name} must be a finite number")
    log_alpha = log(alpha) + dual_lr * (target - observed)
    if log_alpha <= log(min_alpha):
        return min_alpha
    if log_alpha >= log(max_alpha):
        return max_alpha
    return _clamp(exp(log_alpha), min_alpha, max_alpha)


@dataclass(frozen=True, slots=True)
class AdaptiveEntropyConfig:
    combat_target: float = 0.42
    between_combat_target: float = 0.35

    def __post_init__(self) -> None:
        for name, value in (
            ("combat_target", self.combat_target),
            ("between_combat_target", self.between_combat_target),
        ):
            if not isfinite(value) or not (0.0 < value < 1.0):
                raise ValueError(f"{name} must be in (0, 1)")

    @classmethod
    def from_json(cls, fields: JSONObject) -> Self:
        unknown = sorted(set(fields) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive entropy config keys: {', '.join(unknown)}")
        defaults = cls()
        return cls(
            combat_target=(
                _as_float(fields["combatTarget"], field_name="combatTarget")
                if "combatTarget" in fields
                else defaults.combat_target
            ),
            between_combat_target=(
                _as_float(fields["betweenCombatTarget"], field_name="betweenCombatTarget")
                if "betweenCombatTarget" in fields
                else defaults.between_combat_target
            ),
        )

    def to_json(self) -> JSONObject:
        return {
            "combatTarget": self.combat_target,
            "betweenCombatTarget": self.between_combat_target,
        }


@dataclass(frozen=True, slots=True)
class AdaptiveEntropyState:
    config: AdaptiveEntropyConfig
    combat_alpha: float
    between_combat_alpha: float

    def __post_init__(self) -> None:
        if not isfinite(self.combat_alpha) or not (
            COMBAT_ALPHA_MIN <= self.combat_alpha <= COMBAT_ALPHA_MAX
        ):
            raise ValueError("combat_alpha must be within [combat_min, combat_max]")
        if not isfinite(self.between_combat_alpha) or not (
            BETWEEN_COMBAT_ALPHA_MIN <= self.between_combat_alpha <= BETWEEN_COMBAT_ALPHA_MAX
        ):
            raise ValueError("between_combat_alpha must be within [between_combat_min, between_combat_max]")

    @classmethod
    def initial(
        cls,
        config: AdaptiveEntropyConfig,
        combat_alpha: float = DEFAULT_COMBAT_ALPHA_INIT,
        between_combat_alpha: float = DEFAULT_BETWEEN_COMBAT_ALPHA_INIT,
    ) -> Self:
        if not isfinite(combat_alpha) or combat_alpha <= 0.0:
            raise ValueError("combat_alpha must be a finite positive number")
        if not isfinite(between_combat_alpha) or between_combat_alpha <= 0.0:
            raise ValueError("between_combat_alpha must be a finite positive number")
        return cls(
            config=config,
            combat_alpha=_clamp(combat_alpha, COMBAT_ALPHA_MIN, COMBAT_ALPHA_MAX),
            between_combat_alpha=_clamp(
                between_combat_alpha,
                BETWEEN_COMBAT_ALPHA_MIN,
                BETWEEN_COMBAT_ALPHA_MAX,
            ),
        )

    def update(
        self,
        combat_normalized_entropy: float | None,
        between_combat_normalized_entropy: float | None,
    ) -> Self:
        return type(self)(
            config=self.config,
            combat_alpha=_update_alpha(
                self.combat_alpha,
                combat_normalized_entropy,
                target=self.config.combat_target,
                dual_lr=DEFAULT_DUAL_LR,
                min_alpha=COMBAT_ALPHA_MIN,
                max_alpha=COMBAT_ALPHA_MAX,
                field_name="combat_normalized_entropy",
            ),
            between_combat_alpha=_update_alpha(
                self.between_combat_alpha,
                between_combat_normalized_entropy,
                target=self.config.between_combat_target,
                dual_lr=DEFAULT_DUAL_LR,
                min_alpha=BETWEEN_COMBAT_ALPHA_MIN,
                max_alpha=BETWEEN_COMBAT_ALPHA_MAX,
                field_name="between_combat_normalized_entropy",
            ),
        )

    def to_json(self) -> JSONObject:
        return {
            "combatAlpha": self.combat_alpha,
            "betweenCombatAlpha": self.between_combat_alpha,
        }

    @classmethod
    def from_json(cls, config: AdaptiveEntropyConfig, data: JSONObject) -> Self:
        unknown = sorted(set(data) - _STATE_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive entropy state keys: {', '.join(unknown)}")
        missing = sorted(_STATE_KEYS - set(data))
        if missing:
            raise ValueError(f"Missing adaptive entropy state keys: {', '.join(missing)}")
        combat_alpha = _as_float(data["combatAlpha"], field_name="combatAlpha")
        between_combat_alpha = _as_float(data["betweenCombatAlpha"], field_name="betweenCombatAlpha")
        return cls.initial(
            config,
            combat_alpha=combat_alpha,
            between_combat_alpha=between_combat_alpha,
        )
