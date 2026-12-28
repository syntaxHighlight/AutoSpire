"""Dual-loop adaptive learning rate controller (inner KL-tracking loop + outer evaluation plateau cooldown)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Self

from autospire.config import AdaptiveLrConfig
from autospire.json_types import JSONObject, JSONValue

__all__ = ["AdaptiveLrConfig", "AdaptiveLrState"]

_STATE_KEYS = frozenset({
    "lrScale",
    "lrCap",
    "desiredKl",
    "klEma",
    "bestEvalScore",
    "plateauEvals",
    "cooldownCount",
})


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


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


def _as_non_negative_int(value: JSONValue, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class AdaptiveLrState:
    config: AdaptiveLrConfig
    lr_scale: float = 1.0
    lr_cap: float = 1.0
    desired_kl: float = 0.004
    kl_ema: float | None = None
    best_eval_score: float | None = None
    plateau_evals: int = 0
    cooldown_count: int = 0

    def __post_init__(self) -> None:
        cap_upper = max(1.0, self.config.max_lr_ratio)
        if (
            isinstance(self.lr_cap, bool)
            or not isfinite(self.lr_cap)
            or not (self.config.min_lr_ratio <= self.lr_cap <= cap_upper)
        ):
            raise ValueError("lr_cap must be within [min_lr_ratio, max(1.0, max_lr_ratio)]")
        scale_upper = min(self.lr_cap, self.config.max_lr_ratio)
        if (
            isinstance(self.lr_scale, bool)
            or not isfinite(self.lr_scale)
            or not (self.config.min_lr_ratio <= self.lr_scale <= scale_upper)
        ):
            raise ValueError("lr_scale must be within [min_lr_ratio, min(lr_cap, max_lr_ratio)]")
        if isinstance(self.desired_kl, bool) or not isfinite(self.desired_kl) or self.desired_kl <= 0.0:
            raise ValueError("desired_kl must be a positive finite number")
        if self.kl_ema is not None and (isinstance(self.kl_ema, bool) or not isfinite(self.kl_ema)):
            raise ValueError("kl_ema must be a finite number or None")
        if self.best_eval_score is not None and (
            isinstance(self.best_eval_score, bool) or not isfinite(self.best_eval_score)
        ):
            raise ValueError("best_eval_score must be a finite number or None")
        if isinstance(self.plateau_evals, bool) or not isinstance(self.plateau_evals, int) or self.plateau_evals < 0:
            raise ValueError("plateau_evals must be a non-negative integer")
        if isinstance(self.cooldown_count, bool) or not isinstance(self.cooldown_count, int) or self.cooldown_count < 0:
            raise ValueError("cooldown_count must be a non-negative integer")

    @classmethod
    def initial(cls, config: AdaptiveLrConfig | None = None) -> Self:
        cfg = config if config is not None else AdaptiveLrConfig()
        return cls(
            config=cfg,
            lr_scale=1.0,
            lr_cap=1.0,
            desired_kl=cfg.desired_kl,
            kl_ema=None,
            best_eval_score=None,
            plateau_evals=0,
            cooldown_count=0,
        )

    @property
    def cooldown_progress(self) -> float:
        """Normalized cooldown progress in [0, 1]: 0 at full exploration (lr_cap=1), 1 at min_lr_ratio."""
        span = 1.0 - self.config.min_lr_ratio
        if span <= 0.0:
            return 1.0 if self.cooldown_count > 0 else 0.0
        return _clamp((1.0 - self.lr_cap) / span, 0.0, 1.0)

    def observe_round(self, approx_kl: float | None) -> Self:
        """Inner loop: track approx_kl EMA and nudge lr_scale within [min_lr_ratio, lr_cap]."""
        if not self.config.enabled or approx_kl is None:
            return self
        if isinstance(approx_kl, bool) or not isfinite(approx_kl):
            raise ValueError("approx_kl must be a finite number")
        kl = float(approx_kl)
        cfg = self.config
        new_kl_ema = kl if self.kl_ema is None else cfg.kl_ema_decay * self.kl_ema + (1.0 - cfg.kl_ema_decay) * kl
        upper = min(self.lr_cap, cfg.max_lr_ratio)
        new_scale = self.lr_scale
        if new_kl_ema > cfg.kl_high_ratio * self.desired_kl:
            new_scale = max(cfg.min_lr_ratio, new_scale * cfg.scale_down)
        elif new_kl_ema < cfg.kl_low_ratio * self.desired_kl:
            new_scale = min(self.lr_cap, min(cfg.max_lr_ratio, new_scale * cfg.scale_up))
        new_scale = _clamp(new_scale, cfg.min_lr_ratio, upper)
        return replace(self, lr_scale=new_scale, kl_ema=new_kl_ema)

    def observe_evaluation(self, eval_score: float | None, *, promoted: bool = False) -> Self:
        """Outer loop: detect evaluation plateaus and step down lr_cap + desired_kl; reset on promotion."""
        if not isinstance(promoted, bool):
            raise ValueError("promoted must be a boolean")
        if not self.config.enabled:
            return self
        if promoted:
            return replace(self, best_eval_score=None, plateau_evals=0)
        if eval_score is None:
            return self
        if isinstance(eval_score, bool) or not isfinite(eval_score):
            raise ValueError("eval_score must be a finite number")
        score = float(eval_score)
        cfg = self.config
        if self.best_eval_score is None or score - self.best_eval_score > cfg.plateau_min_delta:
            return replace(self, best_eval_score=score, plateau_evals=0)
        next_plateau = self.plateau_evals + 1
        if next_plateau >= cfg.plateau_patience:
            new_lr_cap = max(cfg.min_lr_ratio, self.lr_cap * cfg.plateau_lr_decay)
            new_desired_kl = max(cfg.desired_kl * cfg.min_lr_ratio, self.desired_kl * cfg.plateau_kl_decay)
            upper = min(new_lr_cap, cfg.max_lr_ratio)
            new_lr_scale = _clamp(min(self.lr_scale, new_lr_cap), cfg.min_lr_ratio, upper)
            return replace(
                self,
                lr_scale=new_lr_scale,
                lr_cap=new_lr_cap,
                desired_kl=new_desired_kl,
                best_eval_score=score,
                plateau_evals=0,
                cooldown_count=self.cooldown_count + 1,
            )
        return replace(self, plateau_evals=next_plateau)

    def to_json(self) -> JSONObject:
        return {
            "lrScale": self.lr_scale,
            "lrCap": self.lr_cap,
            "desiredKl": self.desired_kl,
            "klEma": self.kl_ema,
            "bestEvalScore": self.best_eval_score,
            "plateauEvals": self.plateau_evals,
            "cooldownCount": self.cooldown_count,
        }

    @classmethod
    def from_json(cls, config: AdaptiveLrConfig, data: JSONObject) -> Self:
        unknown = sorted(set(data) - _STATE_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive LR state keys: {', '.join(unknown)}")
        missing = sorted(_STATE_KEYS - set(data))
        if missing:
            raise ValueError(f"Missing adaptive LR state keys: {', '.join(missing)}")
        lr_scale = _as_finite_float(data["lrScale"], field_name="lrScale")
        lr_cap = _as_finite_float(data["lrCap"], field_name="lrCap")
        desired_kl = _as_finite_float(data["desiredKl"], field_name="desiredKl")
        if lr_scale <= 0.0:
            raise ValueError("lrScale must be positive")
        if lr_cap <= 0.0:
            raise ValueError("lrCap must be positive")
        if desired_kl <= 0.0:
            raise ValueError("desiredKl must be positive")
        kl_ema = _as_optional_finite_float(data["klEma"], field_name="klEma")
        best_eval_score = _as_optional_finite_float(data["bestEvalScore"], field_name="bestEvalScore")
        plateau_evals = _as_non_negative_int(data["plateauEvals"], field_name="plateauEvals")
        cooldown_count = _as_non_negative_int(data["cooldownCount"], field_name="cooldownCount")

        clamped_cap = _clamp(lr_cap, config.min_lr_ratio, max(1.0, config.max_lr_ratio))
        clamped_scale = _clamp(lr_scale, config.min_lr_ratio, min(clamped_cap, config.max_lr_ratio))
        if cooldown_count == 0:
            clamped_kl = config.desired_kl
        else:
            clamped_kl = _clamp(desired_kl, config.desired_kl * config.min_lr_ratio, config.desired_kl)
        return cls(
            config=config,
            lr_scale=clamped_scale,
            lr_cap=clamped_cap,
            desired_kl=clamped_kl,
            kl_ema=kl_ema,
            best_eval_score=best_eval_score,
            plateau_evals=plateau_evals,
            cooldown_count=cooldown_count,
        )
