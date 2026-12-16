"""First-epoch CISPO statistics by actual optimizer lag."""

from __future__ import annotations

from math import sqrt

import torch

from autospire.json_types import JSONObject
from autospire.training.rloo_math import RLOOOptions


class LagDiagnostics:
    """Keep only per-batch sufficient statistics on device until the round ends."""

    def __init__(self, options: RLOOOptions) -> None:
        self._epsilon = options.ppo_clip_epsilon
        self._lags: list[int] = []
        self._rows: list[torch.Tensor] = []

    @torch.no_grad()
    def add(
        self, lag: torch.Tensor, signal: torch.Tensor, adv: torch.Tensor, log_ratio: torch.Tensor,
        ratio: torch.Tensor, weight: torch.Tensor, buckets: set[int],
    ) -> None:
        if not buckets:
            return
        eps = self._epsilon
        if eps is None:
            drop = torch.zeros_like(adv)
        else:
            drop = ((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps))
        # Retain the learner's exact KL estimator and clipping decisions. Use
        # double moments so tiny ratio spreads near 1 survive the subtraction.
        r = ratio.double()
        w = weight.double()
        values = torch.stack((
            signal, ratio - 1 - log_ratio, r, r.square(), w, w.square(),
            adv != 0, (ratio > weight) & (adv != 0), drop,
        ), dim=1)
        ids = sorted(buckets)
        mask = torch.stack([lag == bucket for bucket in ids]) & signal.bool()
        self._lags.extend(ids)
        self._rows.append(mask.double() @ values)

    def summary(self) -> JSONObject:
        if not self._rows:
            return {}
        sums: dict[int, list[float]] = {}
        for lag, row in zip(self._lags, torch.cat(self._rows).tolist(), strict=True):
            if lag in sums:
                row = [a + b for a, b in zip(sums[lag], row, strict=True)]
            sums[lag] = row
        result: JSONObject = {}
        for lag, (n, kl, r, rr, w, ww, active, clipped, dropped) in sorted(sums.items()):
            if not n:
                continue
            result[str(lag)] = {
                "decision_count": int(n),
                "approx_kl": kl / n,
                "ratio_mean": r / n,
                "ratio_std": sqrt(max(0.0, rr / n - (r / n) ** 2)),
                "cispo_clip_fraction": clipped / active if active else None,
                "cispo_weight_mean": w / n,
                "ess_fraction": w**2 / (n * ww) if ww else None,
                "ppo_would_drop_fraction": dropped / active if active and self._epsilon is not None else None,
            }
        return result
