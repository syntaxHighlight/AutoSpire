from dataclasses import dataclass
from math import log
from statistics import pstdev

import pytest
import torch

from autospire.training.lag_diagnostics import LagDiagnostics
from autospire.training.rloo import _batch_report, _Block
from autospire.training.rloo_math import PolicyScales, PreparedEpisode, RLOOOptions, TrainingBatchLosses


def test_lag_buckets_pool_raw_moments_across_unequal_microbatches() -> None:
    stats = LagDiagnostics(RLOOOptions(ppo_clip_epsilon=0.2, cispo_clip_high=0.28))
    for lags, ratios, advantages, signals in (
        ([4, 0, 4, 4, 4], [1.25, 1., 2., .5, 8.], [1., 0., -1., -1., 1.], [1., 1., 1., 1., 0.]),
        ([4], [1.5], [0.], [1.]),
    ):
        ratio = torch.tensor(ratios)
        stats.add(
            torch.tensor(lags), torch.tensor(signals), torch.tensor(advantages),
            ratio.log(), ratio, ratio.clamp_max(1.28), set(lags),
        )
    result = stats.summary()
    assert set(result) == {"0", "4"}
    assert result["0"] == {
        "decision_count": 1, "approx_kl": 0., "ratio_mean": 1., "ratio_std": 0.,
        "cispo_clip_fraction": None, "cispo_weight_mean": 1., "ess_fraction": 1., "ppo_would_drop_fraction": None,
    }
    ratios = [1.25, 2., .5, 1.5]
    weights = [1.25, 1.28, .5, 1.28]
    assert result["4"] == pytest.approx({
        "decision_count": 4,
        "approx_kl": sum(r - 1 - log(r) for r in ratios) / 4,
        "ratio_mean": sum(ratios) / 4,
        "ratio_std": pstdev(ratios),
        "cispo_clip_fraction": 1 / 3,
        "cispo_weight_mean": sum(weights) / 4,
        "ess_fraction": sum(weights)**2 / (4 * sum(w*w for w in weights)),
        "ppo_would_drop_fraction": 2 / 3,
    })


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    targets: tuple[float, ...] = ()


def test_cispo_observation_preserves_loss_gradients_and_existing_statistics() -> None:
    options = RLOOOptions(cispo_clip_high=0.28)
    stats = LagDiagnostics(options)
    episode = PreparedEpisode(
        0, (_Step(True), _Step(False), _Step(True)), (True, False, True), (False,) * 3,
        (-2., 0., -1.), 1., 1., True, lag=3,
    )

    def run(sink: LagDiagnostics | None) -> tuple[torch.Tensor, ...]:
        current = torch.tensor([-1., -3.], requires_grad=True)
        loss, report, _ = _batch_report(
            (_Block(episode, (0, 1, 2)),), TrainingBatchLosses(current, torch.empty(0), torch.ones(2)),
            0., options, debug_validation=True, audit_behavior=False,
            advantages_by_episode={0: (1., 0., -1.)}, policy_scales=PolicyScales(1., 1., 0., 0.),
            device=current.device, lag_diagnostics=sink,
        )
        return loss.detach(), report, torch.autograd.grad(loss, current)[0]

    for observed, baseline in zip(run(stats), run(None), strict=True):
        assert torch.equal(observed, baseline)
    bucket = stats.summary()["3"]
    assert isinstance(bucket, dict)
    assert bucket["decision_count"] == 2
    assert bucket["cispo_clip_fraction"] == .5
    assert bucket["ppo_would_drop_fraction"] is None
