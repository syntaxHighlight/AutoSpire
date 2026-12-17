from dataclasses import dataclass
from math import sqrt
from statistics import mean, pstdev

import pytest

from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import CriticCreditResult, CriticCreditStep
from autospire.training.rloo_math import CriticEpisodeData, PreparedEpisode


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    targets: tuple[float, ...] = ()


def _episode(
    credit: tuple[CriticCreditStep, ...], choices: tuple[bool, ...], reward: float, bootstrap: float | None = None,
) -> PreparedEpisode[_Step]:
    returns = tuple(reward + (bootstrap or 0.0) - step.score_before for step in credit)
    data = CriticEpisodeData((), credit, reward, returns, bootstrap)
    return PreparedEpisode(
        0, tuple(_Step(choice) for choice in choices), choices, (False,) * len(choices), (), 0.0, 1.0, True, data,
    )


def test_gae_moments_pool_choices_but_critic_observes_forced_steps() -> None:
    stats = CreditDiagnostics()
    assert stats.summary() == {}
    combat = CriticCreditStep(0.2, True)
    segment = _episode((combat, combat), (True, False), 0.6, bootstrap=0.3)
    stats.add(segment, (0.6, 0.5), CriticCreditResult((0.1, 0.2), (0.7, 0.7)))
    terminal = _episode((combat,), (True,), 0.8)
    stats.add(terminal, (0.9,), CriticCreditResult((-0.3,), (0.6,)))

    row = stats.summary()["combat"]
    assert isinstance(row, dict)
    assert row["decision_count"] == 2
    assert row["gae_rms"] == pytest.approx(sqrt((0.1 ** 2 + 0.3 ** 2) / 2))
    assert row["critic_count"] == 3
    assert row["critic_prediction_mean"] == pytest.approx(mean([0.6, 0.5, 0.9]))
    assert row["critic_prediction_std"] == pytest.approx(pstdev([0.6, 0.5, 0.9]))
    assert row["critic_target_mean"] == pytest.approx(mean([0.7, 0.7, 0.6]))
    assert row["critic_target_std"] == pytest.approx(pstdev([0.7, 0.7, 0.6]))
    assert row["critic_bias"] == pytest.approx(0.0)
    assert row["critic_mae"] == pytest.approx(0.2)
    empty = stats.summary()["between_combat"]
    assert isinstance(empty, dict)
    assert empty["decision_count"] == 0
    assert empty["critic_mae"] is empty["gae_rms"] is None


def test_progress_ev_uses_bootstrapped_segment_returns() -> None:
    stats = CreditDiagnostics()
    score = 0.6
    for bootstrap in (0.1, 0.2):
        steps = (CriticCreditStep(0.05, False),)
        ep = _episode(steps, (True,), score, bootstrap)
        prediction = score + bootstrap - 0.05
        stats.add(ep, (prediction,), CriticCreditResult((0.0,), (prediction,)))
    progress = stats.summary()["by_progress"]
    assert isinstance(progress, dict)
    assert progress["5-15%"] == {"critic_count": 2, "critic_explained_variance": 1.0}
    assert progress["0-5%"] == {"critic_count": 0, "critic_explained_variance": None}
