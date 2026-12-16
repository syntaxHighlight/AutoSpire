from dataclasses import dataclass
from math import sqrt
from statistics import correlation, mean, pstdev

import pytest

from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import CriticCreditResult, CriticCreditStep, critic_credit_and_targets
from autospire.training.rloo_math import CriticEpisodeData, PreparedEpisode, RLOOOptions


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    targets: tuple[float, ...] = ()


def _episode(
    credit: tuple[CriticCreditStep, ...], choices: tuple[bool, ...], reward: float, r: float, *,
    masked: bool = False, tied: bool = False,
) -> PreparedEpisode[_Step]:
    data = CriticEpisodeData((), credit, reward, tuple(reward - step.score_before for step in credit))
    return PreparedEpisode(
        0, tuple(_Step(choice) for choice in choices), (False,) * len(choices) if masked else choices,
        (False,) * len(choices), (), r, 0.5, not masked, data, tied_group=tied,
    )


def test_round_moments_pool_unequal_episodes_and_ignore_zero_sign_pairs() -> None:
    stats = CreditDiagnostics()
    options = RLOOOptions(critic_value_weight=1.0, combat_credit_weight=0.5)
    for r, gae, values, tied in (
        (0.5, (-0.25, -0.5), (0.6, 0.5), False),
        (-0.25, (-0.25,), (0.9,), False),
        (0.0, (0.5,), (0.2,), True),
        (0.25, (0.0,), (0.7,), False),
    ):
        credit = (CriticCreditStep(0.2, True),) * len(gae)
        episode = _episode(credit, (True,) * len(gae), 1.0, r, tied=tied)
        plan = CriticCreditResult(tuple((r + g) / 2 for g in gae), (), gae)
        stats.add(episode, values, plan, options)

    row = stats.summary()["combat"]
    assert isinstance(row, dict)
    rloo = [0.5, 0.5, -0.25, 0.0, 0.25]
    g = [-0.25, -0.5, -0.25, 0.5, 0]
    v = [0.6, 0.5, 0.9, 0.2, 0.7]
    m = [0.8 - x for x in v]
    a = [0.125, 0, -0.25, 0.25, 0.125]

    def rms(xs: list[float]) -> float:
        return sqrt(mean(x * x for x in xs))

    assert row["decision_count"] == 5
    assert row["rloo_rms"] == pytest.approx(rms(rloo))
    assert row["mc_rms"] == pytest.approx(rms(m))
    assert row["gae_rms"] == pytest.approx(rms(g))
    assert row["mixed_rms"] == pytest.approx(rms(a))
    assert row["bootstrap_delta_rms"] == pytest.approx(rms([x - y for x, y in zip(g, m, strict=True)]))
    assert row["rloo_gae_rms_ratio"] == pytest.approx(rms(rloo) / rms(g))
    assert row["rloo_mc_corr"] == pytest.approx(correlation(rloo, m))
    assert row["rloo_gae_corr"] == pytest.approx(correlation(rloo, g))
    assert row["mc_gae_corr"] == pytest.approx(correlation(m, g))
    assert row["rloo_gae_conflict_fraction"] == pytest.approx(2 / 3)
    assert row["mixed_gae_conflict_fraction"] == pytest.approx(1 / 3)
    assert row["gae_reversed_mass_fraction"] == pytest.approx(1 / 6)
    assert row["tied_mixed_abs_mass_fraction"] == pytest.approx(1 / 3)
    assert row["tied_gae_rms"] == 0.5
    assert row["critic_prediction_mean"] == pytest.approx(mean(v))
    assert row["critic_prediction_std"] == pytest.approx(pstdev(v))
    assert row["critic_target_mean"] == pytest.approx(0.8)
    assert row["critic_target_std"] == 0
    assert row["critic_bias"] == pytest.approx(-mean(m))
    assert row["critic_mae"] == pytest.approx(mean(map(abs, m)))
    empty = stats.summary()["between_combat"]
    assert isinstance(empty, dict)
    assert empty["decision_count"] == 0
    assert empty["critic_mae"] is empty["gae_rms"] is empty["rloo_gae_rms_ratio"] is None


def test_warmup_observes_unmixed_vtrace_even_when_actor_is_masked() -> None:
    options = RLOOOptions(critic_value_weight=1.0, critic_credit_weight=0.5, critic_warmup_rounds=1).for_round(1)
    steps = (CriticCreditStep(0.1, True, 1), CriticCreditStep(0.15, True, 1), CriticCreditStep(0.25, False, 1))
    values = (0.3, 0.4, 0.5)
    episode = _episode(steps, (True, False, True), 0.8, 0.0, tied=True, masked=True)
    plan = critic_credit_and_targets(
        steps, values, score=0.8, group_advantage=0.0, combat_lambda=0.95, between_combat_lambda=0.9,
        credit_weight=options.critic_credit_weight, ratios=(0.2, 0.5, 0.1),
    )
    stats = CreditDiagnostics()
    stats.add(episode, values, plan, options)
    combat = stats.summary()["combat"]
    between = stats.summary()["between_combat"]
    assert isinstance(combat, dict) and isinstance(between, dict)
    assert combat["effective_credit_weight"] == combat["mixed_rms"] == 0
    assert combat["decision_count"] == 1
    assert combat["critic_count"] == 2
    assert combat["gae_rms"] == pytest.approx(0.245)
    assert combat["mc_rms"] == pytest.approx(0.4)
    assert between["gae_rms"] == pytest.approx(0.05)
    assert combat["mixed_gae_conflict_fraction"] is combat["rloo_gae_conflict_fraction"] is None
    assert combat["rloo_gae_corr"] is combat["mc_gae_corr"] is combat["tied_mixed_abs_mass_fraction"] is None
    assert plan.advantages == (0, 0, 0)
    assert plan.value_targets == pytest.approx((0.349, 0.5, 0.55))


def test_progress_ev_and_length_use_distinct_populations() -> None:
    stats = CreditDiagnostics()
    for n, score, r in ((128, 0.6, 0.25), (129, 0.8, -0.25)):
        steps = (CriticCreditStep(0.05, True),) * n
        ep = _episode(steps, (True,) + (False,) * (n - 1), score, r)
        stats.add(ep, (score - 0.05,) * n, CriticCreditResult((r,) * n, (0.,) * n, (0.,) * n), RLOOOptions())
    report = stats.summary()
    assert report["by_progress"]["5-15%"] == {"critic_count": 257, "critic_explained_variance": 1.0}
    assert report["by_progress"]["0-5%"]["critic_explained_variance"] is None
    for key in ("1-128", "129-256"):
        assert report["by_length"][key]["decision_count"] == 1
        assert report["by_length"][key]["mixed_rms"] == 0.25
