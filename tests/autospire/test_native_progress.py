"""Check smooth progress and per-act floor fractions."""

import pytest

from autospire.rollouts.trajectory import (
    PROGRESS_MAX_POINTS_ASCENSION_10,
    PROGRESS_MAX_POINTS_STANDARD,
    LiveArchiveError,
    NativeMilestones,
    act_floor_fractions,
    native_score,
)
from autospire.training.critic_credit import adaptive_value_weights, terminal_return


@pytest.mark.parametrize(("ascension", "progress", "points", "max_points"), [
    (9, NativeMilestones((16, 16, 15), (1, 1, 0)), 26.0 + 39.0 + 30.0, PROGRESS_MAX_POINTS_STANDARD),
    (9, NativeMilestones((16, 16, 15), (1, 1, 1)), 26.0 + 39.0 + 50.0, PROGRESS_MAX_POINTS_STANDARD),
    (10, NativeMilestones((16, 16, 16), (1, 1, 1)), 26.0 + 39.0 + 52.0, PROGRESS_MAX_POINTS_ASCENSION_10),
    (10, NativeMilestones((16, 16, 16), (1, 1, 2)), 26.0 + 39.0 + 72.0, PROGRESS_MAX_POINTS_ASCENSION_10),
])
def test_boss_victory_scores_smoothly_without_cliff(
    ascension: int, progress: NativeMilestones, points: float, max_points: float,
) -> None:
    assert native_score(progress, ascension) == pytest.approx(points / max_points)


def test_terminal_return_rewards_victory_and_efficiency_without_suicide() -> None:
    weights = adaptive_value_weights(0.0, 0.0, 0.0)
    r_loss = terminal_return((True, True, False), (1.0, 1.0, 1.0), 500, 1500, weights, efficiency_penalty=0.03)
    r_win_fast = terminal_return((True, True, True), (1.0, 1.0, 1.0), 400, 1500, weights, efficiency_penalty=0.03)
    r_win_slow = terminal_return((True, True, True), (1.0, 1.0, 1.0), 900, 1500, weights, efficiency_penalty=0.03)
    assert r_win_fast > r_win_slow > r_loss
    f5 = act_floor_fractions(NativeMilestones((5, 0, 0), (0, 0, 0)))
    f6 = act_floor_fractions(NativeMilestones((6, 0, 0), (0, 0, 0)))
    assert terminal_return((False, False, False), f6, 400, 1500, weights) > terminal_return(
        (False, False, False), f5, 100, 1500, weights,
    )


def test_act_floor_fractions_bound_each_act_to_unit_interval() -> None:
    assert act_floor_fractions(NativeMilestones((16, 0, 0), (1, 0, 0))) == (1.0, 0.0, 0.0)
    assert act_floor_fractions(NativeMilestones((16, 16, 15), (1, 1, 1)), victory=True) == (1.0, 1.0, 1.0)
    assert act_floor_fractions(NativeMilestones((8, 0, 0), (0, 0, 0))) == (0.5, 0.0, 0.0)


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_credit_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_score(progress, ascension)
