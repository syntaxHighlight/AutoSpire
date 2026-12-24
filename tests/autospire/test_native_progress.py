"""Check smooth progress, composite return, and per-act progress scores."""

import pytest

from autospire.rollouts.trajectory import (
    PROGRESS_MAX_POINTS_ASCENSION_10,
    PROGRESS_MAX_POINTS_STANDARD,
    LiveArchiveError,
    NativeMilestones,
    act_progress_scores,
    composite_return,
    native_score,
)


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


def test_composite_return_rewards_victory_and_efficiency_without_suicide() -> None:
    pre_boss = native_score(NativeMilestones((16, 16, 15), (1, 1, 0)), 0)
    win_prog = native_score(NativeMilestones((16, 16, 15), (1, 1, 1)), 0)
    assert pre_boss is not None and win_prog is not None
    r_loss = composite_return(pre_boss, False, 500, 1500, victory_weight=0.25, efficiency_penalty=0.03)
    r_win_fast = composite_return(win_prog, True, 400, 1500, victory_weight=0.25, efficiency_penalty=0.03)
    r_win_slow = composite_return(win_prog, True, 900, 1500, victory_weight=0.25, efficiency_penalty=0.03)
    assert r_win_fast > r_win_slow > r_loss
    # One extra Act 1 floor always beats saving 300 decisions (no suicide incentive).
    f5 = native_score(NativeMilestones((5, 0, 0), (0, 0, 0)), 0)
    f6 = native_score(NativeMilestones((6, 0, 0), (0, 0, 0)), 0)
    assert f5 is not None and f6 is not None
    assert composite_return(f6, False, 400, 1500) > composite_return(f5, False, 100, 1500)


def test_act_progress_scores_bound_each_act_to_unit_interval() -> None:
    assert act_progress_scores(NativeMilestones((16, 0, 0), (1, 0, 0)), 0) == (1.0, 0.0, 0.0)
    assert act_progress_scores(NativeMilestones((16, 16, 15), (1, 1, 1)), 0) == (1.0, 1.0, 1.0)
    a10_one_boss = act_progress_scores(NativeMilestones((16, 16, 16), (1, 1, 1)), 10)
    assert a10_one_boss == (1.0, 1.0, pytest.approx(26 / 36))
    assert act_progress_scores(NativeMilestones((16, 16, 16), (1, 1, 2)), 10) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_credit_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_score(progress, ascension)
