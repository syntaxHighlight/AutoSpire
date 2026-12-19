"""Check remaining-progress-v1 against the standard single-player routes."""

import pytest

from autospire.rollouts.trajectory import LiveArchiveError, NativeMilestones, native_score


@pytest.mark.parametrize(("ascension", "progress", "points"), [
    (9, NativeMilestones((16, 16, 15), (1, 1, 1)), 153),
    (10, NativeMilestones((16, 16, 16), (1, 1, 1)), 156),
    (10, NativeMilestones((16, 16, 16), (1, 1, 2)), 186),
])
def test_boss_victory_scores_independently_of_travel(
    ascension: int, progress: NativeMilestones, points: int,
) -> None:
    assert native_score(progress, ascension) == points / 191


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_credit_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_score(progress, ascension)
