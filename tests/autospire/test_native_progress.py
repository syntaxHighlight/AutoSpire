"""Check remaining-progress-v1 against the standard single-player routes."""

import pytest

from autospire.rollouts.trajectory import ArchiveOutcome, ArchiveScoreTarget, LiveArchiveError, NativeMilestones, native_score


@pytest.mark.parametrize(("ascension", "result", "progress", "points"), [
    (9, "victory", NativeMilestones((16, 16, 15), (1, 1, 1)), 153),
    (10, "defeat", NativeMilestones((16, 16, 16), (1, 1, 1)), 156),
    (10, "victory", NativeMilestones((16, 16, 16), (1, 1, 2)), 186),
])
def test_boss_victory_scores_independently_of_travel(
    ascension: int, result: str, progress: NativeMilestones, points: int,
) -> None:
    outcome = ArchiveOutcome(result, f"run_ended_{result}")
    assert native_score(ArchiveScoreTarget.REMAINING_PROGRESS, outcome, progress, ascension) == points / 191


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_credit_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    outcome = ArchiveOutcome("victory", "run_ended_victory")
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_score(ArchiveScoreTarget.REMAINING_PROGRESS, outcome, progress, ascension)
