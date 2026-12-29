"""Role-balanced assignments, held-out promotion gates and resumable curriculum evidence."""

import json
from collections import Counter
from pathlib import Path

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training.curriculum import CurriculumState
from autospire.training.curriculum_metrics import CriticMoments, CurriculumObservation


def _configuration(*characters: str, **settings: JSONValue) -> TrainingConfig:
    return TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutCharacters": list(characters or ("Ironclad",)),
        "curriculum": settings,
        "evaluation": {"everyRounds": 2, "seeds": {"prefix": "held-out", "count": 20}},
    })


def _group(
    level: int, wins: int = 2, count: int = 4, character: str = "CHARACTER.IRONCLAD",
    critic: CriticMoments | None = None,
) -> CurriculumObservation:
    # Perfect predictions by default.
    return CurriculumObservation(
        RunTarget(character, level), wins, count, CriticMoments(count, wins) if critic is None else critic,
    )


def _report(level: int = 0, wins: int = 11, character: str = "Ironclad", **overrides: JSONValue) -> JSONObject:
    return {
        "character": character, "target_ascension": level, "greedy": True,
        "wins": wins, "attempts": 20, "verified_terminal_runs": 20, **overrides,
    }


def test_roles_rotate_across_rounds_and_uniform_retention_starts_at_zero() -> None:
    config = _configuration("Silent", "Defect", "Ironclad", initialAscension=8, frontierMinFraction=0.9)
    state = CurriculumState.initial(config)
    assert state.evaluation_targets() == (RunTarget("Silent", 8), RunTarget("Defect", 8), RunTarget("Ironclad", 8))
    full = state.targets(1, 240)
    assert full == tuple(target for number in range(1, 31) for target in state.targets(number, 8))
    assert [target.character for target in full] == ["Silent", "Defect", "Ironclad"] * 80
    for name in config.rollout_characters:
        levels = [target.ascension for target in full if target.character == name]
        assert levels.count(8) == 72
        assert levels[9::10] == list(range(8))


def test_weighted_share_includes_current_and_uses_recent_eight_qualifying_groups_per_level() -> None:
    state = CurriculumState.initial(_configuration("Ironclad", "Silent", initialAscension=2, frontierPreviewFraction=0.0))
    observed = state.observe([
        _group(level, wins, 4, name)
        for name, balanced in (("Ironclad", 1), ("Silent", 2))
        for level in range(3)
        for wins in ([2] * 8 + [2 if level == balanced else 0] * 8)
    ])
    assert observed.observe([_group(2, 1, 1)]) == observed
    counts = Counter(observed.targets(1, 4000))
    # Per role, 1400 frontier + 100 each old + 400 weighted by 4p(1-p).
    assert 1400 < counts[RunTarget("Ironclad", 2)] < 1470
    assert counts[RunTarget("Ironclad", 1)] > 380
    assert 100 <= counts[RunTarget("Ironclad", 0)] < 180
    assert counts[RunTarget("Silent", 2)] > 1680


def test_preview_requires_recent_smoothed_success_and_never_uses_history_slots() -> None:
    state = CurriculumState.initial(_configuration(initialAscension=1, frontierMinFraction=0.9))
    few = state.observe([_group(1)] * 3)
    assert all(target.ascension != 2 for target in few.targets(1, 100))
    below = few.observe([_group(1, 0)] * 8)
    assert all(target.ascension != 2 for target in below.targets(1, 100))
    enabled = below.observe([_group(1)] * 8)
    targets = enabled.targets(1, 100)
    assert Counter(t.ascension for t in targets) == {0: 10, 1: 81, 2: 9}
    assert all(target.ascension == 0 for target in targets[9::10])
    assert tuple(enabled.targets(r, 1)[0] for r in range(1, 101)) == targets

    zero = CurriculumState.initial(_configuration()).observe([_group(0)] * 4)
    assert Counter(t.ascension for t in zero.targets(1, 100)) == {0: 90, 1: 10}
    capped = CurriculumState.initial(_configuration(maxAscension=0)).observe([_group(0)] * 4)
    assert set(capped.targets(1, 100)) == {RunTarget("Ironclad", 0)}


def test_promotion_is_per_character_requires_two_full_periods_and_resets_critic() -> None:
    config = _configuration("Ironclad", "Silent", initialAscension=8)
    state = CurriculumState.initial(config)
    groups = [_group(8), _group(8, character="Silent")]
    first, rows = state.observe(groups).advance([_report(8, 10, "Silent"), _report(8, 11, "CHARACTER.IRONCLAD")])
    assert first.evaluation_targets() == state.evaluation_targets()
    assert [(row["passed"], row["consecutive_passes"]) for row in rows] == [(True, 1), (False, 0)]
    assert rows[1]["reasons"] == ["win_rate"]
    second, rows = first.observe(groups).advance([_report(8, 20), _report(8, 12, "Silent")])
    assert second.evaluation_targets() == (RunTarget("Ironclad", 9), RunTarget("Silent", 8))
    assert rows[0]["promoted"] is True
    assert rows[0]["ascension"] == 8 and rows[0]["next_ascension"] == 9
    assert rows[0]["consecutive_passes"] == 2 and rows[1]["consecutive_passes"] == 1
    assert rows[0]["critic_runs"] == 4
    third, rows = second.advance([_report(9, 12), _report(8, 12, "Silent")])
    assert third.evaluation_targets() == second.evaluation_targets()
    assert [row["reasons"] for row in rows] == [["missing_critic"], ["missing_critic"]]
    assert [row["consecutive_passes"] for row in rows] == [0, 0]


def test_high_win_rate_forces_promotion_despite_critic_gate() -> None:
    from autospire.training.curriculum import merge_cascade_decision

    # Default consecutivePasses=2: >= 0.85 bypasses BOTH consecutivePasses and Critic EV/BSS in a single pass.
    config = _configuration(initialAscension=0, consecutivePasses=2, forcePromotionWinRate=0.85)
    state = CurriculumState.initial(config)
    # 80% (16/20) without Critic still fails Critic gate.
    blocked, rows = state.advance([_report(0, 16)])
    assert blocked.evaluation_targets() == (RunTarget("Ironclad", 0),)
    assert rows[0]["reasons"] == ["missing_critic"]
    assert rows[0]["forced_by_win_rate"] is False
    # 85% (17/20) with complete greedy eval bypasses consecutivePasses=2 and Critic gate immediately.
    promoted, rows = state.advance([_report(0, 17)])
    assert promoted.evaluation_targets() == (RunTarget("Ironclad", 1),)
    assert rows[0]["promoted"] is True
    assert rows[0]["forced_by_win_rate"] is True
    assert rows[0]["consecutive_passes"] == 2
    assert rows[0]["reasons"] == []
    # Incomplete eval cannot force promotion even at 100% win rate.
    incomplete, rows = state.advance([_report(0, 19, verified_terminal_runs=19)])
    assert incomplete.evaluation_targets() == (RunTarget("Ironclad", 0),)
    assert rows[0]["reasons"] == ["incomplete_evaluation", "missing_critic"]
    assert rows[0]["forced_by_win_rate"] is False

    # Character-subset advance leaves stopped characters untouched and merges cascade steps cleanly.
    multi_cfg = _configuration("Ironclad", "Silent", initialAscension=0, consecutivePasses=2)
    multi = CurriculumState.initial(multi_cfg)
    s1, r1 = multi.observe([_group(0), _group(0, character="Silent")]).advance([
        _report(0, 18, "Ironclad"), _report(0, 12, "Silent"),
    ])
    assert s1.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    assert r1[0]["forced_by_win_rate"] is True and r1[1]["passed"] is True and r1[1]["consecutive_passes"] == 1
    # Cascade only Ironclad at A1 (14/20 = 70% < 85% -> stops at A1); Silent retains consecutive_passes=1.
    s2, r2 = s1.advance([_report(1, 14, "Ironclad")], characters=["Ironclad"])
    assert s2.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    assert len(r2) == 1 and r2[0]["promoted"] is False
    assert s2.to_json()["progress"]["Silent"]["passes"] == 1  # type: ignore[index]
    merged = merge_cascade_decision([r1[0], r2[0]])
    assert merged["ascension"] == 0 and merged["next_ascension"] == 1
    assert merged["promoted"] is True and merged["forced_by_win_rate"] is True
    assert merged["win_rate"] == pytest.approx(14 / 20)
    assert isinstance(merged["cascade"], list) and len(merged["cascade"]) == 2


@pytest.mark.parametrize(("groups", "reports", "reason"), [
    ([_group(0)], [], "incomplete_evaluation"),
    ([_group(0)], [_report(0, 19, verified_terminal_runs=19)], "incomplete_evaluation"),
    ([_group(0)], [_report(0, 19, attempts=19, verified_terminal_runs=19)], "incomplete_evaluation"),
    ([_group(0)], [_report(0, 20, greedy=False)], "non_greedy"),
    ([_group(0)], [_report(1, 20)], "incomplete_evaluation"),
    ([_group(0)], [_report(0, 10)], "win_rate"),
    ([_group(0, 4)], [_report()], "single_class"),
    ([_group(0, 0)], [_report()], "single_class"),
    ([_group(0, critic=CriticMoments())], [_report()], "missing_critic"),
    ([_group(0, critic=CriticMoments(4, 2, 0.0, 0.90))], [_report()], "critic_ev"),
    # Constant positive bias can pass EV but fail BSS.
    ([_group(0, critic=CriticMoments(4, 2, 1.0, 1.0))], [_report()], "critic_bss"),
])
def test_failed_period_breaks_streak_without_pooling(
    groups: list[CurriculumObservation], reports: list[JSONObject], reason: str,
) -> None:
    state = CurriculumState.initial(_configuration())
    state, _ = state.observe([_group(0)]).advance([_report(0, 12)])
    failed, rows = state.observe(groups).advance(reports)
    assert rows[0]["reasons"] == [reason]
    assert not rows[0]["passed"] and rows[0]["consecutive_passes"] == 0
    restarted, rows = failed.observe([_group(0)]).advance([_report(0, 12)])
    assert restarted.evaluation_targets() == (RunTarget("Ironclad", 0),)
    assert rows[0]["consecutive_passes"] == 1


def test_critic_uses_entire_current_period_and_preview_is_diagnostic_only() -> None:
    config = _configuration(initialAscension=1, consecutivePasses=1, maxAscension=2)
    state = CurriculumState.initial(config)
    preview = [_group(2)] * 8
    only_preview, rows = state.observe([_group(0), *preview]).advance([_report(1)])
    expected = state.observe([_group(0)])
    assert only_preview.evaluation_targets() == expected.evaluation_targets()
    assert only_preview._characters[0].outcomes == expected._characters[0].outcomes
    assert only_preview._characters[0].critic == CriticMoments()
    assert only_preview._characters[0].preview == CriticMoments()
    assert len(only_preview._characters[0].preview_outcomes) == 8
    assert rows[0]["critic_runs"] == 0
    assert rows[0]["preview_runs"] == 32
    assert rows[0]["preview_ev"] == rows[0]["preview_bss"] == 1
    # Losing groups and winning groups are individually single-class. Both
    # count in the period even though the eight most recent groups are all wins.
    evidence = [_group(1, 0), *[_group(1, 4)] * 8, _group(2, critic=CriticMoments(4, 2, 0.0, 4.0))]
    promoted, rows = state.observe(evidence).advance([_report(1)])
    assert promoted.evaluation_targets() == (RunTarget("Ironclad", 2),)
    assert rows[0]["critic_runs"] == 36
    assert rows[0]["critic_ev"] == rows[0]["critic_bss"] == 1
    assert rows[0]["preview_ev"] == rows[0]["preview_bss"] == -3
    capped, rows = promoted.observe([_group(2)]).advance([_report(2)])
    assert capped.evaluation_targets() == promoted.evaluation_targets()
    assert rows[0]["reasons"] == ["max_ascension"]
    assert rows[0]["consecutive_passes"] == 0


def test_preview_includes_smoothed_threshold_and_ignores_preview_and_old_results() -> None:
    state = CurriculumState.initial(_configuration(initialAscension=2, retentionFraction=0.30))
    # Six / eighteen becomes exactly 35% with the two pseudo-counts.
    eligible = state.observe([_group(2, 1, 3)] * 6)
    ineligible = state.observe([_group(2, 1, 3)] * 5 + [_group(2, 0, 3)])
    expected = eligible.targets(1, 100)
    assert sum(t.ascension == 3 for t in expected) == 7
    assert all(t.ascension != 3 for t in ineligible.targets(1, 100))
    assert eligible.observe([_group(3, 0)] * 8).targets(1, 100) == expected
    assert all(t.ascension != 3 for t in ineligible.observe([_group(0, 4)] * 8).targets(1, 100))


def test_weighted_draws_of_the_current_level_also_receive_preview() -> None:
    # A1 and A0 have the same smoothed win rate. Among 10,000 assignments,
    # 1,000 are guaranteed A1 and about half of 9,000 weighted draws land on A1.
    def draw(preview: float) -> tuple[RunTarget, ...]:
        config = _configuration(
            initialAscension=1, frontierMinFraction=0.1, retentionFraction=0, frontierPreviewFraction=preview,
        )
        return CurriculumState.initial(config).observe([_group(1)] * 4).targets(1, 10_000)

    plain = draw(0.0)
    enabled = draw(0.1)
    assert sum(t.ascension == 2 for t in enabled[::10]) == 100
    assert 480 < sum(t.ascension == 2 for t in enabled) < 620
    assert [t.ascension == 0 for t in enabled] == [t.ascension == 0 for t in plain]


def test_inclusive_ev_gate_and_resume_mid_period_preserve_sampling_and_promotion() -> None:
    config = _configuration(initialAscension=8)
    state = CurriculumState.initial(config)
    at_threshold = _group(8, critic=CriticMoments(4, 2, 0, 0.85))
    first, rows = state.observe([at_threshold]).advance([_report(8)])
    assert rows[0]["critic_ev"] == pytest.approx(0.15)
    assert rows[0]["consecutive_passes"] == 1
    current = first.observe([_group(0), _group(8), _group(9), _group(8)])
    saved = json.loads(json.dumps(current.to_json(), allow_nan=False))
    restored = CurriculumState.from_json(config, saved)
    assert restored == current
    assert restored.targets(19, 96) == current.targets(19, 96)
    promoted, events = restored.advance([_report(8)])
    assert (promoted, events) == current.advance([_report(8)])
    assert promoted.evaluation_targets() == (RunTarget("Ironclad", 9),)
    assert events[0]["critic_runs"] == 8 and events[0]["preview_runs"] == 4
    _, events = promoted.advance([_report(9)])
    assert events[0]["critic_runs"] == 0 and events[0]["consecutive_passes"] == 0


@pytest.mark.parametrize(("key", "bad"), [
    ("ascension", 11), ("passes", 2), ("passes", True), ("preview", None),
    ("outcomes", [[], []]), ("outcomes", [[{"verified": 2, "wins": 3}]]),
    ("outcomes", [[{"verified": 2, "wins": 1}] * 9]), ("outcomes", [[{"verified": 1, "wins": 0}]]),
])
def test_restore_rejects_invalid_progress_or_qualification_history(key: str, bad: JSONValue) -> None:
    config = _configuration()
    data = CurriculumState.initial(config).to_json()
    progress = json_object(data["progress"], "progress")
    json_object(progress["Ironclad"], "Ironclad")[key] = bad
    with pytest.raises(ValueError):
        CurriculumState.from_json(config, data)


def test_restore_rejects_changed_characters() -> None:
    data = CurriculumState.initial(_configuration("Defect")).to_json()
    with pytest.raises(ValueError, match="characters"):
        CurriculumState.from_json(_configuration(), data)
