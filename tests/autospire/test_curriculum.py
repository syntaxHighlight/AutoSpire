"""Smooth adjacent-ascension curriculum, cooldown, health backoff, and JSON persistence."""

import json
from collections import Counter
from pathlib import Path

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training.curriculum import CurriculumState, merge_cascade_decision
from autospire.training.rloo_math import CurriculumObservation


def _configuration(*characters: str, **settings: JSONValue) -> TrainingConfig:
    return TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutCharacters": list(characters or ("Ironclad",)),
        "curriculum": settings,
        "evaluation": {"everyRounds": 2, "seeds": {"prefix": "held-out", "count": 20}},
    })


def _obs(level: int, wins: int = 2, count: int = 4, character: str = "Ironclad") -> CurriculumObservation:
    return CurriculumObservation(character, level, wins, count)


def _report(level: int = 0, wins: int = 11, character: str = "Ironclad", **overrides: JSONValue) -> JSONObject:
    return {
        "character": character,
        "target_ascension": level,
        "greedy": True,
        "wins": wins,
        "attempts": 20,
        "verified_terminal_runs": 20,
        **overrides,
    }


def test_normal_smooth_quotas_and_edge_collapsing() -> None:
    # Mid-level (A5): exact 55% frontier / 20% f-1 / 15% f+1 / 10% retention (over A0..A3).
    state = CurriculumState.initial(_configuration("Ironclad", initialAscension=5))
    counts = Counter(t.ascension for t in state.targets(1, 100))
    assert counts[5] == 55
    assert counts[4] == 20
    assert counts[6] == 15
    assert sum(counts[lv] for lv in range(4)) == 10

    # At A0: previous + retention fold into frontier -> 85% A0 / 15% A1.
    a0 = CurriculumState.initial(_configuration("Ironclad", initialAscension=0))
    assert Counter(t.ascension for t in a0.targets(1, 100)) == {0: 85, 1: 15}

    # At A10 (maxAscension): preview folds into frontier -> 70% A10 / 20% A9 / 10% retention.
    a10 = CurriculumState.initial(_configuration("Ironclad", initialAscension=10))
    c10 = Counter(t.ascension for t in a10.targets(1, 100))
    assert c10[10] == 70 and c10[9] == 20 and sum(c10[lv] for lv in range(9)) == 10

    # Role rotation across rounds is stateless and matches concatenated per-round targets.
    multi = CurriculumState.initial(_configuration("Silent", "Defect", "Ironclad", initialAscension=5))
    full = multi.targets(1, 240)
    assert full == tuple(t for r in range(1, 31) for t in multi.targets(r, 8))
    assert [t.character for t in full] == ["Silent", "Defect", "Ironclad"] * 80


def test_promotion_needs_only_greedy_win_rate_and_activates_cooldown_quotas() -> None:
    config = _configuration("Ironclad", "Silent", initialAscension=4, cooldownRounds=32)
    state = CurriculumState.initial(config)

    # No Critic EV / BSS required: two greedy passes >= 55% promote Ironclad cleanly.
    s1, r1 = state.advance([_report(4, 12, "Ironclad"), _report(4, 10, "Silent")], round_index=64)
    assert [(row["passed"], row["consecutive_passes"]) for row in r1] == [(True, 1), (False, 0)]
    assert r1[1]["reasons"] == ["win_rate"]

    s2, r2 = s1.advance([_report(4, 13, "Ironclad"), _report(4, 12, "Silent")], round_index=128)
    assert s2.evaluation_targets() == (RunTarget("Ironclad", 5), RunTarget("Silent", 4))
    assert r2[0]["promoted"] is True and r2[0]["promoted_round"] == 128

    # Within cooldownRounds=32 (round 129..160), Ironclad gets 45/40/5/10 quotas; after (round 161), back to 55/20/15/10.
    cool_counts = Counter(t.ascension for t in s2.targets(129, 200) if t.character == "Ironclad")
    assert cool_counts[5] == 45 and cool_counts[4] == 40 and cool_counts[6] == 5
    assert sum(cool_counts[lv] for lv in range(4)) == 10

    post_counts = Counter(t.ascension for t in s2.targets(161, 200) if t.character == "Ironclad")
    assert post_counts[5] == 55 and post_counts[4] == 20 and post_counts[6] == 15


def test_health_backoff_triggers_on_sampling_collapse_or_eval_drop_and_recovers() -> None:
    config = _configuration(
        "Defect", initialAscension=10, backoffWinRate=0.10, backoffRecoveryWinRate=0.18,
        backoffEvalDrop=0.25, backoffMinVerified=64,
    )
    state = CurriculumState.initial(config)

    # 1. Sampling collapse: 64 verified A10 runs with 4 wins (6.25% < 10%) triggers backoff (35% A10 / 55% A9 / 10% ret).
    collapsed = state.observe([_obs(10, wins=0, count=2, character="Defect")] * 30 + [_obs(10, wins=2, count=2, character="Defect")] * 2)
    c_back = Counter(t.ascension for t in collapsed.targets(1, 100))
    assert c_back[10] == 35 and c_back[9] == 55 and sum(c_back[lv] for lv in range(9)) == 10

    # Recovery: pushing recent window above 18% clears backoff back to A10 normal (70/20/10).
    recovered = collapsed.observe([_obs(10, wins=1, count=2, character="Defect")] * 64)
    c_rec = Counter(t.ascension for t in recovered.targets(1, 100))
    assert c_rec[10] == 70 and c_rec[9] == 20 and sum(c_rec[lv] for lv in range(9)) == 10

    # 2. Eval drop: peak 50% (10/20) -> drop to 15% (3/20, drop=35pp > 25pp) triggers backoff.
    s1, r1 = state.advance([_report(10, 10, "Defect")], round_index=64)
    assert r1[0]["peak_eval_win_rate"] == pytest.approx(0.50) and r1[0]["in_backoff"] is False
    s2, r2 = s1.advance([_report(10, 3, "Defect")], round_index=128)
    assert r2[0]["in_backoff"] is True
    c_eval_back = Counter(t.ascension for t in s2.targets(129, 100))
    assert c_eval_back[10] == 35 and c_eval_back[9] == 55

    # Eval-drop backoff must NOT be prematurely cleared by subsequent training rollout observe()
    # even when rolling training win rate >= 0.18; only a recovered greedy evaluation clears it.
    s2_obs = s2.observe([_obs(10, wins=1, count=2, character="Defect")] * 64)
    c_still_back = Counter(t.ascension for t in s2_obs.targets(130, 100))
    assert c_still_back[10] == 35 and c_still_back[9] == 55
    # JSON round-trip preserves eval_backoff cleanly.
    s2_restored = CurriculumState.from_json(config, json.loads(json.dumps(s2_obs.to_json())))
    assert Counter(t.ascension for t in s2_restored.targets(130, 100))[10] == 35
    # Greedy eval recovery back to 40% (drop = 10pp <= 25pp, >= 18%) clears eval_backoff.
    s3, r3 = s2_restored.advance([_report(10, 8, "Defect")], round_index=192)
    assert r3[0]["in_backoff"] is False
    c_eval_rec = Counter(t.ascension for t in s3.targets(193, 100))
    assert c_eval_rec[10] == 70 and c_eval_rec[9] == 20


def test_force_promotion_cascade_and_json_roundtrip() -> None:
    config = _configuration("Ironclad", "Silent", initialAscension=0, consecutivePasses=2, forcePromotionWinRate=0.85)
    state = CurriculumState.initial(config)
    s1, r1 = state.advance([_report(0, 18, "Ironclad"), _report(0, 12, "Silent")], round_index=0)
    assert s1.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    assert r1[0]["forced_by_win_rate"] is True and r1[1]["consecutive_passes"] == 1

    # Cascade only Ironclad at A1 (14/20 = 70% < 85%); Silent keeps its pass streak.
    s2, r2 = s1.advance([_report(1, 14, "Ironclad")], characters=["Ironclad"], round_index=0)
    assert s2.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    merged = merge_cascade_decision([r1[0], r2[0]])
    assert merged["ascension"] == 0 and merged["next_ascension"] == 1
    assert merged["promoted"] is True and merged["forced_by_win_rate"] is True
    assert isinstance(merged["cascade"], list) and len(merged["cascade"]) == 2

    # Serialization round-trip preserves exact state, cooldown, backoff, and future targets.
    observed = s2.observe([_obs(1, wins=1, count=1, character="Ironclad"), _obs(0, wins=2, count=2, character="Silent")])
    saved = json.loads(json.dumps(observed.to_json(), allow_nan=False))
    restored = CurriculumState.from_json(config, saved)
    assert restored == observed
    assert restored.targets(10, 60) == observed.targets(10, 60)


@pytest.mark.parametrize(("reports", "reason"), [
    ([], "incomplete_evaluation"),
    ([_report(0, 19, verified_terminal_runs=19)], "incomplete_evaluation"),
    ([_report(0, 19, attempts=19, verified_terminal_runs=19)], "incomplete_evaluation"),
    ([_report(0, 20, greedy=False)], "non_greedy"),
    ([_report(1, 20)], "incomplete_evaluation"),
    ([_report(0, 10)], "win_rate"),
])
def test_failed_period_breaks_streak(reports: list[JSONObject], reason: str) -> None:
    state = CurriculumState.initial(_configuration())
    state, _ = state.advance([_report(0, 12)], round_index=2)
    failed, rows = state.advance(reports, round_index=4)
    assert rows[0]["reasons"] == [reason]
    assert not rows[0]["passed"] and rows[0]["consecutive_passes"] == 0


@pytest.mark.parametrize(("key", "bad"), [
    ("ascension", 11),
    ("passes", 2),
    ("passes", True),
    ("outcomes", [[], []]),
    ("outcomes", [[{"verified": 2, "wins": 3}]]),
    ("outcomes", [[{"verified": 1, "wins": 0}] * 65]),
    ("outcomes", [[{"verified": 0, "wins": 0}]]),
    ("in_backoff", "yes"),
    ("peak_eval_win_rate", 1.5),
    ("promoted_round", -1),
])
def test_restore_rejects_invalid_progress(key: str, bad: JSONValue) -> None:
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


def test_budget_exhausted_evaluation_counts_as_defeat_not_incomplete() -> None:
    state = CurriculumState.initial(_configuration())
    # 13 wins, 19 terminal + 1 budget_exhausted = 20 attempts -> complete with 13/20 = 65% win rate
    state, r1 = state.advance([_report(0, 13, verified_terminal_runs=19, budget_exhausted=1)], round_index=2)
    assert r1[0]["reasons"] == []
    assert r1[0]["passed"] is True
    assert r1[0]["win_rate"] == pytest.approx(13 / 20)
    assert r1[0]["consecutive_passes"] == 1
    # 11 wins, 19 terminal + 1 budget_exhausted = 20 attempts -> 11/20 = 55% (passes promotion threshold)
    state, r2 = state.advance([_report(0, 11, verified_terminal_runs=19, budget_exhausted=1)], round_index=4)
    assert r2[0]["reasons"] == []
    assert r2[0]["promoted"] is True
    assert r2[0]["next_ascension"] == 1
    # Missing engine run (18 terminal + 1 budget < 20) still fails as incomplete_evaluation
    _, r3 = state.advance([_report(1, 15, verified_terminal_runs=18, budget_exhausted=1)], round_index=6)
    assert r3[0]["reasons"] == ["incomplete_evaluation"]
    assert r3[0]["passed"] is False
