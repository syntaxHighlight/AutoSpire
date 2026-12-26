from collections import Counter
from itertools import pairwise, repeat
from pathlib import Path

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.json_types import JSONValue, json_object
from autospire.training.curriculum import (
    BlockedPromotion,
    CurriculumObservation,
    CurriculumState,
    _clamped_softmax,
)


def _configuration(**overrides: JSONValue) -> TrainingConfig:
    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    fields.update(overrides)
    return TrainingConfig.from_json(fields)


def test_fixed_training_rotates_all_eight_groups_without_changing_the_ascension() -> None:
    state = CurriculumState.initial(_configuration(
        groupSize=8, groupsPerRound=8, rolloutCharacters=["Ironclad", "Silent", "Defect"],
    ))
    ironclad, silent, defect = state.evaluation_targets()
    assert (ironclad, silent, defect) == (RunTarget("Ironclad", 0), RunTarget("Silent", 0), RunTarget("Defect", 0))
    assert state.targets(1, 8) == (ironclad, silent, defect, ironclad, silent, defect, ironclad, silent)
    assert state.targets(2, 8) == (defect, ironclad, silent, defect, ironclad, silent, defect, ironclad)
    assert state.targets(3, 8) == (silent, defect, ironclad, silent, defect, ironclad, silent, defect)


def test_curriculum_needs_consecutive_complete_panel_passes_at_each_level_and_is_independent() -> None:
    state = CurriculumState.initial(_configuration(
        rolloutCharacters=["Ironclad", "Silent"], curriculum={"maxAscension": 2, "promotionWinRate": 0.5},
    ))
    passed = (1, 2, 2)
    lost = (0, 2, 2)
    incomplete = (1, 1, 2)
    too_short = (1, 1, 1)
    states = [state]
    for ironclad, silent in [
        (passed, lost), (passed, passed), (passed, too_short), (incomplete, passed),
        (passed, passed), (passed, passed), (passed, passed), (passed, passed),
    ]:
        states.append(states[-1].advance({"Ironclad": ironclad, "Silent": silent}))
    assert [tuple(target.ascension for target in step.evaluation_targets()) for step in states] == [
        (0, 0), (0, 0), (1, 0), (1, 0), (1, 1), (2, 1), (2, 2), (2, 2), (2, 2),
    ]
    assert states[-1].advance({}).evaluation_targets() == states[-1].evaluation_targets()


def test_curriculum_retains_an_even_rotation_of_earlier_levels_per_character() -> None:
    engine = {**_configuration().engine.to_json(), "ascension": 2}
    state = CurriculumState.initial(_configuration(
        engine=engine, rolloutCharacters=["Ironclad", "Silent"],
        curriculum={
            "maxAscension": 4, "promotionWinRate": 1, "consecutivePasses": 1,
            "frontierMinFraction": 0.75, "roleExplorationFraction": None,
        },
    ))
    assert state.targets(1, 8) == (RunTarget("Ironclad", 2), RunTarget("Silent", 2)) * 4
    outcomes = {"Ironclad": (2, 2, 2), "Silent": (0, 2, 2)}
    state = state.advance(outcomes).advance(outcomes)
    targets = state.targets(2, 8) + state.targets(3, 8)
    assert Counter(targets) == {
        RunTarget("Ironclad", 4): 6, RunTarget("Ironclad", 2): 1,
        RunTarget("Ironclad", 3): 1, RunTarget("Silent", 2): 8,
    }


def test_curriculum_routes_adaptive_groups_by_recent_outcomes_and_reserves_both_floors() -> None:
    configuration = _configuration(
        groupSize=8, rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"maxAscension": 2, "promotionWinRate": 1, "consecutivePasses": 1, "roleExplorationFraction": None},
    )
    outcomes = {"Ironclad": (2, 2, 2), "Silent": (2, 2, 2)}
    state = CurriculumState.initial(configuration).advance(outcomes).advance(outcomes)
    ironclad_0, ironclad_1, ironclad_2 = (RunTarget("Ironclad", level) for level in range(3))
    silent_0, silent_1, silent_2 = (RunTarget("Silent", level) for level in range(3))
    observations = [("IRONCLAD", 0, 8), ("IRONCLAD", 1, 4), ("IRONCLAD", 2, 0),
                    ("SILENT", 0, 0), ("SILENT", 1, 8), ("SILENT", 2, 4)]
    observed = state.observe(
        CurriculumObservation(RunTarget(f"CHARACTER.{character}", level), wins, 8)
        for character, level, wins in observations
        for _ in range(8)
    )
    counts = Counter(observed.targets(1, 1600))
    assert counts[ironclad_2] >= 400
    assert counts[silent_2] >= 400
    assert all(counts[target] >= 100 for target in (ironclad_0, ironclad_1, silent_0, silent_1))
    assert counts[ironclad_1] > 250
    assert counts[ironclad_0] < 130
    assert counts[silent_2] > 550
    assert observed.evaluation_targets() == state.evaluation_targets()
    resumed = CurriculumState.from_json(configuration, observed.to_json())
    assert resumed == observed
    assert resumed.targets(1, 1600) == observed.targets(1, 1600)


def test_curriculum_only_uses_the_eight_latest_qualifying_groups_and_retains_them_on_promotion() -> None:
    configuration = _configuration(
        curriculum={"maxAscension": 1, "promotionWinRate": 0.5, "roleExplorationFraction": None},
    )
    outcomes = {"Ironclad": (1, 2, 2)}
    state = CurriculumState.initial(configuration).advance(outcomes)
    native = RunTarget("CHARACTER.IRONCLAD", 0)
    recent = [CurriculumObservation(native, 1, 2)] * 8
    current = state.observe(recent)
    unqualified = CurriculumObservation(native, 1, 1)
    assert state.observe([*repeat(CurriculumObservation(native, 0, 2), 8), *recent, unqualified]) == current
    assert state.observe([unqualified]) == state
    promoted = current.advance(outcomes)
    assert promoted.evaluation_targets() == (RunTarget("Ironclad", 1),)
    assert promoted == state.advance(outcomes).observe(recent)
    assert CurriculumState.from_json(configuration, promoted.to_json()) == promoted


def test_curriculum_observes_native_character_ids_with_a_matching_engine_default() -> None:
    role = "CHARACTER.IRONCLAD"
    engine = {**_configuration().engine.to_json(), "character": role}
    configuration = _configuration(engine=engine, curriculum={"promotionWinRate": 0.5})
    state = CurriculumState.initial(configuration).observe([CurriculumObservation(RunTarget(role, 0), 1, 2)])
    assert state.to_json()["observations"] == {role: {"0": [{"wins": 1, "verified": 2}]}}


def test_curriculum_restart_keeps_streaks_and_target_order() -> None:
    configuration = _configuration(
        engine={**_configuration().engine.to_json(), "ascension": None}, rolloutCharacters=["Silent", "Ironclad"],
        curriculum={"maxAscension": 2, "promotionWinRate": 0.5},
    )
    outcomes = {"Ironclad": (1, 2, 2), "Silent": (0, 2, 2)}
    state = CurriculumState.initial(configuration).advance(outcomes)
    data = state.to_json()
    progress = json_object(data["progress"], "progress")
    reordered = {"Ironclad": progress["Ironclad"], "Silent": progress["Silent"]}
    resumed = CurriculumState.from_json(configuration, {**data, "progress": reordered})
    assert resumed == state
    assert resumed.targets(4, 8) == state.targets(4, 8)
    assert resumed.advance(outcomes).evaluation_targets() == (RunTarget("Silent", 0), RunTarget("Ironclad", 1))
    with pytest.raises(ValueError, match="characters"):
        CurriculumState.from_json(configuration, {**data, "progress": {"Silent": progress["Silent"]}})
    with pytest.raises(ValueError, match="progress for Ironclad"):
        CurriculumState.from_json(configuration, {
            **data, "progress": {**progress, "Ironclad": {"ascension": 3, "evalHistory": [[1, 2]]}},
        })


def test_curriculum_rejects_checkpoint_outcomes_for_locked_levels_or_unverified_wins() -> None:
    configuration = _configuration(curriculum={"maxAscension": 1, "promotionWinRate": 0.5})
    data = CurriculumState.initial(configuration).to_json()
    with pytest.raises(ValueError, match="locked levels"):
        CurriculumState.from_json(configuration, {
            **data, "observations": {"Ironclad": {"1": [{"wins": 2, "verified": 2}]}},
        })
    with pytest.raises(ValueError, match="wins exceed verified runs"):
        CurriculumState.from_json(configuration, {
            **data, "observations": {"Ironclad": {"0": [{"wins": 3, "verified": 2}]}},
        })


def test_role_sampling_draws_individual_groups_with_a_reproducible_seed() -> None:
    state = CurriculumState.initial(_configuration(
        rolloutCharacters=["Ironclad", "Silent", "Defect"],
        curriculum={"promotionWinRate": 0.5},
    ))
    targets = state.targets(1, 120)
    assert targets == state.targets(1, 120)
    assert any(previous == current for previous, current in pairwise(targets))
    assert set(targets) == set(state.evaluation_targets())

    # Removed nested roleSampling config key is rejected.
    with pytest.raises(ValueError, match="Unknown curriculum fields: roleSampling"):
        _configuration(curriculum={"promotionWinRate": 0.5, "roleSampling": {}})


def test_role_sampling_ignores_decision_cost_and_respects_floor_and_ceiling() -> None:
    roles: list[JSONValue] = ["Ironclad", "Silent", "Defect", "Regent"]
    configuration = _configuration(
        rolloutCharacters=roles,
        curriculum={"promotionWinRate": 0.5, "roleExplorationFraction": 0.25},
    )
    state = CurriculumState.initial(configuration)
    # Ironclad: high win rate (75%) + long runs (500 dec) -> lowest priority, protected by floor.
    # Silent:   low win rate (0%)   + short runs (250 dec) -> tied highest priority (no cost penalty).
    # Defect:   low win rate (0%)   + long runs (500 dec)  -> tied highest priority (no cost penalty).
    # Regent:   mid win rate (50%)  + mid runs (375 dec)   -> medium priority.
    observed = state.observe([
        *[CurriculumObservation(RunTarget("Ironclad", 0), 3, 4, 500.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Silent", 0), 0, 4, 250.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Defect", 0), 0, 4, 500.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Regent", 0), 2, 4, 375.0) for _ in range(4)],
    ])
    counts = Counter(target.character for target in observed.targets(1, 2000))
    assert abs(counts["Silent"] - counts["Defect"]) < 120
    assert counts["Silent"] > counts["Regent"] > counts["Ironclad"]
    assert counts["Defect"] > counts["Regent"] > counts["Ironclad"]
    # Floor protection: even the strongest character retains > 50% of uniform share (250 / 2000).
    assert counts["Ironclad"] > 250
    # Ceiling protection: no role dominates beyond max_role_share (+ sampling variance).
    assert max(counts.values()) < 760


def test_role_sampling_refreshes_age_after_each_assignment_even_without_verified_results() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5, "roleExplorationFraction": 1.0},
    )
    state = CurriculumState.initial(configuration)
    ironclad, silent = state.evaluation_targets()
    observed = state.observe(repeat(CurriculumObservation(silent, 0, 0), 200))
    assert observed.to_json()["observations"] == {"Ironclad": {}, "Silent": {}}
    assert sum(observed.targets(round_number, 1)[0] == ironclad for round_number in range(1, 100)) >= 95
    counts = Counter(observed.targets(100, 400))
    assert 180 < counts[ironclad] < 220
    assert 180 < counts[silent] < 220


def test_role_sampling_resumes_quota_visits_and_archives_decision_history_on_promotion() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={
            "maxAscension": 2, "promotionWinRate": 0.5, "consecutivePasses": 1,
            "retentionFraction": 0.25, "frontierMinFraction": 0.75, "roleExplorationFraction": 0.25,
        },
    )
    state = CurriculumState.initial(configuration)
    ironclad, silent = state.evaluation_targets()
    observed = state.observe([
        CurriculumObservation(ironclad, 0, 2, 100),
        CurriculumObservation(silent, 0, 0),
        *[CurriculumObservation(ironclad, 0, 2, decs) for decs in (200, 220, 300, 320)],
        *repeat(CurriculumObservation(ironclad, 0, 0), 2),
    ])
    outcomes = {"Ironclad": (1, 2, 2), "Silent": (0, 2, 2)}
    promoted = observed.advance(outcomes).advance(outcomes)
    assert promoted.to_json()["roleSampling"] == {
        "Ironclad": {"assignedGroups": 7, "lastGroup": 8, "decisionHistory": {"0": [100, 200, 220, 300, 320]}},
        "Silent": {"assignedGroups": 1, "lastGroup": 2, "decisionHistory": {}},
    }
    resumed = CurriculumState.from_json(configuration, promoted.to_json())
    assert resumed == promoted
    planned = resumed.targets(2, 100)
    assert planned == promoted.targets(2, 100)
    ironclad_levels = [target.ascension for target in planned if target.character == "Ironclad"]
    assert ironclad_levels[:9] == [1, 2, 2, 2, 0, 2, 2, 2, 1]
    assert all(target == silent for target in planned if target.character == "Silent")
    assert resumed.targets(2, 100) == planned
    assert resumed.observe([CurriculumObservation(planned[0], 0, 0)]).targets(2, 100) != planned


def test_role_sampling_rejects_invalid_group_order_in_checkpoints() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5},
    )
    state = CurriculumState.initial(configuration)
    data = state.to_json()
    with pytest.raises(ValueError, match="group order"):
        CurriculumState.from_json(configuration, {
            **data, "roleSampling": {
                "Ironclad": {"assignedGroups": 1, "lastGroup": 2, "decisionHistory": {}},
                "Silent": {"assignedGroups": 1, "lastGroup": 2, "decisionHistory": {}},
            },
        })


def test_adaptive_sampling_counts_all_assignments_but_trains_on_qualified_groups() -> None:
    config = _configuration(
        rolloutCharacters=["Ironclad", "Silent"], curriculum={"promotionWinRate": 0.5},
    )
    state = CurriculumState.initial(config)
    a, b = state.evaluation_targets()
    after = state.observe([
        CurriculumObservation(a, 1, 1, 200), CurriculumObservation(b, 0, 0), CurriculumObservation(a, 1, 2, 320),
    ])
    data = after.to_json()
    assert json_object(data["roleSampling"], "roleSampling")["Ironclad"] == {"assignedGroups": 2, "lastGroup": 3, "decisionHistory": {"0": [320]}}
    assert json_object(data["observations"], "observations")["Ironclad"] == {"0": [{"wins": 1, "verified": 2}]}
    assert CurriculumState.from_json(config, data) == after


def test_role_sampling_boosts_ascension_lagging_character_within_bounds() -> None:
    roles = ("Ironclad", "Silent", "Defect", "Regent", "Fool")
    configuration = _configuration(
        rolloutCharacters=list[JSONValue](roles),
        curriculum={
            "maxAscension": 5, "promotionWinRate": 0.5, "consecutivePasses": 1,
            "roleExplorationFraction": 0.10,
        },
    )
    state = CurriculumState.initial(configuration)
    # Advance Ironclad, Silent, Defect, Regent to A3; keep Fool at A0.
    for _ in range(3):
        state = state.advance({
            "Ironclad": (2, 2, 2), "Silent": (2, 2, 2), "Defect": (2, 2, 2),
            "Regent": (2, 2, 2), "Fool": (0, 2, 2),
        })
    counts = Counter(target.character for target in state.targets(1, 2000))
    # Fool lags by 3 ascensions -> should receive the highest share, capped near max_role_share.
    assert counts["Fool"] > max(counts[r] for r in roles if r != "Fool")
    assert counts["Fool"] > 500
    assert counts["Fool"] < 760
    # Floor protection: min_share = 0.5 / 5 = 0.10 -> every role gets > 180 / 2000.
    assert min(counts.values()) > 180


def test_pooled_sliding_window_promotion_and_blocked_report() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad", "Silent"],
        evaluation={"everyRounds": 1, "seeds": {"prefix": "EVAL-", "count": 64}},
        curriculum={"maxAscension": 2, "promotionWinRate": 0.5, "consecutivePasses": 2},
    )
    state = CurriculumState.initial(configuration)
    # Round 1: Ironclad 35/64 (54.7%), Silent 40/64 (62.5%). Neither promotes yet.
    state, blocked = state.advance_with_report({"Ironclad": (35, 64, 64), "Silent": (40, 64, 64)})
    assert blocked == ()
    assert state.evaluation_targets() == (RunTarget("Ironclad", 0), RunTarget("Silent", 0))

    # Incomplete eval: Ironclad 33/63 (52.4% >= 50%) -> blocked & reported; Silent 20/63 (< 50%) -> held, no report.
    state2, blocked2 = state.advance_with_report({"Ironclad": (33, 63, 64), "Silent": (20, 63, 64)})
    assert state2 == state
    assert blocked2 == (BlockedPromotion("Ironclad", 0, 33, 63, 64),)

    # Round 2: Ironclad 30/64 (46.9% >= 45%, pooled 65/128 = 50.8% >= 50%) -> PROMOTES!
    # Silent 25/64 (39.1% < 45%, even though pooled 65/128 >= 50%) -> does NOT promote!
    state3, blocked3 = state2.advance_with_report({"Ironclad": (30, 64, 64), "Silent": (25, 64, 64)})
    assert blocked3 == ()
    assert state3.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    assert CurriculumState.from_json(configuration, state3.to_json()) == state3


def test_frontier_preview_routes_asc_plus_one_and_observe_handles_it_safely() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad"],
        curriculum={
            "maxAscension": 2, "promotionWinRate": 0.5,
            "frontierPreviewFraction": 0.25,
        },
    )
    state = CurriculumState.initial(configuration)
    # Before reaching previewMinVerified (16), no preview targets are emitted.
    assert all(t == RunTarget("Ironclad", 0) for t in state.targets(1, 20))

    # Observe 16 verified runs with 50% win rate (>= 0.35).
    state = state.observe([
        CurriculumObservation(RunTarget("Ironclad", 0), 2, 4, 300.0) for _ in range(4)
    ])
    targets = state.targets(2, 20)
    counts = Counter(targets)
    assert counts[RunTarget("Ironclad", 1)] == 5
    assert counts[RunTarget("Ironclad", 0)] == 15

    # Observing an asc + 1 preview group does not crash or corrupt outcomes, and increments assignedGroups.
    before_obs = state.to_json()["observations"]
    after = state.observe([CurriculumObservation(RunTarget("Ironclad", 1), 1, 4, 350.0)])
    assert after.to_json()["observations"] == before_obs
    role_sampling = json_object(after.to_json()["roleSampling"], "roleSampling")
    assert json_object(role_sampling["Ironclad"], "Ironclad")["assignedGroups"] == 5
    assert CurriculumState.from_json(configuration, after.to_json()) == after


@pytest.mark.parametrize("role_exploration", [0.25, None])
@pytest.mark.parametrize("groups_per_round", [8, 16, 20])
def test_frontier_preview_carries_quota_remainder_across_rounds_and_round_trips(
    role_exploration: float | None, groups_per_round: int,
) -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad"],
        curriculum={
            "maxAscension": 2,
            "promotionWinRate": 0.5,
            "frontierPreviewFraction": 0.10,
            "roleExplorationFraction": role_exploration,
        },
    )
    # Warm up 16 verified runs at 50% win rate so preview becomes eligible.
    state = CurriculumState.initial(configuration).observe([
        CurriculumObservation(RunTarget("Ironclad", 0), 2, 4, 300.0) for _ in range(4)
    ])

    uninterrupted = state
    preview_count = 0
    total_groups = 0
    midpoint_snapshot: dict[str, JSONValue] | None = None
    second_half_targets: list[tuple[RunTarget, ...]] = []
    for round_number in range(1, 101):
        targets = uninterrupted.targets(round_number, groups_per_round)
        if round_number > 50:
            second_half_targets.append(targets)
        preview_count += sum(target == RunTarget("Ironclad", 1) for target in targets)
        total_groups += len(targets)
        uninterrupted = uninterrupted.observe([
            CurriculumObservation(target, 2, 4, 300.0) for target in targets
        ])
        if round_number == 50:
            midpoint_snapshot = uninterrupted.to_json()

    # Across 100 rounds, preview fraction converges strictly to 10% even at 8 groups/round.
    assert preview_count / total_groups == pytest.approx(0.10, abs=1e-9)

    # Resuming from the midpoint checkpoint replays the second half identically.
    assert midpoint_snapshot is not None
    resumed = CurriculumState.from_json(configuration, midpoint_snapshot)
    replayed: list[tuple[RunTarget, ...]] = []
    for round_number in range(51, 101):
        targets = resumed.targets(round_number, groups_per_round)
        replayed.append(targets)
        resumed = resumed.observe([
            CurriculumObservation(target, 2, 4, 300.0) for target in targets
        ])
    assert replayed == second_half_targets
    assert resumed == uninterrupted


def test_frontier_preview_restores_legacy_state_without_preview_visits_and_resets_on_promotion() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad"],
        curriculum={
            "maxAscension": 3,
            "promotionWinRate": 0.5,
            "consecutivePasses": 1,
            "frontierPreviewFraction": 0.10,
        },
    )
    state = CurriculumState.initial(configuration).observe([
        CurriculumObservation(RunTarget("Ironclad", 0), 2, 4, 300.0) for _ in range(4)
    ])
    serialized = state.to_json()
    assert json_object(serialized["previewVisits"], "previewVisits")["Ironclad"] == 4

    # Legacy checkpoints omit previewVisits; restoring defaults to 0 and still converges to 10%.
    legacy = {key: value for key, value in serialized.items() if key != "previewVisits"}
    restored = CurriculumState.from_json(configuration, legacy)
    assert json_object(restored.to_json()["previewVisits"], "previewVisits")["Ironclad"] == 0
    previews = 0
    for round_number in range(1, 101):
        targets = restored.targets(round_number, 8)
        previews += sum(target == RunTarget("Ironclad", 1) for target in targets)
        restored = restored.observe([CurriculumObservation(target, 2, 4, 300.0) for target in targets])
    assert previews == 80

    # Promotion resets previewVisits for the new frontier level.
    promoted = restored.advance({"Ironclad": (2, 2, 2)})
    assert json_object(promoted.to_json()["previewVisits"], "previewVisits")["Ironclad"] == 0

    with pytest.raises(ValueError, match="preview visits characters"):
        CurriculumState.from_json(configuration, {**serialized, "previewVisits": {"Silent": 1}})
    with pytest.raises(ValueError, match="Ironclad"):
        CurriculumState.from_json(configuration, {**serialized, "previewVisits": {"Ironclad": -1}})


def test_clamped_softmax_normalizes_under_multi_boundary_saturation() -> None:
    # Two equally lagging characters with 4 floor-saturated peers (6 roles: lo = 1/12, hi = 0.35).
    lo = 0.5 / 6
    hi = 0.35
    weights = _clamped_softmax([1.3, 1.3, 0.5, 0.5, 0.5, 0.5], 0.35, lo, hi)
    assert sum(weights) == pytest.approx(1.0, abs=1e-12)
    assert all(lo - 1e-12 <= weight <= hi + 1e-12 for weight in weights)
    assert weights == pytest.approx([1 / 3, 1 / 3, lo, lo, lo, lo], abs=1e-12)

    # Sweep diverse feasible cases: upper-only, lower-only, dual-boundary, extreme gaps, lo=0, exact uniform.
    cases: list[tuple[list[float], float, float, float]] = [
        ([1.3, 1.3, 0.5, 0.5, 0.5, 0.5], 0.35, 1 / 12, 0.35),
        ([2.0, 1.8, 0.1, 0.1, 0.1, 0.1], 0.35, 1 / 12, 0.35),
        ([1000.0, 1.0, 0.0], 0.35, 0.1, 0.4),
        ([1000.0, 1000.0, 0.0, 0.0], 0.35, 0.2, 0.3),
        ([5.0, 0.0, 0.0, 0.0], 0.2, 0.0, 0.4),
        ([0.5, 0.5, 0.5, 0.5], 0.35, 0.25, 0.25),
        ([0.2, 0.8, 0.9, 1.2, 0.4, 0.6], 0.35, 1 / 12, 0.35),
        ([0.0, 0.0, 0.0], 1.0, 0.0, 1.0),
        ([1.5], 0.35, 0.5, 1.0),
    ]
    for needs, temp, min_share, max_share in cases:
        result = _clamped_softmax(needs, temp, min_share, max_share)
        assert len(result) == len(needs)
        assert sum(result) == pytest.approx(1.0, abs=1e-12)
        assert all(min_share - 1e-12 <= w <= max_share + 1e-12 for w in result)
        for i in range(len(needs)):
            for j in range(len(needs)):
                if needs[i] > needs[j]:
                    assert result[i] >= result[j] - 1e-12
                elif needs[i] == needs[j]:
                    assert result[i] == pytest.approx(result[j], abs=1e-12)

    with pytest.raises(ValueError, match="Infeasible"):
        _clamped_softmax([1.0, 1.0, 1.0], 0.35, 0.4, 0.5)
    with pytest.raises(ValueError, match="Infeasible"):
        _clamped_softmax([1.0, 1.0, 1.0], 0.35, 0.1, 0.3)


def test_role_sampling_with_two_lagging_characters_respects_bounds_and_normalization() -> None:
    roles = ("Ironclad", "Silent", "Defect", "Regent", "Fool", "Necrobinder")
    configuration = _configuration(
        rolloutCharacters=list[JSONValue](roles),
        curriculum={
            "maxAscension": 5,
            "promotionWinRate": 0.5,
            "consecutivePasses": 1,
            "roleExplorationFraction": 0.01,
        },
    )
    state = CurriculumState.initial(configuration)
    # Four characters advance to A4; two characters lag at A0 -> triggers dual-boundary saturation
    # (needs = [1.3, 1.3, 0.5, 0.5, 0.5, 0.5] when all frontier win rates are 0.5).
    for _ in range(4):
        state = state.advance({
            "Ironclad": (0, 2, 2), "Silent": (0, 2, 2),
            "Defect": (2, 2, 2), "Regent": (2, 2, 2), "Fool": (2, 2, 2), "Necrobinder": (2, 2, 2),
        })
    targets = state.targets(1, 6000)
    counts = Counter(target.character for target in targets)
    # Near-zero exploration (0.01) tracks the normalized constrained softmax [1/3, 1/3, 1/12, ...].
    for lagging in ("Ironclad", "Silent"):
        assert counts[lagging] / 6000 == pytest.approx(1 / 3, abs=0.025)
    for leader in ("Defect", "Regent", "Fool", "Necrobinder"):
        assert counts[leader] / 6000 == pytest.approx(1 / 12, abs=0.015)
    resumed = CurriculumState.from_json(configuration, state.to_json())
    assert resumed == state
    assert resumed.targets(1, 6000) == targets
