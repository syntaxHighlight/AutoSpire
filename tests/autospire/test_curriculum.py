from collections import Counter
from itertools import pairwise, repeat
from pathlib import Path

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.json_types import JSONValue, json_object
from autospire.training.curriculum import CurriculumObservation, CurriculumState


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
        (0, 0), (0, 0), (1, 0), (1, 0), (1, 0), (1, 1), (2, 1), (2, 2), (2, 2),
    ]
    assert states[-1].advance({}).evaluation_targets() == states[-1].evaluation_targets()


def test_curriculum_retains_an_even_rotation_of_earlier_levels_per_character() -> None:
    engine = {**_configuration().engine.to_json(), "ascension": 2}
    state = CurriculumState.initial(_configuration(
        engine=engine, rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"maxAscension": 4, "promotionWinRate": 1, "consecutivePasses": 1, "frontierMinFraction": 0.75},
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
        curriculum={"maxAscension": 2, "promotionWinRate": 1, "consecutivePasses": 1},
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
    configuration = _configuration(curriculum={"maxAscension": 1, "promotionWinRate": 0.5})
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
            **data, "progress": {**progress, "Ironclad": {"ascension": 3, "consecutivePasses": 1}},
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
        curriculum={"promotionWinRate": 0.5, "roleSampling": {}},
    ))
    targets = state.targets(1, 120)
    assert targets == state.targets(1, 120)
    assert any(previous == current for previous, current in pairwise(targets))
    assert set(targets) == set(state.evaluation_targets())


def test_role_sampling_tilts_by_failure_rate_and_decision_cost_with_floor_protection() -> None:
    roles = ["Ironclad", "Silent", "Defect", "Regent"]
    configuration = _configuration(
        rolloutCharacters=roles,
        curriculum={"promotionWinRate": 0.5, "roleSampling": {"groupsPerWindow": 4}},
    )
    state = CurriculumState.initial(configuration)
    # Ironclad: high win rate (75%) + long runs (500 dec) -> lowest priority, but protected by floor.
    # Silent:   low win rate (0%)   + short runs (250 dec) -> highest priority.
    # Defect:   low win rate (0%)   + long runs (500 dec)  -> medium-high priority.
    # Regent:   mid win rate (50%)  + mid runs (375 dec)   -> medium priority.
    observed = state.observe([
        *[CurriculumObservation(RunTarget("Ironclad", 0), 3, 4, 500.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Silent", 0), 0, 4, 250.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Defect", 0), 0, 4, 500.0) for _ in range(4)],
        *[CurriculumObservation(RunTarget("Regent", 0), 2, 4, 375.0) for _ in range(4)],
    ])
    counts = Counter(target.character for target in observed.targets(1, 2000))
    assert counts["Silent"] > counts["Defect"] > counts["Ironclad"]
    assert counts["Silent"] > counts["Regent"] > counts["Ironclad"]
    # Floor protection: even the strongest/longest character retains > 50% of uniform share (250 / 2000).
    assert counts["Ironclad"] > 250


def test_role_sampling_refreshes_age_after_each_assignment_even_without_verified_results() -> None:
    configuration = _configuration(
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5, "roleSampling": {"explorationFraction": 1}},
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
            "retentionFraction": 0.25, "frontierMinFraction": 0.75, "roleSampling": {"groupsPerWindow": 2},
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
        "Ironclad": {"assignedGroups": 7, "lastGroup": 8, "decisionHistory": {"0": [200, 220, 300, 320]}},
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
        curriculum={"promotionWinRate": 0.5, "roleSampling": {}},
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
        rolloutCharacters=["Ironclad", "Silent"], curriculum={"promotionWinRate": 0.5, "roleSampling": {}},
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
