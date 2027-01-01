from __future__ import annotations

from dataclasses import dataclass

from autospire.engine import RunTarget
from autospire.rollouts.qualification import GroupPlan
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.failure_bank import FailureBank, extract_failure_bookmarks
from autospire.training.rloo_credit import _collect_curriculum_observations
from autospire.training.rloo_math import Rollout


@dataclass(frozen=True)
class _FakeFrame:
    act: int


@dataclass(frozen=True)
class _FakeDecision:
    native_frame: _FakeFrame


@dataclass(frozen=True)
class _FakeStep:
    command_ordinal: int
    decision: _FakeDecision
    has_choice: bool = True


def test_extract_failure_bookmarks_ignores_act1_and_act2_losses() -> None:
    for final_act in (1, 2):
        steps = [
            _FakeStep(1, _FakeDecision(_FakeFrame(1))),
            _FakeStep(2, _FakeDecision(_FakeFrame(final_act))),
            _FakeStep(3, _FakeDecision(_FakeFrame(final_act))),
        ]
        credit = [
            CriticCreditStep(in_combat=False, battle=0),
            CriticCreditStep(in_combat=True, battle=1),
            CriticCreditStep(in_combat=True, battle=1),
        ]
        bms = extract_failure_bookmarks(
            "CHARACTER.FOOL", f"SEED-A{final_act}", 0, steps, credit,  # type: ignore[arg-type]
        )
        assert bms == ()


def test_extract_failure_bookmarks_captures_act3_combat_and_act3_entry() -> None:
    steps = [
        _FakeStep(1, _FakeDecision(_FakeFrame(1))),  # Act 1 non-combat
        _FakeStep(2, _FakeDecision(_FakeFrame(2))),  # Act 2 battle 1
        _FakeStep(0, _FakeDecision(_FakeFrame(3))),  # Act 3 entry (non-combat)
        _FakeStep(3, _FakeDecision(_FakeFrame(3))),  # Act 3 battle 2 step 0
        _FakeStep(1, _FakeDecision(_FakeFrame(3))),  # Act 3 battle 2 death
    ]
    credit = [
        CriticCreditStep(in_combat=False, battle=0),
        CriticCreditStep(in_combat=True, battle=1),
        CriticCreditStep(in_combat=False, battle=1),
        CriticCreditStep(in_combat=True, battle=2),
        CriticCreditStep(in_combat=True, battle=2),
    ]
    bms = extract_failure_bookmarks(
        "CHARACTER.FOOL", "SEED-A3", 0, steps, credit,  # type: ignore[arg-type]
    )
    assert len(bms) == 2
    by_kind = {bm.kind: bm for bm in bms}
    assert by_kind["combat"].prefix == (1, 2, 0)
    assert by_kind["combat"].act == 3
    assert by_kind["act"].prefix == (1, 2)
    assert by_kind["act"].act == 3


def test_failure_bank_consumes_each_bookmark_once_and_caps_by_available() -> None:
    bank = FailureBank(max_per_bucket=4, seed=42)
    steps = [
        _FakeStep(0, _FakeDecision(_FakeFrame(1))),
        _FakeStep(2, _FakeDecision(_FakeFrame(3))),
        _FakeStep(1, _FakeDecision(_FakeFrame(3))),
    ]
    credit = [
        CriticCreditStep(in_combat=False, battle=0),
        CriticCreditStep(in_combat=False, battle=1),
        CriticCreditStep(in_combat=True, battle=2),
    ]
    for bm in extract_failure_bookmarks(
        "CHARACTER.DEFECT", "FAIL-SEED-1", 0, steps, credit,  # type: ignore[arg-type]
    ):
        bank.add(bm)
    assert bank.bucket_size("Defect", 0) == 2

    # 12 openings at 0.25 wants 3, but only 2 bookmarks exist -> consumes both once, keeps 10 full runs.
    openings_12 = [(f"NEW-{i}", RunTarget("Defect", 0)) for i in range(12)]
    updated, assigned = bank.apply_to_openings(openings_12, restart_fraction=0.25)
    assert len(assigned) == 2
    assert {bm.kind for bm in assigned.values()} == {"combat", "act"}
    assert sum(1 for seed, _ in updated if seed == "FAIL-SEED-1") == 2
    assert sum(1 for seed, _ in updated if seed.startswith("NEW-")) == 10
    assert bank.bucket_size("Defect", 0) == 0

    # No new Act-3 failures -> next round automatically drops to 0% restarts.
    next_updated, next_assigned = bank.apply_to_openings(openings_12, restart_fraction=0.25)
    assert next_assigned == {}
    assert next_updated == openings_12

    # With 4 bookmarks and 4 openings (want=1), each round consumes 1 unique bookmark until drained.
    for idx in range(2):
        for bm in extract_failure_bookmarks(
            "CHARACTER.DEFECT", f"FAIL-SEED-{idx}", 0, steps, credit,  # type: ignore[arg-type]
        ):
            bank.add(bm)
    assert bank.bucket_size("Defect", 0) == 4
    openings_4 = [(f"FRESH-{i}", RunTarget("Defect", 0)) for i in range(4)]
    seen: list[tuple[str, str]] = []
    for remaining in (3, 2, 1, 0):
        _, round_assigned = bank.apply_to_openings(openings_4, restart_fraction=0.25)
        assert len(round_assigned) == 1
        bm = next(iter(round_assigned.values()))
        seen.append((bm.seed, bm.kind))
        assert bank.bucket_size("Defect", 0) == remaining
    assert len(set(seen)) == 4
    _, empty_assigned = bank.apply_to_openings(openings_4, restart_fraction=0.25)
    assert empty_assigned == {}


def test_curriculum_observations_exclude_restart_rollouts() -> None:
    full_win = Rollout((), 1.0, (), character="Ironclad", ascension=0, is_restart=False)
    restart_win = Rollout((), 1.0, (), character="Ironclad", ascension=0, is_restart=True)
    obs = _collect_curriculum_observations(((full_win,), (restart_win,)))
    assert len(obs) == 1
    assert obs[0].character == "Ironclad" and obs[0].wins == 1 and obs[0].verified == 1


def test_native_rollout_restart_prefix_end_to_end() -> None:
    from pathlib import Path

    from autospire.engine import EngineOptions, load_catalog, probe_start
    from autospire.engine.rollout import NativeRollout

    fork = Path("vendor/spire-sim")
    catalog = load_catalog(fork)
    start = probe_start(EngineOptions(fork=fork, character="Ironclad"), "PY-FDR-E2E-01")
    plan = GroupPlan.create(start, policy_id="test:0", group_size=1, policy_seed=123)
    assert not plan.is_restart

    def _run_all_zero(prefix: tuple[int, ...]) -> tuple[bool | None, int]:
        engine = NativeRollout.new_batched(
            catalog,
            [(start.character, start.seed, start.ascension, "r0", 0, 123, True, False)],
            workers=1,
            privileged=True,
            timeout_ms=10_000,
            max_steps=1500,
            retries=0,
            capacity=1,
            prefixes=[prefix] if prefix else None,
        )
        try:
            ended_all = []
            while True:
                batch, ended, done = engine.take_batch(1, 1, 1 << 20, 5000)
                ended_all.extend(ended)
                if done:
                    break
                if batch is not None:
                    engine.submit_batch(
                        batch.slots, [0] * len(batch.slots), [-0.5] * len(batch.slots), [None] * len(batch.slots),
                    )
            assert len(ended_all) == 1
            slot = ended_all[0]
            assert slot.failure is None
            return slot.victory, int(slot.substantive)
        finally:
            engine.close()

    full_victory, full_steps = _run_all_zero(())
    assert full_steps >= 5
    restart_victory, restart_steps = _run_all_zero((0, 0, 0))
    assert restart_victory == full_victory
    assert restart_steps == full_steps - 3


def test_fdr_terminal_runs_exclude_restarts_from_full_run_defeat_rate(tmp_path) -> None:
    from autospire.engine import EffectiveStart
    from autospire.rollouts.qualification import SlotReport
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.training.online_outcomes import _round_objectives

    start_full = EffectiveStart("FULL-1", "CHARACTER.IRONCLAD", 0)
    start_restart = EffectiveStart("RESTART-1", "CHARACTER.IRONCLAD", 0)
    plans = [
        GroupPlan.create(start_full, policy_id="p:0", group_size=1, policy_seed=1),
        GroupPlan.create(start_full, policy_id="p:0", group_size=1, policy_seed=2),
        GroupPlan.create(start_full, policy_id="p:0", group_size=1, policy_seed=3),
        GroupPlan.create(start_restart, policy_id="p:0", group_size=1, policy_seed=4, restart_prefix=(0, 1)),
    ]

    def _result(plan: GroupPlan) -> RecipeGroupResult:
        slot = plan.slots[0]
        report = SlotReport(slot, "terminal", 10, 10, None, None)
        return RecipeGroupResult(plan, (report,), (None,), None)

    _, _, summary = _round_objectives(
        [_result(p) for p in plans], plans, evidence=tmp_path, round_index=1, emit=lambda _e: None,
    )
    assert summary["planned_runs"] == 3
    assert summary["terminal_runs"] == 3
    assert summary["restart_terminal_runs"] == 1
