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


def test_extract_failure_bookmarks_captures_losing_combat_and_act_entry() -> None:
    steps = [
        _FakeStep(1, _FakeDecision(_FakeFrame(1))),  # Act 1 non-combat
        _FakeStep(2, _FakeDecision(_FakeFrame(1))),  # Act 1 battle 1
        _FakeStep(0, _FakeDecision(_FakeFrame(2))),  # Act 2 entry (non-combat)
        _FakeStep(3, _FakeDecision(_FakeFrame(2))),  # Act 2 battle 2 step 0
        _FakeStep(1, _FakeDecision(_FakeFrame(2))),  # Act 2 battle 2 death
    ]
    credit = [
        CriticCreditStep(in_combat=False, battle=0),
        CriticCreditStep(in_combat=True, battle=1),
        CriticCreditStep(in_combat=False, battle=1),
        CriticCreditStep(in_combat=True, battle=2),
        CriticCreditStep(in_combat=True, battle=2),
    ]
    next_id = [1]
    bms = extract_failure_bookmarks(
        "CHARACTER.FOOL", "SEED-1", 0, steps, credit, next_id=next_id,  # type: ignore[arg-type]
    )
    assert len(bms) == 2
    by_kind = {bm.kind: bm for bm in bms}
    assert by_kind["combat"].prefix == (1, 2, 0)
    assert by_kind["combat"].act == 2
    assert by_kind["act"].prefix == (1, 2)
    assert by_kind["act"].act == 2


def test_failure_bank_applies_fraction_keeps_full_run_and_resolves_wins() -> None:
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
    bms = extract_failure_bookmarks(
        "CHARACTER.DEFECT", "FAIL-SEED", 0, steps, credit, next_id=[1],  # type: ignore[arg-type]
    )
    for bm in bms:
        bank.add(bm)
    assert bank.bucket_size("Defect", 0) == 2

    openings = [(f"NEW-{i}", RunTarget("Defect", 0)) for i in range(4)]
    # min_ascension=1 gates out A0 buckets completely so early A0 stays 100% full runs.
    gated_openings, gated_assigned = bank.apply_to_openings(openings, restart_fraction=0.25, min_ascension=1)
    assert gated_assigned == {}
    assert gated_openings == openings

    updated, assigned = bank.apply_to_openings(openings, restart_fraction=0.25, min_ascension=0)
    assert len(assigned) == 1
    assert sum(1 for seed, _ in updated if seed == "FAIL-SEED") == 1
    assert sum(1 for seed, _ in updated if seed.startswith("NEW-")) == 3

    # Mark resolved removes the bookmark cleanly.
    resolved_bm = next(iter(assigned.values()))
    assert bank.mark_resolved("Defect", 0, resolved_bm.bookmark_id) is True
    assert bank.bucket_size("Defect", 0) == 1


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
