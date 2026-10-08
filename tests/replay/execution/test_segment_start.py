"""Execution-origin admission uses real validated owners and no native inputs."""

from dataclasses import replace
from pathlib import Path

import pytest

from autospire.replay.evidence.deck_identity import DeckIdentityPlan
from autospire.replay.execution.segment import SegmentExecution
from autospire.replay.execution.segment_start import (
    CombatReplay,
    CombatRestore,
    LegacyCombatContinuation,
    NewRun,
    RewardReplay,
    RewardRestore,
    SessionReplay,
)
from autospire.replay.recovery.checkpoint_execution import CheckpointEpochSeed, CheckpointExecution
from autospire.replay.recovery.in_process_checkpoint import InProcessCheckpointExecution
from autospire.replay.recovery.recovery_session import RecoverySession
from autospire.replay.recovery.reward_checkpoint_chain import RewardCheckpointChain
from tests.replay.recovery.test_checkpoint_execution import real_plan
from tests.replay.recovery.test_reward_checkpoint_chain import BUILD, PLANS, RAW
from tests.replay.recovery.test_reward_checkpoint_integration import PLAN, resumed_client


def source_rows():
    return [PLAN.row(i) for i in range(len(PLAN.source_rows_json))]


@pytest.mark.parametrize("fault", ["client", "epoch", "owner", "missing_client"])
def test_reward_origin_rejects_foreign_ownership_before_any_input(fault):
    owner, epoch, client, _ = resumed_client()
    if fault == "client":
        client = object()
    elif fault == "epoch":
        epoch = replace(epoch)
    elif fault == "owner":
        owner = object()
    else:
        client = owner.client = None
    with pytest.raises(ValueError, match="foreign reward checkpoint"):
        RewardRestore(owner, epoch, client)


def test_segment_rechecks_owner_mutated_after_origin_construction():
    owner, epoch, client, _ = resumed_client()
    start = RewardRestore(owner, epoch, client)
    owner.client = object()
    with pytest.raises(ValueError, match="foreign reward checkpoint epoch or client"):
        SegmentExecution(source_rows(), Path("unused"), start=start)


def test_preserved_labels_are_frozen_at_origin_construction():
    owner, epoch, client, _ = resumed_client()
    labels = [{"sequence": 500, "action": ["earlier"]}]
    start = RewardRestore(owner, epoch, client, noncombat=labels)
    labels[0]["action"].append("changed")
    transferred = start.preserved_samples
    transferred[0]["action"].append("changed again")
    run = SegmentExecution(source_rows(), Path("unused"), start=start)
    assert run.sample_transaction.noncombat == [{"sequence": 500, "action": ["earlier"]}]


def test_changed_source_is_rejected_during_segment_construction():
    owner, epoch, client, _ = resumed_client()
    rows = source_rows()
    rows[-1]["foreign"] = True
    with pytest.raises(ValueError, match="reward checkpoint source rows changed"):
        SegmentExecution(rows, Path("unused"), start=RewardRestore(owner, epoch, client))


@pytest.mark.parametrize("mode", ["combat", "reward"])
def test_restored_owner_cannot_be_submitted_as_a_new_replay(mode):
    if mode == "reward":
        owner, _, _, _ = resumed_client()
        origin = RewardReplay
    else:
        plan = real_plan()
        owner = CheckpointExecution(plan, build_sha256="test", target=plan.restart, recover=True)
        owner.client = object()
        origin = CombatReplay
    with pytest.raises(ValueError, match="replay already started"):
        origin(owner)


def test_combat_restore_requires_the_exact_owned_epoch_and_client():
    plan = real_plan()
    owner = CheckpointExecution(plan, build_sha256="test", target=plan.restart, recover=True)
    owner.client = object()
    epoch = CheckpointEpochSeed(owner.plan.restart, object(), "{}", "{}", "[]")
    owner.epochs.append(epoch)
    assert CombatRestore(owner, epoch, owner.client).epoch is epoch
    with pytest.raises(ValueError, match="foreign checkpoint epoch or client"):
        CombatRestore(owner, replace(epoch), owner.client)
    with pytest.raises(ValueError, match="foreign checkpoint epoch or client"):
        CombatRestore(owner, epoch, object())


@pytest.mark.parametrize("pending", [None, object()])
def test_session_rejects_missing_or_foreign_pending_reward(pending):
    chain = RewardCheckpointChain(PLANS, RAW, build_sha256=BUILD)
    chain.steps[-1] = pending
    session = RecoverySession(RAW, BUILD, limit=4)
    session.chain = chain
    with pytest.raises(ValueError, match="foreign active owner"):
        SessionReplay(session)


def test_session_rechecks_chain_changed_after_origin_construction():
    chain = RewardCheckpointChain(PLANS, RAW, build_sha256=BUILD)
    session = RecoverySession(RAW, BUILD, limit=4)
    session.chain = chain
    start = SessionReplay(session)
    chain.steps.clear()
    with pytest.raises(ValueError, match="no active owner"):
        SegmentExecution(source_rows(), Path("unused"), start=start)


@pytest.mark.parametrize("fault", ["raw", "build", "client", "owner", "sequence", "missing"])
def test_reward_restore_rejects_foreign_session(fault):
    owner, epoch, client, _ = resumed_client()
    session = RecoverySession(owner.raw, owner.build_sha256, limit=4)
    session.attempts.append({"owner": owner, "client": client,
                             "resume_sequence": epoch.resume_source_sequence})
    if fault == "raw":
        session.raw = b"foreign"
    elif fault == "build":
        session.build_sha256 = "foreign"
    elif fault == "client":
        session.attempts[-1]["client"] = object()
    elif fault == "owner":
        session.attempts[-1]["owner"] = object()
    elif fault == "sequence":
        session.attempts[-1]["resume_sequence"] += 1
    else:
        session.attempts.clear()
    with pytest.raises(ValueError, match="session (source or build changed|lacks)"):
        RewardRestore(owner, epoch, client, continuation=session)


def test_identity_plan_is_admitted_only_for_its_canonical_new_run():
    rows = source_rows()
    plan = DeckIdentityPlan.create(rows, rows, ())
    run = SegmentExecution(rows, Path("unused"), start=NewRun(plan))
    assert run.deck.plan is plan
    rows[-1]["foreign"] = True
    with pytest.raises(ValueError, match="canonical segment changed"):
        SegmentExecution(rows, Path("unused"), start=NewRun(plan))
    with pytest.raises(TypeError):
        RewardRestore(*resumed_client()[:3], identity_plan=plan)


def test_old_nullable_constructor_contract_is_removed():
    with pytest.raises(TypeError, match="checkpoint_epoch"):
        SegmentExecution(source_rows(), Path("unused"), checkpoint_epoch=object())


def test_reward_restored_epoch_can_arm_its_future_legacy_combat_owner():
    owner, epoch, client, _ = resumed_client()
    future = InProcessCheckpointExecution(
        owner.raw, after_sequence=owner.plan.resume["s"], build_sha256=owner.build_sha256
    )
    start = RewardRestore(owner, epoch, client,
                          continuation=LegacyCombatContinuation(future))
    run = SegmentExecution(source_rows(), Path("unused"), start=start)
    run.client = client
    run.initialize_engine()
    assert run.reward_checkpoint_epoch is epoch
    assert run.in_process_checkpoint_execution is future
    assert run.in_process_checkpoint_epoch is None
    assert run.segment_start_sequence == epoch.start_source_sequence


def test_checkpoint_origin_rejects_an_incomplete_owner_source():
    owner, epoch, client, _ = resumed_client()
    with pytest.raises(ValueError, match="reward checkpoint source rows changed"):
        SegmentExecution(source_rows()[:1], Path("unused"),
                         start=RewardRestore(owner, epoch, client))


def test_reward_restored_epoch_can_continue_its_reserved_session():
    owner, epoch, client, _ = resumed_client()
    session = RecoverySession(owner.raw, owner.build_sha256, limit=4)
    session.reserve(owner, epoch.resume_source_sequence, client)
    start = RewardRestore(owner, epoch, client, continuation=session)
    run = SegmentExecution(source_rows(), Path("unused"), start=start)
    assert run.external_combat_checkpoint_context is session
    session.attempts[-1]["owner"] = object()
    with pytest.raises(ValueError, match="lacks this restored owner's reservation"):
        SegmentExecution(source_rows(), Path("unused"), start=start)
