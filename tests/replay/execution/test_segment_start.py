"""Execution-origin admission uses real validated owners and no native inputs."""

from dataclasses import replace
from pathlib import Path

import pytest

from autospire.replay.evidence.deck_identity import DeckIdentityPlan
from autospire.replay.execution.segment import SegmentExecution
from autospire.replay.execution.segment_start import (
    NewRun,
    PreRoomRestore,
    RewardRestore,
    SessionReplay,
)
from autospire.replay.recovery.recovery_session import RecoverySession
from autospire.replay.recovery.reward_checkpoint_chain import RewardCheckpointChain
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
    session.attempts.append(
        {"owner": owner, "client": client, "resume_sequence": epoch.resume_source_sequence}
    )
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


def test_checkpoint_origin_rejects_an_incomplete_owner_source():
    owner, epoch, client, _ = resumed_client()
    with pytest.raises(ValueError, match="reward checkpoint source rows changed"):
        SegmentExecution(
            source_rows()[:1], Path("unused"), start=RewardRestore(owner, epoch, client)
        )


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


@pytest.mark.parametrize("fault", [None, "epoch", "client", "missing_session"])
def test_external_restore_retains_epoch_client_and_session_ownership(fault):
    from tests.replay.recovery.test_external_combat_checkpoint import (
        abandoned_attempt,
        entered,
        synthetic_restored_opening,
    )

    owner, chain, client, frames, labels = entered()
    before = frames["action1947-after-before-exit1954"]
    owner.prove_source_teardown(
        before, windows_idle=True, abandoned_attempt=abandoned_attempt(owner)
    )
    after = synthetic_restored_opening(owner, frames)
    client.restore_replay_checkpoint = lambda *args, **kwargs: after
    epoch = owner.restore(client, before, noncombat=labels, discarded_pending=5, windows_idle=True)
    session = RecoverySession(owner.raw, owner.build_sha256, limit=4)
    for step in chain.steps:
        session.reserve(step, step.plan.resume["s"], client)
    session.reserve(owner, epoch.resume_source_sequence, client)
    if fault == "epoch":
        epoch = replace(epoch)
    elif fault == "client":
        client = object()
    elif fault == "missing_session":
        session = None
    if fault is None:
        start = PreRoomRestore(owner, epoch, client, noncombat=labels, continuation=session)
        run = SegmentExecution(owner.rows, Path("unused"), start=start)
        assert run.external_combat_execution is owner
        assert run.external_combat_checkpoint_context is session
    else:
        with pytest.raises(ValueError, match="foreign in-process checkpoint|requires its recovery"):
            PreRoomRestore(owner, epoch, client, continuation=session)
