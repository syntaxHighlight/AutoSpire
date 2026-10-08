"""Admit one execution origin, separately from its mutable recovery successors."""

from __future__ import annotations

import hashlib
import json
from dataclasses import InitVar, dataclass, field
from typing import Any, Sequence, cast

from autospire.replay.evidence.deck_identity import RESERVED_MARKERS, DeckIdentityPlan
from autospire.replay.recovery.checkpoint_execution import CheckpointEpochSeed, CheckpointExecution
from autospire.replay.recovery.checkpoint_lifecycle import InProcessEpoch
from autospire.replay.recovery.in_process_checkpoint import (
    ExternalCombatCheckpointExecution,
    InProcessCheckpointExecution,
)
from autospire.replay.recovery.recovery_session import RecoverySession, frozen
from autospire.replay.recovery.reward_checkpoint_chain import RewardCheckpointChain
from autospire.replay.recovery.reward_checkpoint_execution import (
    RewardCheckpointExecution,
    RewardEpoch,
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class NewRun:
    identity_plan: DeckIdentityPlan | None = None

    def __post_init__(self) -> None:
        validate_start(self)


@dataclass(frozen=True, slots=True)
class CombatReplay:
    owner: CheckpointExecution

    def __post_init__(self) -> None:
        validate_start(self)


@dataclass(frozen=True, slots=True)
class LegacyCombatContinuation:
    """The pre-room owner that will be armed after a reward restore."""
    owner: InProcessCheckpointExecution
    chain: RewardCheckpointChain | None = None

    def __post_init__(self) -> None:
        validate_start(self)


type RewardContinuation = (
    RewardCheckpointChain | LegacyCombatContinuation | RecoverySession | None
)
type PreRoomContinuation = RewardCheckpointChain | RecoverySession | None


def _require_continuation(continuation: RewardContinuation, owner: Any) -> None:
    require(continuation is None or type(continuation) in {
        RewardCheckpointChain, LegacyCombatContinuation, RecoverySession,
    }, "foreign recovery continuation")
    if continuation is None:
        return
    match continuation:
        case LegacyCombatContinuation():
            validate_start(continuation)
            require(continuation.owner.raw_sha256 == hashlib.sha256(owner.raw).hexdigest()
                    and continuation.owner.build_sha256 == owner.build_sha256,
                    "legacy in-process continuation source or build changed")
            if continuation.chain is not None:
                _require_continuation(continuation.chain, owner)
        case RewardCheckpointChain():
            require(_pending_reward(continuation) is owner,
                    "reward checkpoint chain has a foreign active owner")
            require(continuation.raw == owner.raw
                    and continuation.build_sha256 == owner.build_sha256,
                    "reward checkpoint chain source or build changed")
        case RecoverySession():
            require(continuation.raw == owner.raw
                    and continuation.build_sha256 == owner.build_sha256,
                    "recovery session source or build changed")
            if type(owner) is RewardCheckpointExecution and continuation.chain is not None:
                require(type(continuation.chain) is RewardCheckpointChain
                        and _pending_reward(continuation.chain) is owner,
                        "recovery session has a foreign reward owner")



@dataclass(frozen=True, slots=True)
class RewardReplay:
    owner: RewardCheckpointExecution
    continuation: RewardContinuation = None

    def __post_init__(self) -> None:
        validate_start(self)


@dataclass(frozen=True, slots=True)
class SessionReplay:
    session: RecoverySession

    def __post_init__(self) -> None:
        validate_start(self)


class _PreservedSamples:
    __slots__ = ()
    _samples_json: str

    @property
    def preserved_samples(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], json.loads(self._samples_json))


@dataclass(frozen=True, slots=True)
class CombatRestore(_PreservedSamples):
    owner: CheckpointExecution
    epoch: CheckpointEpochSeed
    client: Any
    noncombat: InitVar[Sequence[dict[str, Any]]] = ()
    _samples_json: str = field(init=False, repr=False)

    def __post_init__(self, noncombat: Sequence[dict[str, Any]]) -> None:
        validate_start(self)
        object.__setattr__(self, "_samples_json", frozen(list(noncombat)))


@dataclass(frozen=True, slots=True)
class RewardRestore(_PreservedSamples):
    owner: RewardCheckpointExecution
    epoch: RewardEpoch
    client: Any
    noncombat: InitVar[Sequence[dict[str, Any]]] = ()
    continuation: RewardContinuation = None
    _samples_json: str = field(init=False, repr=False)

    def __post_init__(self, noncombat: Sequence[dict[str, Any]]) -> None:
        validate_start(self)
        object.__setattr__(self, "_samples_json", frozen(list(noncombat)))


@dataclass(frozen=True, slots=True)
class PreRoomRestore(_PreservedSamples):
    owner: InProcessCheckpointExecution | ExternalCombatCheckpointExecution
    epoch: InProcessEpoch
    client: Any
    noncombat: InitVar[Sequence[dict[str, Any]]] = ()
    continuation: PreRoomContinuation = None
    _samples_json: str = field(init=False, repr=False)

    def __post_init__(self, noncombat: Sequence[dict[str, Any]]) -> None:
        validate_start(self)
        object.__setattr__(self, "_samples_json", frozen(list(noncombat)))


type SegmentStart = (
    NewRun | CombatReplay | CombatRestore | RewardReplay | RewardRestore
    | SessionReplay | PreRoomRestore
)


def _pending_reward(chain: RewardCheckpointChain) -> RewardCheckpointExecution:
    require(type(chain) is RewardCheckpointChain and bool(chain.steps),
            "reward checkpoint chain has no active owner")
    owner = chain.pending
    require(type(owner) is RewardCheckpointExecution,
            "reward checkpoint chain has a foreign active owner")
    return owner


def _require_reserved_session(
    session: RecoverySession, owner: Any, client: Any, resume_sequence: int,
) -> None:
    attempt = session.attempts[-1] if session.attempts else None
    require(type(attempt) is dict and attempt.get("owner") is owner
            and attempt.get("client") is client
            and attempt.get("resume_sequence") == resume_sequence,
            "recovery session lacks this restored owner's reservation")
    require(all(a.get("client") is client for a in session.attempts),
            "foreign recovery session client")


def validate_start(start: SegmentStart | LegacyCombatContinuation) -> None:
    """Recheck mutable ownership both at origin construction and segment admission."""
    match start:
        case NewRun():
            require(start.identity_plan is None or type(start.identity_plan) is DeckIdentityPlan,
                    "foreign segment identity plan")
        case CombatReplay():
            require(type(start.owner) is CheckpointExecution, "foreign checkpoint execution")
            require(start.owner.client is None and not start.owner.epochs,
                    "checkpoint replay already started")
        case LegacyCombatContinuation():
            require(type(start.owner) is InProcessCheckpointExecution,
                    "foreign legacy in-process checkpoint execution")
            require(start.owner.lifecycle.epoch is None,
                    "legacy in-process continuation already restored")
            require(start.chain is None or type(start.chain) is RewardCheckpointChain,
                    "foreign reward checkpoint chain")
        case RewardReplay():
            require(type(start.owner) is RewardCheckpointExecution,
                    "foreign reward checkpoint execution")
            require(start.owner.client is None and start.owner.epoch is None,
                    "reward checkpoint replay already started")
            _require_continuation(start.continuation, start.owner)
        case SessionReplay():
            require(type(start.session) is RecoverySession, "foreign recovery session")
            require(not start.session.attempts, "recovery session replay already started")
            if start.session.chain is not None:
                owner = _pending_reward(start.session.chain)
                require(owner.client is None and owner.epoch is None,
                        "reward checkpoint replay already started")
                _require_continuation(start.session, owner)
        case CombatRestore():
            require(type(start.owner) is CheckpointExecution, "foreign checkpoint execution")
            require(type(start.epoch) is CheckpointEpochSeed and start.owner.client is start.client
                    and start.client is not None
                    and any(e is start.epoch for e in start.owner.epochs),
                    "foreign checkpoint epoch or client")
        case RewardRestore():
            require(type(start.owner) is RewardCheckpointExecution,
                    "foreign reward checkpoint execution")
            require(type(start.epoch) is RewardEpoch and start.owner.epoch is start.epoch
                    and start.owner.client is start.client and start.client is not None,
                    "foreign reward checkpoint epoch or client")
            _require_continuation(start.continuation, start.owner)
            if isinstance(start.continuation, RecoverySession):
                _require_reserved_session(start.continuation, start.owner, start.client,
                                          start.epoch.resume_source_sequence)
        case PreRoomRestore():
            require(type(start.owner) in {
                InProcessCheckpointExecution, ExternalCombatCheckpointExecution,
            }, "foreign in-process checkpoint execution")
            require(type(start.epoch) is InProcessEpoch
                    and start.owner.lifecycle.epoch is start.epoch
                    and start.owner.lifecycle.client is start.client and start.client is not None,
                    "foreign in-process checkpoint epoch/client")
            require(start.continuation is None or type(start.continuation) in {
                RewardCheckpointChain, RecoverySession,
            }, "foreign pre-room recovery continuation")
            if type(start.owner) is ExternalCombatCheckpointExecution:
                require(type(start.continuation) is RecoverySession,
                        "external combat restore requires its recovery session")
            if isinstance(start.continuation, RecoverySession):
                _require_continuation(start.continuation, start.owner)
                _require_reserved_session(start.continuation, start.owner, start.client,
                                          start.epoch.resume_source_sequence)
            elif isinstance(start.continuation, RewardCheckpointChain):
                require(hashlib.sha256(start.continuation.raw).hexdigest()
                        == start.owner.raw_sha256
                        and start.continuation.build_sha256 == start.owner.build_sha256,
                        "pre-room reward chain source or build changed")
        case _:
            raise ValueError("foreign segment start")


def bind_start(run: Any, start: SegmentStart, logs: list[dict[str, Any]]) -> None:
    """Validate source admission and seed runtime owners once, before any engine input.

    Epochs and source cutoffs describe the incoming segment. The active owners
    seeded here can subsequently change when a session arms its next recovery.
    """
    require(type(start) in {
        NewRun, CombatReplay, CombatRestore, RewardReplay, RewardRestore,
        SessionReplay, PreRoomRestore,
    }, "foreign segment start")
    validate_start(start)
    require(not any(row.get("t") in RESERVED_MARKERS for row in logs),
            "deck identity: raw internal marker")
    run.checkpoint_execution = run.checkpoint_epoch = None
    run.reward_checkpoint_execution = run.reward_checkpoint_epoch = None
    run.in_process_checkpoint_execution = run.in_process_checkpoint_epoch = None
    run.reward_checkpoint_chain = run.external_combat_checkpoint_context = None
    run.segment_start_sequence = None
    run.checkpoint_client = None
    run.h = logs[0]
    match start:
        case NewRun():
            if start.identity_plan is not None:
                start.identity_plan.require_logs(logs)
            return
        case CombatReplay() | CombatRestore():
            run.checkpoint_execution = start.owner
        case RewardReplay() | RewardRestore():
            run.reward_checkpoint_execution = start.owner
        case PreRoomRestore():
            run.in_process_checkpoint_execution = start.owner
        case SessionReplay():
            run.external_combat_checkpoint_context = start.session
            run.reward_checkpoint_chain = start.session.chain
            if start.session.chain is not None:
                run.reward_checkpoint_execution = start.session.chain.pending
            require(frozen(logs) == frozen([
                json.loads(line) for line in start.session.raw.splitlines() if line.strip()
            ]), "recovery session source rows changed")
    match start:
        case RewardReplay() | RewardRestore() | PreRoomRestore():
            match start.continuation:
                case LegacyCombatContinuation():
                    run.in_process_checkpoint_execution = start.continuation.owner
                    run.reward_checkpoint_chain = start.continuation.chain
                case RewardCheckpointChain():
                    run.reward_checkpoint_chain = start.continuation
                case RecoverySession():
                    run.external_combat_checkpoint_context = start.continuation
                    run.reward_checkpoint_chain = start.continuation.chain
    for owner, label in (
        (run.checkpoint_execution, "checkpoint"),
        (run.reward_checkpoint_execution, "reward checkpoint"),
    ):
        if owner is not None:
            require(len(logs) == len(owner.plan.source_rows_json)
                    and frozen(logs) == frozen([
                        owner.plan.row(i) for i in range(len(owner.plan.source_rows_json))
                    ]),
                    label + " source rows changed")
    if run.in_process_checkpoint_execution is not None:
        require(frozen(logs) == frozen(run.in_process_checkpoint_execution.rows),
                "in-process checkpoint source rows changed")
    match start:
        case CombatRestore() | RewardRestore() | PreRoomRestore():
            run.h = json.loads(start.epoch.header_json)
            run.checkpoint_client = start.client
            match start:
                case CombatRestore():
                    run.checkpoint_epoch = start.epoch
                case RewardRestore():
                    run.reward_checkpoint_epoch = start.epoch
                    run.segment_start_sequence = start.epoch.start_source_sequence
                case PreRoomRestore():
                    run.in_process_checkpoint_epoch = start.epoch
                    run.segment_start_sequence = start.epoch.start_source_sequence
