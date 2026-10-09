"""Admit one execution origin, separately from its mutable recovery successors."""

from __future__ import annotations

import json
from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, Sequence, cast

from autospire.replay.evidence.deck_identity import RESERVED_MARKERS, DeckIdentityPlan
from autospire.replay.recovery.checkpoint_lifecycle import InProcessEpoch
from autospire.replay.recovery.in_process_checkpoint import (
    ExternalCombatCheckpointExecution,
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


def _require_continuation(session: RecoverySession | None, owner: Any) -> None:
    require(session is None or type(session) is RecoverySession, "foreign recovery continuation")
    if session is None:
        return
    require(
        session.raw == owner.raw and session.build_sha256 == owner.build_sha256,
        "recovery session source or build changed",
    )
    if type(owner) is RewardCheckpointExecution and session.chain is not None:
        require(
            _pending_reward(session.chain) is owner, "recovery session has a foreign reward owner"
        )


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
class RewardRestore(_PreservedSamples):
    owner: RewardCheckpointExecution
    epoch: RewardEpoch
    client: Any
    noncombat: InitVar[Sequence[dict[str, Any]]] = ()
    continuation: RecoverySession | None = None
    _samples_json: str = field(init=False, repr=False)

    def __post_init__(self, noncombat: Sequence[dict[str, Any]]) -> None:
        validate_start(self)
        object.__setattr__(self, "_samples_json", frozen(list(noncombat)))


@dataclass(frozen=True, slots=True)
class PreRoomRestore(_PreservedSamples):
    owner: ExternalCombatCheckpointExecution
    epoch: InProcessEpoch
    client: Any
    noncombat: InitVar[Sequence[dict[str, Any]]] = ()
    continuation: RecoverySession | None = None
    _samples_json: str = field(init=False, repr=False)

    def __post_init__(self, noncombat: Sequence[dict[str, Any]]) -> None:
        validate_start(self)
        object.__setattr__(self, "_samples_json", frozen(list(noncombat)))


type SegmentStart = NewRun | RewardRestore | SessionReplay | PreRoomRestore


def _pending_reward(chain: RewardCheckpointChain) -> RewardCheckpointExecution:
    require(
        type(chain) is RewardCheckpointChain and bool(chain.steps),
        "reward checkpoint chain has no active owner",
    )
    owner = chain.pending
    require(
        type(owner) is RewardCheckpointExecution,
        "reward checkpoint chain has a foreign active owner",
    )
    return owner


def _require_reserved_session(
    session: RecoverySession,
    owner: Any,
    client: Any,
    resume_sequence: int,
) -> None:
    attempt = session.attempts[-1] if session.attempts else None
    require(
        type(attempt) is dict
        and attempt.get("owner") is owner
        and attempt.get("client") is client
        and attempt.get("resume_sequence") == resume_sequence,
        "recovery session lacks this restored owner's reservation",
    )
    require(
        all(a.get("client") is client for a in session.attempts), "foreign recovery session client"
    )


def validate_start(start: SegmentStart) -> None:
    """Recheck mutable ownership both at origin construction and segment admission."""
    match start:
        case NewRun():
            require(
                start.identity_plan is None or type(start.identity_plan) is DeckIdentityPlan,
                "foreign segment identity plan",
            )
        case SessionReplay():
            require(type(start.session) is RecoverySession, "foreign recovery session")
            require(not start.session.attempts, "recovery session replay already started")
            if start.session.chain is not None:
                owner = _pending_reward(start.session.chain)
                require(
                    owner.client is None and owner.epoch is None,
                    "reward checkpoint replay already started",
                )
                _require_continuation(start.session, owner)
        case RewardRestore():
            require(
                type(start.owner) is RewardCheckpointExecution,
                "foreign reward checkpoint execution",
            )
            require(
                type(start.epoch) is RewardEpoch
                and start.owner.epoch is start.epoch
                and start.owner.client is start.client
                and start.client is not None,
                "foreign reward checkpoint epoch or client",
            )
            _require_continuation(start.continuation, start.owner)
            if isinstance(start.continuation, RecoverySession):
                _require_reserved_session(
                    start.continuation,
                    start.owner,
                    start.client,
                    start.epoch.resume_source_sequence,
                )
        case PreRoomRestore():
            require(
                type(start.owner) is ExternalCombatCheckpointExecution,
                "foreign external combat checkpoint execution",
            )
            require(
                type(start.epoch) is InProcessEpoch
                and start.owner.lifecycle.epoch is start.epoch
                and start.owner.lifecycle.client is start.client
                and start.client is not None,
                "foreign in-process checkpoint epoch/client",
            )
            require(
                type(start.continuation) is RecoverySession,
                "external combat restore requires its recovery session",
            )
            assert start.continuation is not None
            _require_continuation(start.continuation, start.owner)
            _require_reserved_session(
                start.continuation, start.owner, start.client, start.epoch.resume_source_sequence
            )
        case _:
            raise ValueError("foreign segment start")


def bind_start(run: Any, start: SegmentStart, logs: list[dict[str, Any]]) -> None:
    """Validate source admission and seed runtime owners once, before any engine input.

    Epochs and source cutoffs describe the incoming segment. The active owners
    seeded here can subsequently change when a session arms its next recovery.
    """
    require(
        type(start)
        in {
            NewRun,
            RewardRestore,
            SessionReplay,
            PreRoomRestore,
        },
        "foreign segment start",
    )
    validate_start(start)
    require(
        not any(row.get("t") in RESERVED_MARKERS for row in logs),
        "deck identity: raw internal marker",
    )
    run.reward_checkpoint_execution = run.reward_checkpoint_epoch = None
    run.external_combat_execution = run.external_combat_epoch = None
    run.external_combat_checkpoint_context = None
    run.segment_start_sequence = None
    run.checkpoint_client = None
    run.h = logs[0]
    match start:
        case NewRun():
            if start.identity_plan is not None:
                cast(Callable[[list[dict[str, Any]]], None], start.identity_plan.require_logs)(logs)
            return
        case RewardRestore():
            run.reward_checkpoint_execution = start.owner
        case PreRoomRestore():
            run.external_combat_execution = start.owner
        case SessionReplay():
            run.external_combat_checkpoint_context = start.session
            if start.session.chain is not None:
                run.reward_checkpoint_execution = start.session.chain.pending
            require(
                frozen(logs)
                == frozen(
                    [json.loads(line) for line in start.session.raw.splitlines() if line.strip()]
                ),
                "recovery session source rows changed",
            )
    match start:
        case RewardRestore() | PreRoomRestore():
            match start.continuation:
                case RecoverySession():
                    run.external_combat_checkpoint_context = start.continuation
    owner = run.reward_checkpoint_execution
    if owner is not None:
        require(
            len(logs) == len(owner.plan.source_rows_json)
            and frozen(logs)
            == frozen([owner.plan.row(i) for i in range(len(owner.plan.source_rows_json))]),
            "reward checkpoint source rows changed",
        )
    if run.external_combat_execution is not None:
        require(
            frozen(logs) == frozen(run.external_combat_execution.rows),
            "in-process checkpoint source rows changed",
        )
    match start:
        case RewardRestore() | PreRoomRestore():
            run.h = json.loads(start.epoch.header_json)
            run.checkpoint_client = start.client
            match start:
                case RewardRestore():
                    run.reward_checkpoint_epoch = start.epoch
                    run.segment_start_sequence = start.epoch.start_source_sequence
                case PreRoomRestore():
                    run.external_combat_epoch = start.epoch
                    run.segment_start_sequence = start.epoch.start_source_sequence
