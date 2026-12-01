"""Causal policy history formed exclusively from verified execution results."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from .actions import ActionSpace, CompleteAction
from .json_types import JSONObject, JSONValue
from .publication import ArchiveContinuity as ArchiveContinuity
from .publication import ExecutionEvidence, PublicationError, as_rows, get, wire_string

if TYPE_CHECKING:
    from .mlx_model.inputs import SceneRecords


class PolicyHistoryError(ValueError):
    """The initial decision, prefix, or receipt contradicts this run."""


class PolicyResourceError(RuntimeError):
    """The policy cannot continue the collection within its resource budget."""


class PolicyRequestResourceError(PolicyResourceError):
    """A single policy request exceeds its device work budget."""


@dataclass(frozen=True, slots=True)
class DecisionRef:
    run_id: str
    revision: int

    @property
    def json(self) -> JSONObject:
        return {"run_id": self.run_id, "revision": self.revision}


@dataclass(frozen=True, slots=True)
class DecisionSnapshot:
    """A model-projected decision. Human-readable views are kept separately."""

    ref: DecisionRef
    native_revision: str
    catalog_id: str
    publication_id: str
    observation: JSONObject
    actions: ActionSpace | None
    card_ref_scope: str | None = None
    inventory_values_source: str | None = None
    power_values_source: str | None = None
    scene_records: SceneRecords | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class ActionSubmission:
    before: DecisionRef
    request_id: str
    action: CompleteAction


class SessionStatus(StrEnum):
    ADVANCED = "advanced"
    TERMINAL = "terminal"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"
    ABANDONED = "abandoned"


@dataclass(frozen=True, slots=True)
class SessionInterruption:
    code: str
    detail: str
    diagnostic: JSONValue = None


@dataclass(frozen=True, slots=True)
class SessionRejection:
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class SessionResult:
    submission: ActionSubmission
    status: SessionStatus
    previous_native_revision: str | None = None
    next: DecisionSnapshot | None = None
    observed: JSONObject | None = None
    native_command: JSONObject | None = None
    evidence: ExecutionEvidence | None = None
    substantive: bool = False
    automatic: bool = False
    outcome_source: str | None = None
    interruption: SessionInterruption | None = None
    rejection: SessionRejection | None = None
    producer_id: str | None = None


@dataclass(frozen=True, slots=True)
class PolicyHistoryEntry:
    before: DecisionRef
    observation: JSONObject
    action: CompleteAction
    action_space: ActionSpace
    after: DecisionRef
    next_observation: JSONObject
    disclosures: tuple[JSONValue, ...] = ()
    continuity: ArchiveContinuity = ArchiveContinuity()
    before_scene: SceneRecords | None = field(default=None, compare=False, repr=False)
    after_scene: SceneRecords | None = field(default=None, compare=False, repr=False)
    scene_keys: tuple[bytes, ...] | None = field(default=None, compare=False, repr=False)

@dataclass(frozen=True, slots=True)
class _HistoryNode[Entry]:
    item: Entry
    previous: _HistoryNode[Entry] | None
    count: int


@dataclass(frozen=True, slots=True)
class HistoryView[Entry]:
    """Immutable history prefix that shares settled entries with earlier views."""

    _tail: _HistoryNode[Entry] | None = field(default=None, repr=False)

    @property
    def count(self) -> int:
        return self._tail.count if self._tail is not None else 0

    def with_entry(self, entry: Entry) -> HistoryView[Entry]:
        return HistoryView(_HistoryNode(entry, self._tail, self.count + 1))

    def entries(self, after: int) -> list[Entry]:
        if not 0 <= after <= self.count:
            raise PolicyHistoryError("History prefix is outside this view")
        rows: list[Entry] = []
        node = self._tail
        while node is not None and node.count > after:
            rows.append(node.item)
            node = node.previous
        rows.reverse()
        return rows

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.entries(0))

    @classmethod
    def from_entries(cls, entries: Sequence[Entry]) -> HistoryView[Entry]:
        history: HistoryView[Entry] = cls()
        for entry in entries:
            history = history.with_entry(entry)
        return history


@dataclass(frozen=True, slots=True)
class PolicyInput:
    decision: DecisionSnapshot
    history: HistoryView[PolicyHistoryEntry]


@dataclass(frozen=True, slots=True)
class SampledAction:
    action: CompleteAction
    log_probability: float
    scene_keys: tuple[bytes, ...] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class PolicyHistoryIssue:
    code: str
    revision: int


class PolicyHistoryDisposition(StrEnum):
    COMMITTED = "committed"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"
    ABANDONED = "abandoned"
    INTERRUPTED = "interrupted"


@dataclass(slots=True)
class _Pending:
    before: DecisionSnapshot
    action: CompleteAction
    action_space: ActionSpace
    disclosures: list[JSONValue]
    continuity: ArchiveContinuity
    scene_keys: tuple[bytes, ...] | None


class PolicyHistory:
    """Fold forced settlement into the preceding substantive policy step."""

    def __init__(self, initial: DecisionSnapshot) -> None:
        scene = _scene_type(initial)
        if (initial.actions is None or initial.ref.revision != 0 or not initial.ref.run_id
                or not initial.native_revision or scene is None or scene == "terminal"):
            raise PolicyHistoryError("Invalid initial decision")
        self.current: DecisionSnapshot | None = initial
        self.end: SessionStatus | None = None
        self.interruption: SessionInterruption | None = None
        self.execution: HistoryView[SessionResult] = HistoryView()
        self.settled: HistoryView[PolicyHistoryEntry] = HistoryView()
        self.first_issue = _issue(initial)
        self._run_id = initial.ref.run_id
        self._pending: _Pending | None = None
        self._requests: dict[str, SessionResult] = {}
        self._seen_native_revisions = {initial.native_revision}

    def policy_input(self) -> PolicyInput | None:
        if self.end is not None or self.first_issue is not None or self.current is None or self.current.actions is None:
            return None
        return PolicyInput(self.current, self.settled)

    def has_seen_native_revision(self, revision: str) -> bool:
        return revision in self._seen_native_revisions

    def seal_interrupted(self, reason: SessionInterruption) -> None:
        self.end = SessionStatus.INTERRUPTED
        self.interruption = reason
        self.current = None
        self._pending = None

    def apply(self, result: SessionResult) -> PolicyHistoryDisposition:
        submission = result.submission
        if submission.before.run_id != self._run_id or submission.before.revision < 0 or not submission.request_id:
            raise PolicyHistoryError("Receipt does not belong to this run")
        code = result.rejection.code if result.rejection is not None else None
        if result.status == SessionStatus.REJECTED and code == "request_id_conflict":
            return PolicyHistoryDisposition.REJECTED
        prior = self._requests.get(submission.request_id)
        if prior is not None:
            if result != prior:
                raise PolicyHistoryError("Request repeats with different execution facts")
            return PolicyHistoryDisposition.DUPLICATE
        if result.status == SessionStatus.REJECTED and code == "stale_decision":
            self._requests[submission.request_id] = result
            return PolicyHistoryDisposition.REJECTED

        previous = self.current
        if (previous is None or self.end is not None or previous.ref != submission.before
                or previous.native_revision != result.previous_native_revision):
            raise PolicyHistoryError("Receipt does not bind the current active decision")
        match result.status:
            case SessionStatus.REJECTED:
                if code != "illegal_action":
                    raise PolicyHistoryError("Missing rejection reason")
                disposition = PolicyHistoryDisposition.REJECTED
            case SessionStatus.ABANDONED | SessionStatus.INTERRUPTED:
                if result.status == SessionStatus.INTERRUPTED and result.interruption is None:
                    raise PolicyHistoryError("Missing interruption reason")
                self.end = result.status
                self.interruption = result.interruption
                self.current = None
                self._pending = None
                disposition = PolicyHistoryDisposition(result.status)
            case SessionStatus.ADVANCED | SessionStatus.TERMINAL:
                self._append(result, previous)
                disposition = PolicyHistoryDisposition.COMMITTED
            case _:
                raise PolicyHistoryError("Unknown session receipt status")
        self._requests[submission.request_id] = result
        return disposition

    def _append(self, result: SessionResult, previous: DecisionSnapshot) -> None:
        successor, evidence = result.next, result.evidence
        terminal = result.status == SessionStatus.TERMINAL
        scene = _scene_type(successor) if successor is not None else None
        if (successor is None or evidence is None or successor.ref.run_id != previous.ref.run_id
                or successor.ref.revision != previous.ref.revision + 1 or successor.catalog_id != previous.catalog_id
                or successor.publication_id != previous.publication_id or not successor.native_revision
                or self.has_seen_native_revision(successor.native_revision)
                or (successor.actions is None) != terminal or scene is None or (scene == "terminal") != terminal):
            raise PolicyHistoryError("Successor did not bind a new decision in this run")
        actions = previous.actions
        if (actions is None or actions.root_for(result.submission.action) is None
                or result.substantive != (not result.automatic and actions.has_choice)):
            raise PolicyHistoryError("Receipt disagrees with the published action domain")
        if terminal:
            outcome = get(successor.observation.get("scene"), "result")
            win = outcome == "victory" and result.outcome_source == "run_ended_victory"
            loss = outcome == "defeat" and result.outcome_source in ("run_ended_defeat", "player_death_completed")
            if result.producer_id is None or not (win or loss):
                raise PolicyHistoryError("Terminal observation lacks matching native outcome")

        continuity = evidence.continuity
        try:
            continuity.validate_rows(previous.observation, successor.observation)
        except PublicationError as error:
            raise PolicyHistoryError(str(error)) from error

        disclosures = evidence.disclosures
        if disclosures:
            from .observation import project_disclosures

            disclosures = tuple(project_disclosures(disclosures))
        self.append_committed(previous, successor, result.submission.action, actions, disclosures,
                              result.substantive, continuity)
        self.execution = self.execution.with_entry(result)

    def append_committed(
        self, previous: DecisionSnapshot, successor: DecisionSnapshot, action: CompleteAction,
        actions: ActionSpace, disclosures: tuple[JSONValue, ...], substantive: bool, continuity: ArchiveContinuity,
        *, scene_keys: tuple[bytes, ...] | None = None,
    ) -> None:
        """Fold a receipt whose identity, action domain and outcome are already bound."""
        issue = self.first_issue if self.first_issue is not None else _issue(successor)
        pending = self._pending
        entry: PolicyHistoryEntry | None = None
        terminal = successor.actions is None
        if issue is not None:
            pending = None
        else:
            if substantive:
                pending = _Pending(previous, action, actions, list(disclosures), continuity, scene_keys)
            elif pending is not None:
                pending.disclosures.extend(disclosures)
                pending.continuity = pending.continuity.joined(continuity)
            if pending is not None and (terminal or successor.actions is not None and successor.actions.has_choice):
                entry = PolicyHistoryEntry(
                    pending.before.ref, pending.before.observation, pending.action, pending.action_space,
                    successor.ref, successor.observation, tuple(pending.disclosures), pending.continuity,
                    pending.before.scene_records, successor.scene_records, pending.scene_keys,
                )
                pending = None

        self._seen_native_revisions.add(successor.native_revision)
        self.current = successor
        self.first_issue = issue
        self._pending = pending
        if terminal:
            self.end = SessionStatus.TERMINAL
        if entry is not None:
            self.settled = self.settled.with_entry(entry)


def _known(value: JSONValue) -> JSONValue:
    return get(value, "value") if get(value, "state") == "known" else None


def _scene_type(snapshot: DecisionSnapshot) -> str | None:
    return wire_string(get(snapshot.observation.get("scene"), "type"))


def _issue(snapshot: DecisionSnapshot) -> PolicyHistoryIssue | None:
    observation = snapshot.observation
    if snapshot.card_ref_scope != "combat_decision_v1" and _needs_combat_scope(observation):
        return PolicyHistoryIssue("combat_card_ref_scope_not_provided", snapshot.ref.revision)
    if _unverified_shop_removal(observation):
        return PolicyHistoryIssue("shop_removal_domain_unverified", snapshot.ref.revision)
    return None


def _needs_combat_scope(observation: JSONObject) -> bool:
    combat = _known(get(observation.get("player"), "combat"))
    scene = observation.get("scene")
    scene_type = get(scene, "type")
    selection = get(scene, "selection")
    refs = as_rows(observation.get("card_refs")) or []
    if as_rows(_known(get(combat, "hand"))) or as_rows(_known(get(combat, "play"))) or any(
        get(ref, "zone") in ("draw", "discard", "exhaust") for ref in refs
    ):
        return True
    if (combat is None and _known(get(scene, "battle")) is None and scene_type != "combat"
            and not (scene_type == "card_select" and get(selection, "ui") == "hand")):
        return False
    deck = {key for ref in refs if get(ref, "zone") == "deck" and (key := wire_string(get(ref, "key")))}

    def in_combat(card: JSONValue) -> bool:
        kind = get(card, "kind")
        return kind == "inline" or kind == "reference" and wire_string(get(card, "key")) not in deck

    match scene_type:
        case "card_select":
            cards = as_rows(get(selection, "candidates")) or []
        case "card_reward":
            cards = as_rows(get(scene, "cards")) or []
        case "bundle_select":
            bundles = as_rows(get(scene, "bundles")) or []
            cards = [card for bundle in bundles for card in as_rows(get(bundle, "cards")) or []]
        case _:
            cards = []
    return any(in_combat(card) for card in cards)


def _unverified_shop_removal(observation: JSONObject) -> bool:
    scene = observation.get("scene")
    if get(scene, "type") != "shop" or _known(get(scene, "room_type")) != "Shop":
        return False
    entries = as_rows(_known(get(scene, "entries")))
    relics = as_rows(_known(get(observation.get("player"), "relics")))
    if entries is None or relics is None or not any(_known(get(relic, "definition")) == "RELIC.LORDS_PARASOL" for relic in relics):
        return False
    return any(get(entry, "kind") == "removal_service" and _known(get(entry, "enabled")) is True
               and _known(get(entry, "used")) is not False for entry in entries)
