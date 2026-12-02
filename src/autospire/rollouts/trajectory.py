"""Execution evidence shared by in-memory collection and diagnostic archives."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import StrEnum

from autospire.actions import CompleteAction
from autospire.history import (
    ArchiveContinuity,
    DecisionSnapshot,
    HistoryView,
    PolicyHistory,
    PolicyHistoryEntry,
    PolicyHistoryIssue,
    PolicyInput,
    SessionStatus,
)
from autospire.identity import canonical_json, content_id, digest_bytes, is_content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.observation import project_disclosures
from autospire.publication import NativeMilestones, PublicationError
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION

GAME_BUILD = "24724944"
ORIGINAL_GAME_SHA256 = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
CATALOG_FILENAME = "catalog.json"
ASSETS_FILENAME = "assets.jsonl"
FRESH_PROCESS = "new_process_os_cache_uncontrolled"
REUSED_PROCESS = "reused_process"
OBSERVATION_WIRE = "autospire-observation-v5"
MODEL_OBSERVATION = "scene-action-model-v1"
HISTORY_SCHEMA = "policy-decisions-v3"
MAX_SAFE_COUNT = 2**53 - 1
_UNOBSERVED_CONTINUITY = ArchiveContinuity()


class LiveArchiveError(ValueError):
    """An archive or trajectory violates the current evidence contract."""


class ArchiveScoreTarget(StrEnum):
    REMAINING_PROGRESS = "remaining-progress-v1"
    VICTORY_BINARY = "victory-binary-v1"


def _object(value: JSONValue, name: str) -> JSONObject:
    if not isinstance(value, dict):
        raise LiveArchiveError(f"{name} must be an object")
    return value


def _string(value: JSONValue, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise LiveArchiveError(f"{name} must be a nonempty string")
    return value


def _count(value: JSONValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    if not 0 <= value <= MAX_SAFE_COUNT or int(value) != value:
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    return int(value)


def _array(value: JSONValue, name: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise LiveArchiveError(f"{name} must be an array")
    return value


def _id(value: JSONValue, name: str) -> str:
    result = _string(value, name)
    if not is_content_id(result):
        raise LiveArchiveError(f"{name} must be a lowercase SHA-256 digest")
    return result


def _known(value: JSONValue) -> JSONValue:
    return value.get("value") if isinstance(value, dict) and value.get("state") == "known" else None


def _model_disclosures(disclosures: tuple[JSONObject, ...]) -> tuple[JSONObject, ...]:
    if not disclosures:
        return disclosures
    projected = tuple(_object(item, "projected disclosure") for item in project_disclosures(disclosures))
    return disclosures if projected == disclosures else projected


@dataclass(frozen=True, slots=True)
class GrpoArchiveSlot:
    plan_id: str
    group_slot: int

    def __post_init__(self) -> None:
        _id(self.plan_id, "GRPO plan ID")
        _count(self.group_slot, "GRPO group slot")

    def to_json(self) -> JSONObject:
        return {"plan_id": self.plan_id, "group_slot": self.group_slot}

    @classmethod
    def from_json(cls, value: JSONValue) -> GrpoArchiveSlot:
        row = _object(value, "GRPO slot")
        if row.keys() != {"plan_id", "group_slot"}:
            raise LiveArchiveError("invalid GRPO archive slot")
        return cls(_id(row["plan_id"], "GRPO plan ID"), _count(row["group_slot"], "GRPO group slot"))


@dataclass(frozen=True, slots=True)
class LiveArchiveIdentity:
    run_id: str
    engine_sha256: str
    game_sha256: str
    seed: str
    character: str
    ascension: int
    act_pool: str
    locale: str
    progress_profile: JSONObject
    startup: str = FRESH_PROCESS
    crystal_cache_sha256: str | None = None
    policy_id: str | None = None
    grpo_slot: GrpoArchiveSlot | None = None
    rng_mode: str = field(default=EXACT_RNG_MODE, kw_only=True)
    rng_implementation: str = field(default=NATIVE_RNG_IMPLEMENTATION, kw_only=True)
    start_id: str = field(init=False)

    def __post_init__(self) -> None:
        for field_name in ("run_id", "seed", "character", "locale", "rng_mode", "rng_implementation"):
            _string(getattr(self, field_name), field_name)
        _id(self.engine_sha256, "engine SHA-256")
        _id(self.game_sha256, "game SHA-256")
        if not 0 <= _count(self.ascension, "ascension") <= 10:
            raise LiveArchiveError("ascension exceeds the native range")
        if self.act_pool not in ("legacy_default", "standard_unlocked", "native_profile"):
            raise LiveArchiveError("unknown native act pool")
        if self.startup not in (FRESH_PROCESS, REUSED_PROCESS):
            raise LiveArchiveError("unknown native startup mode")
        profile = self.progress_profile
        if profile.get("source") == "native_progress_copy" and profile.keys() == {"source", "sha256"}:
            _id(profile["sha256"], "progress profile SHA-256")
        elif profile != {"source": "isolated_default"}:
            raise LiveArchiveError("invalid starting progress profile")
        if self.crystal_cache_sha256 is not None:
            _id(self.crystal_cache_sha256, "crystal cache SHA-256")
        if self.policy_id is not None:
            _string(self.policy_id, "policy ID")
        object.__setattr__(self, "start_id", content_id("cli_start", self.start_fields()))

    def start_fields(self) -> JSONObject:
        return {
            "game": self.game_sha256, "engine": self.engine_sha256, "seed": self.seed,
            "character": self.character, "ascension": self.ascension, "act_pool": self.act_pool,
            "locale": self.locale, "progress_profile": self.progress_profile,
            "rng_mode": self.rng_mode, "rng_implementation": self.rng_implementation,
        }

    def publication_id(self, catalog_id: str) -> str:
        _id(catalog_id, "catalog ID")
        return digest_bytes(canonical_json([
            self.engine_sha256, self.game_sha256, OBSERVATION_WIRE,
            self.locale, self.act_pool, catalog_id, self.crystal_cache_sha256,
        ]))

    @property
    def start_receipt(self) -> JSONObject:
        return {
            "seed": self.seed, "character": self.character,
            "ascension": self.ascension, "act_pool": self.act_pool,
            "rng_mode": self.rng_mode, "rng_implementation": self.rng_implementation,
        }

    def to_json(self) -> JSONObject:
        row = self.start_fields()
        row.update({
            "type": "identity", "run_id": self.run_id, "startup": self.startup,
            "crystal_cache_sha256": self.crystal_cache_sha256, "observation_wire": OBSERVATION_WIRE,
            "start_id": self.start_id, "model_observation": MODEL_OBSERVATION,
            "catalog_file": CATALOG_FILENAME, "assets_file": ASSETS_FILENAME,
            "model": None if self.policy_id is None else {
                "policy_id": self.policy_id, "history_schema": HISTORY_SCHEMA,
            },
        })
        if self.grpo_slot is not None:
            row["grpo_slot"] = self.grpo_slot.to_json()
        return row

    @classmethod
    def from_json(cls, row: JSONObject) -> LiveArchiveIdentity:
        expected = {
            "type": "identity", "observation_wire": OBSERVATION_WIRE,
            "model_observation": MODEL_OBSERVATION, "catalog_file": CATALOG_FILENAME,
            "assets_file": ASSETS_FILENAME,
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise LiveArchiveError("invalid identity record")
        if "model" not in row or "crystal_cache_sha256" not in row:
            raise LiveArchiveError("identity lacks model or crystal provenance")
        model = row["model"]
        policy = None
        if model is not None:
            fields = _object(model, "model")
            if fields.get("history_schema") != HISTORY_SCHEMA:
                raise LiveArchiveError("invalid policy history schema")
            policy = _string(fields.get("policy_id"), "policy ID")
        crystal = row["crystal_cache_sha256"]
        identity = cls(
            _string(row.get("run_id"), "run ID"), _id(row.get("engine"), "engine SHA-256"),
            _id(row.get("game"), "game SHA-256"), _string(row.get("seed"), "seed"),
            _string(row.get("character"), "character"), _count(row.get("ascension"), "ascension"),
            _string(row.get("act_pool"), "act pool"), _string(row.get("locale"), "locale"),
            _object(row.get("progress_profile"), "progress profile"),
            _string(row.get("startup"), "startup"),
            None if crystal is None else _id(crystal, "crystal cache SHA-256"), policy,
            GrpoArchiveSlot.from_json(row["grpo_slot"]) if "grpo_slot" in row else None,
            rng_mode=_string(row.get("rng_mode"), "RNG mode"),
            rng_implementation=_string(row.get("rng_implementation"), "RNG implementation"),
        )
        if row.get("start_id") != identity.start_id:
            raise LiveArchiveError("effective start identity disagrees with the stored start")
        return identity


@dataclass(frozen=True, slots=True)
class ArchiveBehavior:
    policy_id: str
    log_probability: float
    # The live ledger can carry the sampled scene's row order alongside the receipt.
    scene_keys: tuple[bytes, ...] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        _string(self.policy_id, "recorded behavior policy ID")
        value = self.log_probability
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value > 0:
            raise LiveArchiveError("invalid recorded behavior probability")
        if not value:
            object.__setattr__(self, "log_probability", 0.0)

    def to_json(self) -> JSONObject:
        return {"policy_id": self.policy_id, "log_probability": self.log_probability}

    @classmethod
    def from_json(cls, value: JSONValue) -> ArchiveBehavior:
        row = _object(value, "recorded behavior")
        probability = row.get("log_probability")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise LiveArchiveError("invalid recorded behavior probability")
        return cls(_string(row.get("policy_id"), "behavior policy ID"), probability)


@dataclass(frozen=True, slots=True)
class ArchiveOutcome:
    result: str
    source: str

    @property
    def victory_score(self) -> int:
        return int(self.result == "victory")

    def to_json(self) -> JSONObject:
        return {"result": self.result, "outcome_source": self.source}

    @classmethod
    def from_transition(cls, transition: ArchiveTransition) -> ArchiveOutcome:
        result = _object(transition.after.observation.get("scene"), "terminal scene").get("result")
        source = transition.outcome_source
        match (result, source):
            case ("victory", "run_ended_victory") | ("defeat", "run_ended_defeat" | "player_death_completed"):
                return cls(_string(result, "terminal result"), _string(source, "native outcome source"))
            case _:
                raise LiveArchiveError("terminal observation lacks a matching native outcome")


@dataclass(frozen=True, slots=True)
class ArchiveTransition:
    before: DecisionSnapshot
    after: DecisionSnapshot
    action: CompleteAction
    request_id: str
    sequence: int
    producer_id: str
    progress: NativeMilestones | None = None
    disclosures: tuple[JSONObject, ...] = ()
    behavior: ArchiveBehavior | None = None
    automatic_index: int | None = None
    continuity: ArchiveContinuity = _UNOBSERVED_CONTINUITY
    outcome_source: str | None = None
    disclosure_sources: tuple[str, ...] = ()
    disclosure_coverage: str | None = None
    collection_issues: tuple[str, ...] = ()

    @property
    def status(self) -> SessionStatus:
        return SessionStatus.TERMINAL if self.after.actions is None else SessionStatus.ADVANCED

    @property
    def effective_disclosure_coverage(self) -> str:
        if self.disclosure_coverage is not None:
            return self.disclosure_coverage
        return "partial" if self.disclosures or self.disclosure_sources else "not_provided"

    @property
    def substantive(self) -> bool:
        return self.automatic_index is None and self.before.actions is not None and self.before.actions.has_choice

@dataclass(frozen=True, slots=True)
class ArchivePolicyDecision:
    input: PolicyInput
    action: CompleteAction
    behavior: ArchiveBehavior | None


@dataclass(frozen=True, slots=True, weakref_slot=True)
class VerifiedLiveRun:
    identity: LiveArchiveIdentity
    initial: DecisionSnapshot
    transitions: tuple[ArchiveTransition, ...]
    outcome: ArchiveOutcome
    settled_history: HistoryView[PolicyHistoryEntry]
    policy_decisions: tuple[ArchivePolicyDecision, ...]
    _progress: NativeMilestones | None = field(repr=False)

    def score(self, target: ArchiveScoreTarget | str = ArchiveScoreTarget.REMAINING_PROGRESS) -> float | None:
        return native_score(target, self.outcome, self._progress, self.identity.ascension)


def native_score(
    target: ArchiveScoreTarget | str, outcome: ArchiveOutcome, progress: NativeMilestones | None, ascension: int,
) -> float | None:
    if ArchiveScoreTarget(target) == ArchiveScoreTarget.VICTORY_BINARY:
        return float(outcome.victory_score)
    if progress is None:
        return None
    if any(count > limit for count, limit in zip(
        progress.bosses_by_act, (1, 1, 2 if ascension == 10 else 1), strict=True,
    )):
        raise LiveArchiveError("progress exceeds the available native boss victories")
    return native_progress_score(progress)


def native_progress_score(progress: NativeMilestones) -> float:
    points = sum(
        act * (floors + 10 * bosses)
        for act, (floors, bosses) in enumerate(zip(progress.floors_by_act, progress.bosses_by_act, strict=True), 1)
    )
    return points / 191


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    summary: JSONObject
    run: VerifiedLiveRun | None


@dataclass(frozen=True, slots=True)
class MemoryTrajectoryResult(TrajectoryResult):
    steps: int
    policy_decisions: int
    missing_behavior: bool


@dataclass(frozen=True, slots=True)
class _AutomaticBatch:
    sequence: int
    revision: int
    steps: int
    stop: str
    response_type: str
    command: str = "advance"

    @property
    def valid_completion(self) -> bool:
        expected = "action_advance_result" if self.command == "action" else "advance_result"
        return self.response_type == expected and (
            self.stop == "pending" if self.steps == 0
            else self.stop in ("terminal", "pending", "external", "budget")
        )

    def to_json(self) -> JSONObject:
        return {
            "wire": {"command": self.command, "sequence": self.sequence, "response_type": self.response_type},
            "revision": self.revision, "steps": self.steps, "stop": self.stop,
        }

    @classmethod
    def from_json(cls, value: JSONValue) -> _AutomaticBatch:
        row = _object(value, "automatic advance batch")
        wire = _object(row.get("wire"), "automatic advance wire summary")
        command = wire.get("command")
        if command not in ("advance", "action"):
            raise LiveArchiveError("invalid automatic advance wire command")
        return cls(
            _count(wire.get("sequence"), "automatic sequence"), _count(row.get("revision"), "automatic revision"),
            _count(row.get("steps"), "automatic steps"), _string(row.get("stop"), "automatic stop"),
            _string(wire.get("response_type"), "automatic response type"), _string(command, "automatic command"),
        )


def _validate_player(snapshot: DecisionSnapshot, identity: LiveArchiveIdentity) -> None:
    character = identity.character.upper()
    if not character.startswith("CHARACTER."):
        character = "CHARACTER." + character
    player = _object(snapshot.observation.get("player"), "player observation")
    if (
        _known(player.get("character")) != character
        or _count(_known(player.get("ascension")), "observed ascension") != identity.ascension
    ):
        raise LiveArchiveError("observation disagrees with the effective start")


def _validate_automatic(transition: ArchiveTransition) -> None:
    snapshot = transition.before
    space = snapshot.actions
    action = transition.action
    if space is None or space.has_choice or len(space.roots) != 1 or space.roots[0].action != action:
        raise LiveArchiveError("automatic step crosses a policy decision")
    scene = _object(snapshot.observation.get("scene"), "automatic scene")
    match scene.get("type"):
        case "map" if action.operation == "travel":
            return
        case "rewards" if action.operation == "leave" and action.scope == "rewards":
            if _known(scene.get("entries")) == []:
                return
        case "event" if action.operation == "choose" and action.control == "submit":
            options = _known(scene.get("options"))
            if isinstance(options, list):
                enabled = [
                    option for option in options
                    if isinstance(option, dict) and _known(option.get("enabled")) is True
                ]
                if (
                    len(enabled) == 1 and _known(enabled[0].get("option_identity")) == "PROCEED"
                    and action.selected == (enabled[0].get("key"),)
                ):
                    return
    raise LiveArchiveError("automatic step crosses a policy decision")


def _start_sequence(bootstrap: JSONObject, identity: LiveArchiveIdentity) -> int:
    start = _object(bootstrap.get("start"), "native start")
    sequence = _count(start.get("sequence"), "native start sequence")
    if not sequence or start.get("command") != "start_run" or start.get("response_type") != "decision":
        raise LiveArchiveError("initial decision lacks a successful native start")
    if bootstrap.get("run_start") != identity.start_receipt:
        raise LiveArchiveError("native start receipt disagrees with the archive identity")
    if identity.startup == FRESH_PROCESS:
        if _object(bootstrap.get("ready"), "native ready").get("type") != "ready":
            raise LiveArchiveError("fresh process lacks its own initial ready")
        allowed = {
            "autospire_grpo_start": "grpo_start",
            "autospire_static_catalog": "static_catalog",
            "autospire_runtime_identity": "runtime_identity",
        }
        preflight = _array(bootstrap.get("preflight", []), "preflight")
        error = "fresh process has commands preceding start without verified preflight"
        if len(preflight) != sequence - 1 or len(preflight) > len(allowed):
            raise LiveArchiveError(error)
        seen: set[str] = set()
        for index, row in enumerate(preflight, start=1):
            trace = _object(row, "preflight command")
            command = _string(trace.get("command"), "preflight command name")
            if (
                command in seen or command not in allowed or trace.get("response_type") != allowed[command]
                or _count(trace.get("sequence"), "preflight sequence") != index
            ):
                raise LiveArchiveError(error)
            seen.add(command)
        if seen and not seen.intersection(("autospire_static_catalog", "autospire_runtime_identity")):
            raise LiveArchiveError(error)
    return sequence


def _validate_progress(step: ArchiveTransition) -> None:
    if (progress := step.progress) is None:
        return
    player = _object(step.before.observation.get("player"), "before player")
    act = _count(_known(player.get("act")), "originating act")
    if not 1 <= act <= 3:
        raise LiveArchiveError("native execution progress requires a known originating act")
    for values in (progress.floors_by_act, progress.bosses_by_act):
        if len(values) != 3 or any(
            _count(value, "milestone count") not in (0, int(index == act - 1))
            for index, value in enumerate(values)
        ):
            raise LiveArchiveError("native milestone was credited to the wrong act")
    floor = progress.floors_by_act[act - 1]
    boss = progress.bosses_by_act[act - 1]
    after = _object(step.after.observation.get("player"), "after player")
    room = _known(_object(step.before.observation.get("scene"), "before scene").get("room_type"))
    if (
        floor and (step.action.operation != "travel" or _known(after.get("act")) != act)
        or boss and not floor and room != "Boss"
    ):
        raise LiveArchiveError("native milestone disagrees with its execution")


class _ValidatedTrajectory:
    """A single-owner ledger. Only permanently committed actions advance the run."""

    def __init__(
        self, identity: LiveArchiveIdentity, initial: DecisionSnapshot, catalog_id: str, *,
        start_sequence: int = 0, check_projection: bool = True, check_request_ids: bool = True,
    ) -> None:
        self.identity = identity
        self.initial = initial
        self.catalog_id = _id(catalog_id, "catalog ID")
        self.publication_id = identity.publication_id(catalog_id)
        if (
            initial.ref.run_id != identity.run_id or initial.ref.revision != 0
            or initial.catalog_id != self.catalog_id or initial.publication_id != self.publication_id
        ):
            raise LiveArchiveError("initial decision disagrees with the run or publication identity")
        _validate_player(initial, identity)
        self.history = PolicyHistory(initial)
        self._start = start_sequence
        self._check_projection = check_projection
        self._requests: set[str] | None = set() if check_request_ids else None
        self.transitions: list[ArchiveTransition] = []
        self.decisions: list[ArchivePolicyDecision] = []
        self.batches: dict[int, _AutomaticBatch] = {}
        self.outcome: ArchiveOutcome | None = None
        self._automatic_steps = 0
        self._substantive_steps = 0
        self.missing_behavior = False
        self._known_progress = 0
        self._floors = [0, 0, 0]
        self._bosses = [0, 0, 0]
        self._advance_writes = 0
        self._incomplete_batch = False
        issue = self.history.first_issue
        self.collection_issues: set[str] = {issue.code} if issue is not None else set()

    def append(self, step: ArchiveTransition) -> None:
        previous = self.transitions[-1] if self.transitions else None
        before = self.history.current
        if (
            self.outcome is not None or before is None or (step.before is not before and step.before != before)
            or step.producer_id != self.identity.engine_sha256
        ):
            raise LiveArchiveError("execution does not bind the preceding verified native decision")
        if step.before is not before:
            step = replace(step, before=before)
        actions = before.actions
        after = step.after
        terminal = after.actions is None
        if (actions is None or after.ref.run_id != self.identity.run_id or after.ref.revision != before.ref.revision + 1
                or after.catalog_id != self.catalog_id or after.publication_id != self.publication_id
                or not after.native_revision or self.history.has_seen_native_revision(after.native_revision)):
            raise LiveArchiveError("Successor did not bind a new decision in this run")
        requests = self._requests
        if requests is not None and (not step.request_id or step.request_id in requests):
            raise LiveArchiveError("execution chain contains a duplicate or noncommitted request")
        sequence = _count(step.sequence, "command sequence")
        if sequence <= self._start or (previous is not None and sequence < previous.sequence):
            raise LiveArchiveError("invalid native command sequence")
        same_command = previous is not None and sequence == previous.sequence
        index = step.automatic_index
        if index is None:
            if same_command:
                raise LiveArchiveError("native direct command sequence was reused")
        else:
            next_index = (
                previous.automatic_index + 1
                if same_command and previous is not None and previous.automatic_index is not None else 0
            )
            if _count(index, "automatic index") >= 32 or index != next_index:
                raise LiveArchiveError("invalid automatic command sequence")
        substantive = step.substantive
        if step.behavior is not None and (not substantive or step.behavior.policy_id != self.identity.policy_id):
            raise LiveArchiveError("recorded behavior disagrees with the collection policy")
        if self._check_projection:
            if actions.root_for(step.action) is None:
                raise LiveArchiveError("Receipt disagrees with the published action domain")
            if index is not None:
                _validate_automatic(step)
            coverage = step.effective_disclosure_coverage
            if (
                coverage not in ("partial", "not_provided")
                or (coverage == "not_provided" and step.disclosures)
                or any(not source for source in step.disclosure_sources)
                or any(item.get("kind") not in (
                    "card_result", "card_result_batch", "dialogue", "notice", "merchant_purchase_failure",
                ) for item in step.disclosures)
            ):
                raise LiveArchiveError("receipt contains an unsupported disclosure")
            _validate_player(after, self.identity)
            _validate_progress(step)
            scene = _object(after.observation.get("scene"), "successor scene")
            scene_type = _string(scene.get("type"), "successor scene type")
            if (scene_type == "terminal") != terminal:
                raise LiveArchiveError("Successor did not bind a new decision in this run")
        if not terminal and step.outcome_source is not None:
            raise LiveArchiveError("only terminal steps can carry a native outcome")
        try:
            step.continuity.validate_rows(before.observation, after.observation)
        except PublicationError as error:
            raise LiveArchiveError(str(error)) from error
        outcome = ArchiveOutcome.from_transition(step) if terminal else None
        input_ = self.history.policy_input() if substantive else None
        self.history.append_committed(
            before, after, step.action, actions, step.disclosures, substantive, step.continuity,
            scene_keys=step.behavior.scene_keys if step.behavior is not None else None,
        )
        issue = self.history.first_issue
        if issue is not None:
            self.collection_issues.add(issue.code)
        self.collection_issues.update(step.collection_issues)
        if substantive:
            if input_ is None and not self.collection_issues:
                raise LiveArchiveError("substantive step lacks its causal policy input")
            if input_ is not None:
                self.decisions.append(ArchivePolicyDecision(input_, step.action, step.behavior))
                self.missing_behavior |= step.behavior is None
        self.outcome = outcome
        self.transitions.append(step)
        if requests is not None:
            requests.add(step.request_id)
        self._automatic_steps += int(index is not None)
        self._substantive_steps += int(substantive)
        if (progress := step.progress) is not None:
            self._known_progress += 1
            for act, (floors, bosses) in enumerate(zip(progress.floors_by_act, progress.bosses_by_act, strict=True)):
                self._floors[act] += floors
                self._bosses[act] += bosses

    def record_automatic(self, batch: _AutomaticBatch) -> None:
        if (
            not _count(batch.sequence, "automatic sequence") or batch.sequence in self.batches
            or _count(batch.steps, "automatic steps") > 32 or batch.command not in ("advance", "action")
        ):
            raise LiveArchiveError("invalid or duplicate automatic command metadata")
        self.batches[batch.sequence] = batch
        self._advance_writes += int(batch.command == "advance")
        self._incomplete_batch |= not batch.valid_completion

    def _validate_timeline(self, bootstrap: JSONObject) -> None:
        start = _start_sequence(bootstrap, self.identity)
        if not self.transitions or start >= self.transitions[0].sequence:
            raise LiveArchiveError("committed action does not follow the native start")
        seen: dict[int, int] = {}
        fused: set[int] = set()
        for step in self.transitions:
            batch = self.batches.get(step.sequence)
            index = step.automatic_index
            if index is None and batch is None:
                continue
            if (
                index is None and batch is not None and batch.command == "action"
                and step.after.ref.revision == batch.revision and step.status != "terminal"
            ):
                fused.add(step.sequence)
                continue
            if (
                batch is None or index is None or index >= batch.steps
                or step.before.ref.revision != batch.revision + index
                or (index + 1 == batch.steps and (step.status == "terminal") != (batch.stop == "terminal"))
            ):
                raise LiveArchiveError("automatic summary disagrees with the committed execution")
            seen[batch.sequence] = seen.get(batch.sequence, 0) + 1
        last = self.transitions[-1].sequence
        # A zero-step advance lies between two native commands. Its revision
        # must be current at its place in the wire timeline.
        position = 0
        for batch in sorted(self.batches.values(), key=lambda row: row.sequence):
            while position < len(self.transitions) and self.transitions[position].sequence < batch.sequence:
                position += 1
            if (
                not start < batch.sequence <= last or not batch.valid_completion
                or ((batch.sequence in fused) != (batch.command == "action"))
                or seen.get(batch.sequence, 0) != batch.steps
                or (batch.steps == 0 and batch.command == "advance" and batch.revision != position)
            ):
                raise LiveArchiveError("unverified automatic advance batch")

    def outcome_summary(self, stop: str, failure: JSONValue) -> JSONObject:
        if not stop or (stop == "terminal") != (self.outcome is not None):
            raise LiveArchiveError("stop reason disagrees with the native terminal")
        transitions = self.transitions
        automatic_steps = self._automatic_steps
        substantive = self._substantive_steps
        direct = len(transitions) - automatic_steps
        summary: JSONObject = {
            "run_id": self.identity.run_id, "stop": stop, "failure": failure if stop != "policy_failure" else None,
            "policy_failure": failure if stop == "policy_failure" else None,
            "terminal": self.outcome.to_json() if self.outcome is not None else None,
            "continuous_terminal_runs": int(self.outcome is not None),
            "counts": {
                "native_action_writes": direct, "attempts": direct,
                "automatic_advance_writes": self._advance_writes,
                "automatic_steps": automatic_steps, "trusted_successors": len(transitions), "substantive": substantive,
                "forced": len(transitions) - substantive, "rejected": int(stop == "rejected"),
                "interrupted": int(stop == "interrupted"), "abandoned": int(stop == "abandoned"),
                "policy_failures": int(stop == "policy_failure"), "duplicated_requests": 0,
            },
            "native_progress": {
                "known_steps": self._known_progress, "unknown_steps": len(transitions) - self._known_progress,
                "measured": {"floors_by_act": self._floors.copy(), "bosses_by_act": self._bosses.copy()},
            },
        }
        if self.identity.grpo_slot is not None:
            summary["grpo_slot"] = self.identity.grpo_slot.to_json()
        if self.collection_issues:
            summary["collection_issues"] = sorted(self.collection_issues)
        return summary

    def qualified_outcome(
        self, bootstrap: JSONObject, producer: JSONObject | None, scope: str | None, *, check_timeline: bool,
    ) -> ArchiveOutcome | None:
        identity = self.identity
        if (
            self.outcome is None or self.collection_issues or producer is None
            or producer.get("producer") != "local_fork_release_v1" or producer.get("game_build") != GAME_BUILD
            or producer.get("engine_sha256") != identity.engine_sha256
            or producer.get("game_sha256") != identity.game_sha256 or identity.game_sha256 != ORIGINAL_GAME_SHA256
            or (identity.startup == REUSED_PROCESS and scope != "per_run_v1")
        ):
            return None
        if check_timeline:
            self._validate_timeline(bootstrap)
        elif self._incomplete_batch:
            raise LiveArchiveError("unverified automatic advance batch")
        return self.outcome

    def group_proof(
        self, bootstrap: JSONObject, producer: JSONObject | None, scope: str | None, *, digest: str | None,
        check_timeline: bool = True,
    ) -> JSONObject | None:
        outcome = self.qualified_outcome(bootstrap, producer, scope, check_timeline=check_timeline)
        if outcome is None:
            return None
        identity = self.identity
        end = outcome.to_json()
        end.update({"kind": "terminal", "revision": self.transitions[-1].after.ref.revision})
        proof: JSONObject = {
            "producer": "local_fork_release_v1", "game_build": GAME_BUILD,
            "engine_sha256": identity.engine_sha256, "game_sha256": identity.game_sha256,
            "version": 1, "target": ArchiveScoreTarget.VICTORY_BINARY.value,
            "run_id": identity.run_id, "start_id": identity.start_id, "catalog_id": self.catalog_id,
            "publication_id": self.publication_id, "steps": len(self.transitions),
            "substantive_decisions": len(self.decisions), "end": end,
        }
        if digest is not None:
            proof["archive_prefix_sha256"] = digest
        if scope == "per_run_v1":
            proof["run_progress_scope"] = scope
        return proof

    def verified_run(self) -> VerifiedLiveRun:
        if self.outcome is None or self.collection_issues:
            raise LiveArchiveError("trajectory is missing a verified terminal")
        progress = None
        if self._known_progress == len(self.transitions):
            f1, f2, f3 = self._floors
            b1, b2, b3 = self._bosses
            progress = NativeMilestones((f1, f2, f3), (b1, b2, b3))
        return VerifiedLiveRun(
            self.identity, self.initial, tuple(self.transitions), self.outcome,
            self.history.settled, tuple(self.decisions), progress,
        )


def _add_eligibility(summary: JSONObject, ledger: _ValidatedTrajectory, eligible: bool) -> None:
    summary.update({
        "training_qualification": "eligible: victory-binary-v1" if eligible else (
            "excluded: collection issues" if ledger.collection_issues
            else "ineligible: missing attestation or continuous terminal"
        ),
        "verified_training_eligible_runs": int(eligible),
        "verified_training_eligible_decisions": len(ledger.decisions) if eligible else 0,
    })


_TRAJECTORY_ASSET_PATHS = (("player", "deck"), ("scene", "map", "value", "layout"))


def _share_trajectory_asset(
    source: JSONObject, path: tuple[str, ...], previous: JSONObject | None,
) -> tuple[JSONObject, JSONObject | None]:
    field = source.get(path[0])
    if not isinstance(field, dict):
        return source, previous
    if len(path) > 1:
        updated, retained = _share_trajectory_asset(field, path[1:], previous)
    elif field.get("kind") == "inline" or (
        field.get("state") == "known" and isinstance(inline := field.get("value"), dict)
        and inline.get("kind") == "inline"
    ):
        updated = retained = previous if previous is field or previous == field else field
    else:
        return source, previous
    if updated is field:
        return source, retained
    return {**source, path[0]: updated}, retained


class MemoryTrajectory:
    def __init__(
        self, identity: LiveArchiveIdentity, initial: DecisionSnapshot, *, catalog: JSONObject, bootstrap: JSONObject,
        validated_execution: bool = False, debug_validation: bool = False,
    ) -> None:
        self._check_timeline = not validated_execution or debug_validation
        self._share_projected_assets = not validated_execution
        self._ledger: _ValidatedTrajectory | None = _ValidatedTrajectory(
            identity, initial, _id(catalog.get("id"), "catalog ID"), start_sequence=_start_sequence(bootstrap, identity),
            check_projection=self._check_timeline, check_request_ids=self._check_timeline,
        )
        self._shared: dict[tuple[str, ...], JSONObject] = {}
        if self._share_projected_assets:
            self._share_snapshot(initial)
        self._bootstrap = bootstrap

    def _share_snapshot(self, snapshot: DecisionSnapshot) -> DecisionSnapshot:
        observation = snapshot.observation
        for path in _TRAJECTORY_ASSET_PATHS:
            observation, asset = _share_trajectory_asset(observation, path, self._shared.get(path))
            if asset is not None:
                self._shared[path] = asset
        return snapshot if observation is snapshot.observation else replace(snapshot, observation=observation)

    def _active(self) -> _ValidatedTrajectory:
        if self._ledger is None:
            raise LiveArchiveError("in-memory trajectory no longer owns evidence")
        return self._ledger

    def policy_input(self) -> PolicyInput | None:
        return self._active().history.policy_input()

    def has_seen_native_revision(self, revision: str) -> bool:
        return self._active().history.has_seen_native_revision(revision)

    @property
    def history_issue(self) -> PolicyHistoryIssue | None:
        return self._active().history.first_issue

    def append(self, step: ArchiveTransition) -> DecisionSnapshot:
        ledger = self._active()
        try:
            after = self._share_snapshot(step.after) if self._share_projected_assets else step.after
            disclosures = _model_disclosures(step.disclosures)
            if after is not step.after or disclosures is not step.disclosures:
                step = replace(step, after=after, disclosures=disclosures)
            ledger.append(step)
            return after
        except (ValueError, OverflowError):
            self.close()
            raise

    def record_automatic(
        self, sequence: int, revision: int, steps: int, stop: str, response_type: str, *, command: str = "advance",
    ) -> None:
        try:
            self._active().record_automatic(_AutomaticBatch(sequence, revision, steps, stop, response_type, command))
        except ValueError:
            self.close()
            raise

    def record_collection_issues(self, issues: tuple[str, ...]) -> None:
        self._active().collection_issues.update(issues)

    def finalize(
        self, stop: str, *, producer: JSONObject | None, failure: JSONValue = None,
        run_progress_scope: str | None = None, exit: JSONValue = None, process_retained: bool = False,
    ) -> MemoryTrajectoryResult:
        ledger = self._active()
        self.close()
        summary = ledger.outcome_summary(stop, failure)
        summary["process_retained"] = process_retained
        summary["exit"] = exit
        eligible = failure is None and ledger.qualified_outcome(
            self._bootstrap, producer, run_progress_scope, check_timeline=self._check_timeline,
        ) is not None
        run = ledger.verified_run() if eligible else None
        _add_eligibility(summary, ledger, run is not None)
        return MemoryTrajectoryResult(
            summary, run, len(ledger.transitions), ledger._substantive_steps, ledger.missing_behavior,
        )

    def close(self) -> None:
        self._ledger = None
        self._shared.clear()
