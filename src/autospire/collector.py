"""Shared native rollout runner for diagnostic collection and online GRPO."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from math import log
from pathlib import Path
from random import Random
from time import perf_counter
from traceback import clear_frames
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, Self
from uuid import uuid4

from . import preparation_pb
from .actions import ActionSpace, BoundActions, CompleteAction
from .archive import ArchiveAssets, ArchiveWriter
from .catalog import CatalogSources, DefinitionCatalog, build_definition_catalog
from .encoding_plan import encoding_plan

if TYPE_CHECKING:
    from .mlx_model.inputs import EntityVocabulary
from .engine import (
    EffectiveStart,
    EngineOptions,
    EnginePool,
    EngineSession,
    RuntimeIdentity,
    StartFailure,
)
from .history import DecisionRef, DecisionSnapshot, PolicyInput, PolicyResourceError
from .identity import canonical_json, digest_bytes
from .json_types import JSONObject, JSONValue
from .observation import project_sections
from .publication import (
    AdvanceReceipt,
    AdvanceStop,
    ExecutionEvidence,
    Publication,
    as_object,
    as_rows,
    get,
    wire_string,
)
from .qualification import (
    BoundSlotResult,
    GrpoGroup,
    GrpoGroupPlan,
    GrpoSlot,
    GrpoSlotReport,
    online_policy_seed,
    qualified_scores,
    qualify_group,
    qualify_slot,
)
from .rng import NATIVE_RNG_IMPLEMENTATION
from .trajectory import (
    ASSETS_FILENAME,
    CATALOG_FILENAME,
    FRESH_PROCESS,
    HISTORY_SCHEMA,
    REUSED_PROCESS,
    ArchiveBehavior,
    ArchiveScoreTarget,
    ArchiveTransition,
    LiveArchiveIdentity,
    MemoryTrajectory,
    MemoryTrajectoryResult,
    TrajectoryResult,
    VerifiedLiveRun,
)
from .transport import EngineError, EngineReply
from .typed_publication import TypedActionAdvance, TypedAdvance, TypedDecision

DIAGNOSTIC_POLICY_ID = "python-diagnostic-uniform-root-prefix-v1"
_EPISODE_EVIDENCE = (
    "archive_prefix_sha256", "counts", "terminal_qualification", "training_qualification",
    "native_progress", "verified_training_eligible_runs", "verified_training_eligible_decisions",
)
class PolicyChoice(Protocol):
    async def __call__(self, input: PolicyInput, seed: int) -> tuple[CompleteAction, float]: ...

    def finish(self, run_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class StatelessPolicy:
    choose: Callable[[PolicyInput, int], Awaitable[tuple[CompleteAction, float]]]

    async def __call__(self, input: PolicyInput, seed: int) -> tuple[CompleteAction, float]:
        return await self.choose(input, seed)

    def finish(self, run_id: str) -> None:
        pass


VerifiedRunCallback = Callable[[VerifiedLiveRun], Awaitable[None]]
GrpoRunConsumer = Callable[[GrpoSlotReport, VerifiedLiveRun], Awaitable[None]]


class CollectionError(ValueError):
    """Collection inputs or native boundaries cannot satisfy the rollout contract."""


@dataclass(frozen=True, slots=True)
class StreamedGrpoGroup:
    plan_id: str
    run_ids: tuple[str, ...]
    scores: tuple[float, ...]

    def to_json(self) -> JSONObject:
        return {
            "type": "grpo_group", "plan_id": self.plan_id, "run_ids": list(self.run_ids), "scores": list(self.scores),
        }


@dataclass(frozen=True, slots=True)
class CollectionResult:
    manifest: JSONObject
    runs: tuple[VerifiedLiveRun, ...]
    group: GrpoGroup | None
    streamed_group: StreamedGrpoGroup | None = None
    slot_reports: tuple[GrpoSlotReport, ...] = ()


@dataclass(frozen=True, slots=True)
class _Episode:
    lane: int
    number: int
    seed: str
    count: int
    slot: GrpoSlot | None = None

    @property
    def filename(self) -> str:
        if self.count == 1:
            return f"lane-{self.lane}.jsonl"
        return f"lane-{self.lane}-run-{self.number}.jsonl"

    @property
    def run_id(self) -> str:
        return self.slot.run_id if self.slot is not None else _identifier()

    def policy_seed(self, base: int, revision: int) -> int:
        if self.slot is not None:
            return self.slot.seed(revision)
        return online_policy_seed(base, self.lane, self.number - 1, self.seed, revision)


@dataclass(frozen=True, slots=True)
class _Prepared:
    publication: Publication
    binding: BoundActions
    snapshot: DecisionSnapshot


@dataclass(frozen=True, slots=True)
class _Stop:
    reason: str
    failure: str | None = None
    boundary_known: bool = True
    diagnostic: JSONObject | None = None


def _identifier() -> str:
    return str(uuid4()).upper()


def _milliseconds(since: float) -> float:
    return (perf_counter() - since) * 1000


def _write_json(path: Path, content: JSONObject) -> None:
    with path.open("xb") as output:
        output.write(canonical_json(content) + b"\n")


def _uniform_action(space: ActionSpace, rng: Random) -> tuple[CompleteAction, float]:
    def choose[Item](items: Sequence[Item]) -> tuple[Item, float]:
        if len(items) == 1:
            return items[0], 0.0
        if not items:
            raise CollectionError("action prefix has no eligible continuations")
        return rng.choice(items), -log(len(items))

    root, log_probability = choose(space.roots)
    if root.action is not None:
        return root.action, log_probability
    prefix = list(root.prefix)
    while True:
        inspected = space.inspect(prefix, root)
        if inspected.kind == "complete" and inspected.action is not None:
            if space.root_for(inspected.action) != root:
                raise CollectionError("action completion is outside its published root")
            return inspected.action, log_probability
        if inspected.kind != "branch":
            raise CollectionError("action prefix has no legal completion")
        token, token_probability = choose(inspected.tokens)
        prefix.append(token)
        log_probability += token_probability


async def _diagnostic_choice(input_: PolicyInput, seed: int) -> tuple[CompleteAction, float]:
    if input_.decision.actions is None:
        raise CollectionError("diagnostic policy received a terminal decision")
    return _uniform_action(input_.decision.actions, Random(seed))


def _native_outcome(publication: Publication) -> str | None:
    if not publication.is_terminal:
        return None
    source, victory = publication.frame.get("outcome_source"), publication.frame.get("victory")
    if victory is True and source == "run_ended_victory":
        return "run_ended_victory"
    if victory is False and source in ("run_ended_defeat", "player_death_completed"):
        return wire_string(source)
    raise CollectionError("terminal publication lacks a verified native outcome")


def _confirms_trial(action: CompleteAction, publication: Publication) -> bool:
    if action.operation != "choose" or action.selected is None or len(action.selected) != 1:
        return False
    return any(
        get(row, "event_id") == "EVENT.TRIAL"
        and get(row, "page_key") == "ABANDON_RUN_CONFIRMATION.header"
        and get(row, "option_key") == "GENERIC_POPUP.confirm"
        and get(row, "ref") == action.selected[0]
        for row in as_rows(publication.extensions.get("choices")) or ()
    )


def _native_failure(frame: JSONObject) -> _Stop:
    detail = wire_string(frame.get("message")) or "native action failed"
    if frame.get("error_kind") == "rejection" and not any(
        key in frame for key in ("steps", "disclosures", "execution_progress")
    ):
        return _Stop("rejected", detail)
    return _Stop("interrupted", detail, False, as_object(frame.get("diagnostic")))


def _prepare(
    publication: Publication,
    ref: DecisionRef,
    catalog: DefinitionCatalog,
    publication_id: str,
    previous_model_deck: JSONValue = None,
) -> _Prepared:
    binding = BoundActions.bind(publication)
    sections = project_sections(
        publication, binding, canonical_card_parameters=catalog.canonical_card_parameters, model_view=True,
        index_scene=publication.is_typed and (binding.space is None or binding.space.has_choice),
        previous_model_deck=previous_model_deck,
    )
    scene_records = sections.scene_records
    if scene_records is not None:
        scene_records = publication.bind_prepared_scene(scene_records)
    return _Prepared(publication, binding, DecisionSnapshot(
        ref, publication.revision, catalog.id, publication_id, sections.canonical(), binding.space,
        publication.card_ref_scope, publication.inventory_values_source, publication.power_values_source,
        scene_records,
    ))


class _Projection:
    """Run independent publication bindings outside the native I/O loop."""

    def __init__(self, concurrency: int) -> None:
        self.slots = asyncio.Semaphore(concurrency) if concurrency else None
        self.active = 0
        self.peak_active = 0
        self.calls = 0

    async def prepare(
        self, publication: Publication, ref: DecisionRef, catalog: DefinitionCatalog, publication_id: str,
        previous_model_deck: JSONValue = None,
    ) -> tuple[_Prepared, float, float]:
        queued = perf_counter()

        def project() -> tuple[_Prepared, float]:
            started = perf_counter()
            prepared = _prepare(publication, ref, catalog, publication_id, previous_model_deck)
            return prepared, _milliseconds(started)

        self.calls += 1
        if self.slots is None:
            self.peak_active = 1
            prepared, work = project()
            return prepared, work, 0.0
        async with self.slots:
            self.active += 1
            self.peak_active = max(self.active, self.peak_active)
            try:
                prepared, work = await asyncio.to_thread(project)
            finally:
                self.active -= 1
        return prepared, work, max(0.0, _milliseconds(queued) - work)


class _Rollout:
    def __init__(
        self,
        session: EngineSession,
        writer: ArchiveWriter | MemoryTrajectory,
        start: _Prepared,
        catalog: DefinitionCatalog,
        identity: LiveArchiveIdentity,
        projection: _Projection,
        *,
        debug_validation: bool,
    ) -> None:
        self.session = session
        self.writer = writer
        self.current = start
        self.catalog = catalog
        self.identity = identity
        self.policy_ms = 0.0
        self.projection = projection
        self.debug_validation = debug_validation
        self.projection_work_ms = 0.0
        self.projection_wait_ms = 0.0
        self.archive_recording_ms = 0.0
        self.native_round_trip_ms = 0.0
        self.native_decode_ms = 0.0
        self.native_decode_queue_ms = 0.0
        self.native_request_encode_ms = 0.0
        self.native_response_bytes = 0
        self.native_model_timings: dict[str, float] = {}
        self.direct_writes = 0
        self.advance_writes = 0

    async def _send(self, command: JSONObject) -> EngineReply:
        if command.get("cmd") == "advance":
            self.advance_writes += 1
        else:
            self.direct_writes += 1
        reply = await self.session.send_reply(command)
        trace = reply.trace
        self.native_round_trip_ms += trace.round_trip_ms
        self.native_decode_ms += trace.response_decode_ms
        self.native_decode_queue_ms += trace.response_decode_queue_ms
        self.native_request_encode_ms += trace.request_encode_ms
        self.native_response_bytes += trace.response_bytes
        if trace.native is not None:
            for key in ("model_source_ms", "model_prepare_ms", "model_blob_pack_ms", "model_blob_append_ms",
                        "model_new_assets", "model_new_blob_bytes"):
                value = trace.native.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.native_model_timings[key] = self.native_model_timings.get(key, 0.0) + value
        return reply

    async def _commit(
        self,
        after: Publication,
        action: CompleteAction,
        evidence: ExecutionEvidence,
        sequence: int,
        *,
        behavior: ArchiveBehavior | None = None,
        automatic_index: int | None = None,
        completed: bool = True,
    ) -> None:
        before = self.current
        if not completed and after.is_terminal:
            raise CollectionError("unfinished automatic action published a terminal")
        outcome = _native_outcome(after)
        prepared, work, wait = await self.projection.prepare(
            after, DecisionRef(before.snapshot.ref.run_id, before.snapshot.ref.revision + 1),
            self.catalog, before.snapshot.publication_id, get(before.snapshot.observation.get("player"), "deck"),
        )
        self.projection_work_ms += work
        self.projection_wait_ms += wait
        archive_start = perf_counter()
        snapshot = self.writer.append(ArchiveTransition(
            before.snapshot, prepared.snapshot, action, _identifier(), sequence, self.identity.engine_sha256,
            progress=evidence.progress.milestones, disclosures=evidence.disclosures, behavior=behavior,
            automatic_index=automatic_index, outcome_source=outcome,
            disclosure_sources=evidence.disclosure_sources, disclosure_coverage=evidence.disclosure_coverage,
            collection_issues=evidence.collection_issues,
        ))
        self.archive_recording_ms += _milliseconds(archive_start)
        self.current = replace(prepared, snapshot=snapshot)

    async def _advance(self, budget: int) -> _Stop | None:
        before = self.current
        request: JSONObject = {"cmd": "advance", "revision": before.publication.revision, "max_steps": min(budget, 32)}
        reply = await self._send(request)
        body = reply.body
        if isinstance(body, dict) and body.get("type") == "error":
            return _native_failure(body)
        if not isinstance(body, (TypedAdvance, dict)):
            raise CollectionError("expected native advance receipt")
        return await self._consume_advance(reply, body, request)

    async def _consume_advance(
        self, reply: EngineReply, frame: JSONObject | TypedAdvance, request: JSONObject,
    ) -> _Stop | None:
        before = self.current
        receipt = AdvanceReceipt.parse(before.publication, frame, request)
        self.writer.record_automatic(
            reply.trace.sequence, before.snapshot.ref.revision, len(receipt.transitions), receipt.stop.value,
            reply.trace.response_type, command=reply.trace.command,
        )
        for index, step in enumerate(receipt.transitions):
            current = self.current
            space = current.binding.space
            if space is None or len(space.roots) != 1 or space.has_choice:
                raise CollectionError("automatic advance crosses a policy decision")
            action = space.roots[0].action
            if action is None or (self.debug_validation and (
                current.publication is not step.before
                or current.binding.route(action, current.publication.revision) != step.command
            )):
                raise CollectionError("automatic advance did not execute the bound singleton action")
            await self._commit(
                step.after, action, step.evidence, reply.trace.sequence, automatic_index=index, completed=step.completed,
            )
        if receipt.failure is not None:
            return _native_failure(receipt.failure)
        if receipt.stop is AdvanceStop.NO_PROGRESS:
            return _Stop("interrupted", "automatic advance did not change the native decision", False)
        if not receipt.transitions and receipt.stop is not AdvanceStop.PENDING:
            return _Stop("interrupted", "automatic advance returned an empty result", False)
        return _Stop("terminal") if self.current.publication.is_terminal else None

    async def _submit(
        self, action: CompleteAction, command: JSONObject, behavior: ArchiveBehavior | None, budget: int,
    ) -> _Stop | None:
        before = self.current
        confirms_trial = _confirms_trial(action, before.publication)
        continuation_budget = 0 if confirms_trial else min(budget - 1, 32)
        request = {
            **command, "advance": {"revision": before.publication.revision, "max_steps": continuation_budget},
        } if continuation_budget else command
        reply = await self._send(request)
        body = reply.body
        if isinstance(body, dict) and body.get("type") == "error":
            return _native_failure(body)
        if isinstance(body, dict) and body.get("type") == "abandon_result":
            if (confirms_trial and body.get("outcome") == "abandoned"
                    and not any(key in body for key in ("victory", "disclosures", "execution_progress"))):
                return _Stop("abandoned")
            return _Stop("interrupted", "unverified native abandonment", False)
        if confirms_trial:
            return _Stop("interrupted", "Trial confirmation has no verified abandonment", False)
        advance = None
        if isinstance(body, TypedActionAdvance):
            if not continuation_budget:
                raise CollectionError("unrequested fused action and advance receipt")
            body, advance = body.after, body.advance
        elif isinstance(body, dict) and body.get("type") == "action_advance_result":
            successor, advance = as_object(body.get("action_after")), as_object(body.get("advance"))
            if (not continuation_budget or body.keys() != {"type", "action_after", "advance"}
                    or successor is None or advance is None):
                raise CollectionError("invalid fused action and advance receipt")
            body = successor
        if isinstance(body, TypedDecision):
            after = Publication.from_typed(body)
        elif isinstance(body, dict):
            after = Publication.from_frame(body)
        else:
            raise CollectionError("expected the successor native decision")
        if not before.publication.is_direct_successor(after):
            raise CollectionError("native action has no unique direct successor")
        after = after.carrying_issues_from(before.publication)
        if advance is not None and (after.is_terminal or after.forced_command is None):
            raise CollectionError("fused action continued from a nonautomatic boundary")
        evidence = ExecutionEvidence.from_receipt(before.publication, command, after)
        await self._commit(after, action, evidence, reply.trace.sequence, behavior=behavior)
        if advance is not None:
            if isinstance(advance, dict) and advance.get("type") == "error":
                return replace(_native_failure(advance), reason="interrupted", boundary_known=False)
            return await self._consume_advance(reply, advance, {
                "cmd": "advance", "revision": after.revision, "max_steps": continuation_budget,
            })
        return _Stop("terminal") if after.is_terminal else None

    async def run(self, budget: int, policy: PolicyChoice, seed_for_revision: Callable[[int], int]) -> _Stop:
        while (remaining := budget - self.current.snapshot.ref.revision) > 0:
            input_ = self.writer.policy_input()
            if input_ is None:
                issue = self.writer.history_issue
                detail = issue.code if issue is not None else "policy history cannot represent the current decision"
                return _Stop("policy_failure", detail)
            space = input_.decision.actions
            if space is None:
                raise CollectionError("active rollout has no published actions")
            if self.current.publication.forced_command is not None:
                revision = self.current.snapshot.ref.revision
                if (stop := await self._advance(remaining)) is not None:
                    return stop
                if revision != self.current.snapshot.ref.revision:
                    continue

            behavior = None
            if space.has_choice:
                policy_start = perf_counter()
                try:
                    action, log_probability = await policy(input_, seed_for_revision(input_.decision.ref.revision))
                    if not isinstance(action, CompleteAction) or (
                        command := self.current.binding.route(action, self.current.publication.revision)
                    ) is None:
                        raise CollectionError("policy returned an action outside the current decision")
                    if self.identity.policy_id is None:
                        raise CollectionError("substantive decision lacks a behavior policy identity")
                    behavior = ArchiveBehavior(self.identity.policy_id, log_probability)
                except PolicyResourceError:
                    raise
                except Exception as error:  # The caller's policy is a failure boundary for this run.
                    return _Stop("policy_failure", str(error) or type(error).__name__)
                finally:
                    self.policy_ms += _milliseconds(policy_start)
            else:
                action = space.forced_action
                if action is None:
                    raise CollectionError("forced action does not identify a unique completion")
                command = self.current.binding.route(action, self.current.publication.revision)
                if command is None:
                    return _Stop("interrupted", "published action has no native route")
            if (stop := await self._submit(action, command, behavior, remaining)) is not None:
                return stop
        return _Stop("budget")

    def timings(self) -> JSONObject:
        return {
            "policy_wait_ms": self.policy_ms,
            "projection_work_ms": self.projection_work_ms,
            "projection_wait_ms": self.projection_wait_ms,
            "archive_recording_ms": self.archive_recording_ms,
            "native_round_trip_ms": self.native_round_trip_ms,
            "native_decode_ms": self.native_decode_ms,
            "native_decode_queue_ms": self.native_decode_queue_ms,
            "native_request_encode_ms": self.native_request_encode_ms,
            "native_response_bytes": self.native_response_bytes,
            **{f"native_{key}": value for key, value in self.native_model_timings.items()},
        }


class _GrpoPreparation:
    def __init__(self, plan: GrpoGroupPlan, consume: GrpoRunConsumer, captures: int, preparations: int) -> None:
        self.plan = plan
        self.consume = consume
        self.owner = asyncio.current_task()
        self.reports: list[GrpoSlotReport | None] = [None] * len(plan.slots)
        # An admitted slot holds its credit from native start through raw preparation.
        self.credits = asyncio.BoundedSemaphore(captures + preparations)
        self.queue = asyncio.Queue[tuple[GrpoSlotReport, VerifiedLiveRun, float]](maxsize=preparations)
        self.verified_runs = 0
        self.verified_decisions = 0
        self.qualification_ms = 0.0
        self.preparation_ms = 0.0
        self.admission_wait_ms = 0.0
        self.queue_wait_ms = 0.0
        self.peak_pending = 0
        self.last_capture = perf_counter()

    async def acquire(self) -> None:
        started = perf_counter()
        await self.credits.acquire()
        self.admission_wait_ms += _milliseconds(started)

    async def offer(self, slot: GrpoSlot, result: TrajectoryResult) -> bool:
        started = perf_counter()
        self.last_capture = started
        report, run = qualify_slot(self.plan, slot, result)
        del result
        self.qualification_ms += _milliseconds(started)
        self.reports[slot.group_slot] = report
        if run is None:
            return False

        decisions = len(run.policy_decisions)
        try:
            await self.queue.put((report, run, perf_counter()))
        except asyncio.CancelledError as error:
            # A cancelled Queue.put frame still owns its submitted item.
            clear_frames(error.__traceback__)
            raise
        finally:
            del run
        self.peak_pending = max(self.peak_pending, self.queue.qsize())
        self.verified_runs += 1
        self.verified_decisions += decisions
        return True

    async def prepare(self) -> None:
        while True:
            try:
                report, run, queued = await self.queue.get()
            except asyncio.QueueShutDown:
                return
            self.queue_wait_ms += _milliseconds(queued)
            started = perf_counter()
            failure = None
            try:
                await self.consume(report, run)
            except asyncio.CancelledError as error:
                if self.owner is None or self.owner.cancelling():
                    raise
                failure = f"GRPO preparation cancelled for slot {report.slot.group_slot}"
                clear_frames(error.__traceback__)
            except Exception as error:
                failure = f"GRPO preparation failed for slot {report.slot.group_slot}: {error}"
                clear_frames(error.__traceback__)
            finally:
                self.preparation_ms += _milliseconds(started)
                del run
            if failure is not None:
                raise CollectionError(failure)
            self.credits.release()

    def finish(self) -> tuple[tuple[GrpoSlotReport, ...], StreamedGrpoGroup | None]:
        reports = tuple(report for report in self.reports if report is not None)
        scores = qualified_scores(self.plan, reports)
        group = None
        if scores is not None:
            group = StreamedGrpoGroup(self.plan.plan_id, tuple(slot.run_id for slot in self.plan.slots), scores)
        return reports, group


class LiveCollector:
    """Owns a bounded native engine pool and its shared definition catalog."""

    def __init__(self, options: EngineOptions, concurrency: int) -> None:
        self.options = options
        self.concurrency = concurrency
        self._pool = EnginePool(options, concurrency)
        self._catalog: DefinitionCatalog | None = None
        self._runtime: RuntimeIdentity | None = None
        self._catalog_lock = asyncio.Lock()
        self._model_plan: preparation_pb.EncodingPlan | None = None

    async def prepare_model_columns(self, vocabulary: EntityVocabulary) -> None:
        catalog = await self.load_catalog()
        if vocabulary.definition_catalog_id != catalog.id:
            raise CollectionError("Source model vocabulary differs from the definition catalog")
        plan = encoding_plan(vocabulary, canonical_card_parameters=catalog.canonical_card_parameters)
        if self._model_plan is not None and self._model_plan.plan_id != plan.plan_id:
            raise CollectionError("Collector already uses another source model encoding plan")
        self._model_plan = plan

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        await self._pool.close()

    async def load_catalog(self) -> DefinitionCatalog:
        async with self._catalog_lock:
            if self._catalog is not None:
                return self._catalog
            lease = await self._pool.acquire()
            retained = False
            try:
                session = lease.session
                reply = await session.load_catalog()
                runtime = await session.load_identity()
                sources = await asyncio.to_thread(CatalogSources.read, self.options.repository)
                catalog = await asyncio.to_thread(
                    build_definition_catalog, reply.frame, sources, game_sha256=runtime.game_sha256,
                    source_id=digest_bytes(reply.payload),
                )
                catalog_runtime = catalog.runtime_identity
                if (catalog_runtime.engine_sha256 != runtime.engine_sha256
                        or catalog_runtime.game_sha256 != runtime.game_sha256
                        or catalog_runtime.progress_profile != runtime.progress_profile):
                    raise CollectionError("definition catalog runtime does not match the engine")
                self._runtime = runtime
                self._catalog = catalog
                retained = True
                return catalog
            finally:
                await lease.release(reuse=retained)

    def _identity(
        self, effective: EffectiveStart, session: EngineSession, runtime: RuntimeIdentity, *,
        run_id: str, startup: str, policy_id: str,
    ) -> LiveArchiveIdentity:
        expected = self._runtime
        if (expected is None or runtime.engine_sha256 != expected.engine_sha256
                or runtime.game_sha256 != expected.game_sha256 or runtime.progress_profile != expected.progress_profile):
            raise CollectionError("worker runtime identity differs from the shared definition catalog")
        return LiveArchiveIdentity(
            run_id, runtime.engine_sha256, runtime.game_sha256, effective.seed, effective.character,
            effective.ascension, effective.act_pool, self.options.locale, runtime.progress_profile, startup,
            session.runtime.crystal_sha256, policy_id,
            rng_mode=effective.rng_mode, rng_implementation=effective.rng_implementation,
        )

    async def prepare_grpo(
        self, seed: str, group_size: int, *, policy_id: str, policy_seed: int = 0,
        score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
    ) -> GrpoGroupPlan:
        if type(group_size) is not int or group_size < 2:
            raise CollectionError("GRPO requires at least two original slots")
        catalog = await self.load_catalog()
        lease = await self._pool.acquire()
        retained = False
        try:
            session = lease.session
            effective = await session.probe_start(seed)
            runtime = await session.load_identity()
            identity = self._identity(
                effective, session, runtime, run_id=_identifier(), startup=FRESH_PROCESS, policy_id=policy_id,
            )
            plan = GrpoGroupPlan.create(
                identity, catalog.id, group_size=group_size, policy_seed=policy_seed, score_target=score_target,
            )
            retained = True
            return plan
        finally:
            await lease.release(reuse=retained)

    async def _episode(
        self, output: Path, episode: _Episode, catalog: DefinitionCatalog, decision_budget: int, policy_id: str,
        policy: PolicyChoice, policy_seed: int, group_plan: GrpoGroupPlan | None, assets: ArchiveAssets | None,
        projection: _Projection, *, debug_validation: bool,
    ) -> TrajectoryResult:
        began = perf_counter()
        run_id = episode.run_id
        row: JSONObject = {
            "lane": episode.lane, "episode": episode.number, "seed": episode.seed, "run_id": run_id,
            "cold_process_ready": False, "reuse_started": False, "summary_missing": True,
        }
        if assets is not None:
            row["file"] = episode.filename
        slot = episode.slot
        if group_plan is not None and slot is not None:
            row["grpo_slot"] = group_plan.archive_slot(slot).to_json()
            row["start_id"] = group_plan.start_id

        def result(reason: str, failure: str | None, settled: TrajectoryResult | None = None) -> TrajectoryResult:
            run = settled.run if settled is not None else None
            if assets is None and group_plan is not None and slot is not None:
                if settled is None:
                    return BoundSlotResult(row, run, group_plan.plan_id, slot, reason, failure, None, None, False)
                assert isinstance(settled, MemoryTrajectoryResult)
                return BoundSlotResult(
                    row, run, group_plan.plan_id, slot, reason, failure,
                    settled.steps, settled.policy_decisions, settled.missing_behavior,
                )
            return TrajectoryResult(row, run)

        try:
            lease = await self._pool.acquire()
        except (EngineError, OSError, ValueError) as error:
            failure = str(error)
            row.update(stop="collection_failure", failed=True, failure=failure, wall_ms=_milliseconds(began))
            return result("collection_failure", failure)

        retained = False
        writer: ArchiveWriter | MemoryTrajectory | None = None
        stop: _Stop | None = None
        try:
            initial_session = lease.session
            row["cold_process_ready"] = initial_session.is_primed
            started = (await lease.start_run(episode.seed) if self._model_plan is None else
                       await lease.start_run(episode.seed, encoding_plan=self._model_plan))
            session = lease.session
            row.update(reuse_started=started.reused, cold_start_completed=not started.reused)
            if lease.warm_start_failure is not None:
                row["cold_process_ready"] = True
                row["warm_start_failure"] = {
                    "detail": str(lease.warm_start_failure), "trace": lease.warm_start_failure.trace.to_json(),
                }
            runtime = await session.load_identity()
            startup = REUSED_PROCESS if started.reused else FRESH_PROCESS
            identity = self._identity(started, session, runtime, run_id=run_id, startup=startup, policy_id=policy_id)
            if group_plan is not None and slot is not None:
                planned_identity = group_plan.identity(slot, startup=startup)
                if identity.start_id != planned_identity.start_id or (
                    identity.publication_id(catalog.id) != group_plan.publication_id
                ):
                    raise CollectionError("native start or publication disagrees with the GRPO slot plan")
                identity = planned_identity
            row.update(start_id=identity.start_id, seed=identity.seed, engine=identity.engine_sha256,
                       game=identity.game_sha256, rng_mode=identity.rng_mode,
                       rng_implementation=identity.rng_implementation)
            bootstrap: JSONObject = {
                "start": started.trace.to_json(), "run_start": started.run_start,
                "catalog_source": "borrowed_from_same_process" if started.reused else "verified_group_catalog",
            }
            if not started.reused:
                bootstrap["ready"] = session.ready
                bootstrap["preflight"] = [trace.to_json() for trace in session.startup_traces]
            initial, work, wait = await projection.prepare(
                started.publication, DecisionRef(run_id, 0), catalog, identity.publication_id(catalog.id),
            )
            bootstrap["initial_binding_ms"] = work + wait
            row.update(catalog_id=catalog.id, publication_id=initial.snapshot.publication_id,
                       start_round_trip_ms=started.trace.round_trip_ms, initial_binding_ms=bootstrap["initial_binding_ms"])
            if assets is None:
                writer = MemoryTrajectory(
                    identity, initial.snapshot, catalog=catalog.record, bootstrap=bootstrap,
                    validated_execution=True, debug_validation=debug_validation,
                )
            else:
                writer = ArchiveWriter(
                    output / episode.filename, assets, identity, initial.snapshot, catalog=catalog.record, bootstrap=bootstrap,
                    validated_execution=True, debug_validation=debug_validation,
                )
            writer.record_collection_issues(initial.publication.collection_issues)
            rollout = _Rollout(session, writer, initial, catalog, identity, projection, debug_validation=debug_validation)
            rollout.projection_work_ms = work
            rollout.projection_wait_ms = wait
            try:
                stop = await rollout.run(decision_budget, policy, lambda revision: episode.policy_seed(policy_seed, revision))
            except (EngineError, OSError, ValueError) as error:
                stop = _Stop("interrupted", str(error), False)
            finally:
                policy.finish(run_id)
            row["timings"] = rollout.timings()
            row["last_verified_native_step"] = {
                "revision": rollout.current.snapshot.ref.revision,
                "native_revision": rollout.current.publication.revision,
            }
            if stop.diagnostic is not None:
                row["native_failure_diagnostic"] = stop.diagnostic
            runtime_is_current = stop.boundary_known
            if runtime_is_current:
                try:
                    session.runtime.check_files()
                except EngineError as error:
                    runtime_is_current = False
                    stop = replace(stop, failure=str(error))
                    row["worker_retirement_reason"] = "runtime_changed"
            row["last_native_boundary_known"] = stop.boundary_known
            scope = wire_string(session.ready.get("run_progress_scope"))
            can_reuse = runtime_is_current and session.can_reuse
            close_start = perf_counter()
            if not runtime_is_current:
                row["exit"] = await session.retire()
                row["worker_disposition"] = "retired"
                if not stop.boundary_known:
                    row["worker_retirement_reason"] = "unknown_native_boundary"
                    row["unknown_native_outcome"] = stop.reason == "interrupted"
            elif can_reuse:
                row["exit"] = None
                row["worker_disposition"] = "retained"
            else:
                row["exit"] = await session.close()
                row["worker_disposition"] = "cooperative"
            row["close_wall_ms"] = 0.0 if can_reuse else _milliseconds(close_start)
            trajectory = writer.finalize(
                stop.reason, producer=session.runtime.producer, failure=stop.failure, run_progress_scope=scope,
                exit=row.get("exit"), process_retained=can_reuse,
            )
            retained = can_reuse
            row.update({key: trajectory.summary[key] for key in _EPISODE_EVIDENCE if key in trajectory.summary})
            counts = as_object(row.get("counts"))
            if counts is not None:
                row["counts"] = {**counts, "native_action_writes": rollout.direct_writes,
                                 "attempts": rollout.direct_writes, "automatic_advance_writes": rollout.advance_writes}
            row.update(stop=stop.reason, failed=stop.failure is not None, failure=stop.failure, summary_missing=False)
            return result(stop.reason, stop.failure, trajectory)
        except (EngineError, OSError, ValueError) as error:
            failure = str(error)
            row.update(stop="collection_failure", failed=True, failure=failure)
            if stop is not None and stop.failure is not None:
                row["finalization_failure"] = failure
                row["failure"] = failure = stop.failure
            if isinstance(error, StartFailure):
                row["start_failure"] = error.trace.to_json()
                row["unknown_native_outcome"] = error.outcome_unknown
            return result("collection_failure", failure)
        finally:
            if writer is not None:
                writer.close()
            row["wall_ms"] = _milliseconds(began)
            await lease.release(reuse=retained)

    async def collect(
        self, output: Path, seeds: Sequence[str], *, decision_budget: int, policy_id: str = DIAGNOSTIC_POLICY_ID,
        choose: PolicyChoice | None = None, policy_seed: int = 0, in_memory: bool = False,
        group_plan: GrpoGroupPlan | None = None, group_size: int | None = None,
        score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
        rollout_concurrency: int | None = None,
        projection_concurrency: int | None = None,
        on_verified_run: VerifiedRunCallback | None = None,
        consume_grpo_run: GrpoRunConsumer | None = None,
        preparation_concurrency: int = 1,
        debug_validation: bool = False,
    ) -> CollectionResult:
        """Capture original slots, optionally handing raw terminal runs to bounded consumers.

        A consumer owns its raw input only until it returns and may retain detached
        preparation results. Group and slot evidence stays in precommitted order.
        """
        if (not seeds or any(not seed.strip() for seed in seeds)
                or type(decision_budget) is not int or decision_budget <= 0
                or type(policy_seed) is not int or not 0 <= policy_seed < 2**64
                or not policy_id.strip()):
            raise CollectionError("collection needs nonempty seeds and policy, a positive budget, and a UInt64 policy seed")
        if choose is None and policy_id != DIAGNOSTIC_POLICY_ID:
            raise CollectionError("collection needs a chooser for the named behavior policy")
        policy = choose if choose is not None else StatelessPolicy(_diagnostic_choice)
        if group_size is not None and group_plan is not None:
            raise CollectionError("collection expects either a group size or a precommitted group plan")
        if (group_size is not None or group_plan is not None) and len(seeds) != 1:
            raise CollectionError("a GRPO group needs one common effective start seed")
        if group_plan is not None and (
            group_plan.start.rng_mode != self.options.rng_mode
            or group_plan.start.rng_implementation != NATIVE_RNG_IMPLEMENTATION
        ):
            raise CollectionError("collection RNG mode or implementation differs from the GRPO plan")
        if consume_grpo_run is not None and (
            (group_size is None and group_plan is None) or not in_memory or on_verified_run is not None
            or type(preparation_concurrency) is not int or preparation_concurrency <= 0
        ):
            raise CollectionError("streamed preparation requires a memory GRPO group and positive consumer concurrency")
        began = perf_counter()
        catalog = await self.load_catalog()
        if group_size is not None:
            group_plan = await self.prepare_grpo(
                seeds[0], group_size, policy_id=policy_id, policy_seed=policy_seed, score_target=score_target,
            )
        if group_plan is not None and (group_plan.catalog_id != catalog.id or group_plan.policy_id != policy_id):
            raise CollectionError("collection catalog or policy differs from the GRPO plan")
        if rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0):
            raise CollectionError("rollout concurrency must be a positive integer")
        rollout_concurrency = min(rollout_concurrency or self.concurrency, self.concurrency)
        if projection_concurrency is None:
            projection_concurrency = 0
        if type(projection_concurrency) is not int or projection_concurrency < 0:
            raise CollectionError("projection concurrency must be a nonnegative integer")
        projection = _Projection(projection_concurrency)
        if group_plan is not None:
            episodes = [[_Episode(slot.group_slot + 1, 1, seeds[0], 1, slot)] for slot in group_plan.slots]
        else:
            episodes = [
                [_Episode(lane + 1, index + 1, seed, len(seeds)) for index, seed in enumerate(seeds)]
                for lane in range(self.concurrency)
            ]
        capture_workers = min(rollout_concurrency, len(episodes))
        preparation_workers = min(preparation_concurrency, len(episodes)) if consume_grpo_run is not None else 0
        preparation = (
            _GrpoPreparation(group_plan, consume_grpo_run, capture_workers, preparation_workers)
            if group_plan is not None and consume_grpo_run is not None else None
        )
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise CollectionError(f"collection output must be empty: {output}")
        # Each disk run refers to one authoritative catalog and asset ledger.
        if not in_memory:
            _write_json(output / CATALOG_FILENAME, catalog.record)
        if group_plan is not None:
            _write_json(output / "grpo-plan.json", group_plan.to_json())
        results: list[list[TrajectoryResult]] = [[] for _ in episodes]
        lanes = iter(enumerate(episodes))

        with nullcontext() if in_memory else ArchiveAssets.open(output / ASSETS_FILENAME) as assets:
            async def capture() -> None:
                for index, lane in lanes:
                    for episode in lane:
                        handed_off = False
                        if preparation is not None:
                            await preparation.acquire()
                        try:
                            result = await self._episode(
                                output, episode, catalog, decision_budget, policy_id, policy,
                                policy_seed, group_plan, assets, projection, debug_validation=debug_validation,
                            )
                            if preparation is None:
                                results[index].append(result)
                                if result.run is not None and on_verified_run is not None:
                                    await on_verified_run(result.run)
                            else:
                                if episode.slot is None:
                                    raise CollectionError("streamed preparation lacks an original slot")
                                results[index].append(TrajectoryResult(result.summary, None))
                                try:
                                    handed_off = await preparation.offer(episode.slot, result)
                                finally:
                                    del result
                        finally:
                            if preparation is not None and not handed_off:
                                preparation.credits.release()

            preparation_failure = None
            try:
                async with asyncio.TaskGroup() as tasks:
                    if preparation is not None:
                        for _ in range(preparation_workers):
                            tasks.create_task(preparation.prepare())
                    captures = [tasks.create_task(capture()) for _ in range(capture_workers)]
                    for worker in captures:
                        await worker
                    if preparation is not None:
                        preparation.queue.shutdown()
            except ExceptionGroup as errors:
                if all(isinstance(error, PolicyResourceError) for error in errors.exceptions):
                    raise errors.exceptions[0] from errors
                if (preparation is None or len(errors.exceptions) != 1
                        or not isinstance(errors.exceptions[0], CollectionError)):
                    raise
                preparation_failure = errors.exceptions[0]
            finally:
                if preparation is not None:
                    preparation.queue.shutdown(immediate=True)
            if preparation_failure is not None:
                raise preparation_failure

        preparation_tail_ms = _milliseconds(preparation.last_capture) if preparation is not None else 0
        flat = [result for lane in results for result in lane]
        streamed_group = None
        if preparation is not None:
            slot_reports, streamed_group = preparation.finish()
            runs: tuple[VerifiedLiveRun, ...] = ()
            group = None
            verified_runs = preparation.verified_runs
            verified_decisions = preparation.verified_decisions
        else:
            qualification = qualify_group(group_plan, flat) if group_plan is not None else None
            slot_reports = qualification.slots if qualification is not None else ()
            runs = qualification.complete_runs if qualification is not None else tuple(
                result.run for result in flat if result.run is not None
            )
            group = qualification.group if qualification is not None else None
            verified_runs = len(runs)
            verified_decisions = sum(len(run.policy_decisions) for run in runs)
        manifest_group = streamed_group if streamed_group is not None else group
        counts: Counter[str] = Counter()
        timings: dict[str, float] = {}
        for result in flat:
            if isinstance(raw := result.summary.get("counts"), dict):
                counts.update({key: value for key, value in raw.items() if type(value) is int})
            if isinstance(raw := result.summary.get("timings"), dict):
                for key, value in raw.items():
                    if type(value) in (int, float):
                        timings[key] = timings.get(key, 0.0) + value
        failed = sum(result.summary.get("failed") is True for result in flat)
        reported = sum(result.summary.get("summary_missing") is False for result in flat)
        wall = _milliseconds(began)
        manifest: JSONObject = {
            "type": "online_group_summary", "failed": bool(failed), "requested_lanes": len(episodes),
            "rollout_concurrency": rollout_concurrency, "seed": seeds[0], "seeds": list(seeds),
            "rng_mode": self.options.rng_mode, "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
            "per_lane_submission_cap": decision_budget, "planned_episodes": len(flat), "reported_episodes": reported,
            "failed_episodes": failed, "episodes_without_summary": len(flat) - reported,
            "cold_processes_ready": sum(result.summary.get("cold_process_ready") is True for result in flat),
            "reused_starts": sum(result.summary.get("reuse_started") is True for result in flat),
            "warm_start_failures": sum("warm_start_failure" in result.summary for result in flat),
            "cold_fallback_starts": sum(
                "warm_start_failure" in result.summary and result.summary.get("cold_start_completed") is True
                for result in flat
            ),
            "unknown_native_outcomes": sum(result.summary.get("unknown_native_outcome") is True for result in flat),
            "counts": dict(counts), "wall_ms": wall,
            "timings": {
                **timings, "projection_configured_concurrency": projection_concurrency,
                "projection_peak_in_flight": projection.peak_active, "projection_calls": projection.calls,
            },
            "trusted_substantive_decisions_per_second": 1000 * counts["substantive"] / wall if wall else 0,
            "model": {"policy_id": policy_id, "history_schema": HISTORY_SCHEMA},
            "verified_training_target": ArchiveScoreTarget.VICTORY_BINARY.value,
            "verified_training_eligible_runs": verified_runs,
            "verified_training_eligible_decisions": verified_decisions,
            "catalog": {"id": catalog.id},
            "lanes": [
                lane[0].summary if len(lane) == 1 else {
                    "lane": index + 1, "episodes": [result.summary for result in lane],
                }
                for index, lane in enumerate(results)
            ],
        }
        if group_plan is not None:
            failures = Counter(
                slot.stop if slot.failure_code == "collection_failure" and slot.stop != "terminal" else slot.failure_code
                for slot in slot_reports if slot.failure_code is not None
            )
            manifest["grpo"] = {
                "plan_file": "grpo-plan.json", "group_complete": manifest_group is not None,
                "attempted_groups": 1, "complete_groups": int(manifest_group is not None), "plan_id": group_plan.plan_id,
                "score_target": group_plan.score_target.value, "failures": dict(failures),
                "victories": sum(slot.outcome is not None and slot.outcome.result == "victory" for slot in slot_reports),
                "defeats": sum(slot.outcome is not None and slot.outcome.result == "defeat" for slot in slot_reports),
                "group": manifest_group.to_json() if manifest_group is not None else None,
                "slots": [slot.to_json() for slot in slot_reports],
            }
        if preparation is not None:
            manifest["grpo_pipeline"] = {
                "preparation_concurrency": preparation_workers, "peak_pending_runs": preparation.peak_pending,
                "capture_wall_ms": (preparation.last_capture - began) * 1000,
                "capture_admission_wait_ms": preparation.admission_wait_ms, "qualification_ms": preparation.qualification_ms,
                "preparation_queue_wait_ms": preparation.queue_wait_ms, "preparation_ms": preparation.preparation_ms,
                "preparation_tail_ms": preparation_tail_ms,
            }
        if not in_memory:
            manifest["catalog"] = {
                "id": catalog.id, "file": CATALOG_FILENAME, "bytes": (output / CATALOG_FILENAME).stat().st_size,
            }
            manifest["assets"] = {"file": ASSETS_FILENAME, "bytes": (output / ASSETS_FILENAME).stat().st_size}
        _write_json(output / "summary.json", manifest)
        return CollectionResult(manifest, runs, group, streamed_group, slot_reports)


async def collect_diagnostic(
    options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
    debug_validation: bool = False,
) -> JSONObject:
    """Collect the native diagnostic archive with the reproducible legal policy."""
    async with LiveCollector(options, lanes) as collector:
        result = await collector.collect(output, seeds, decision_budget=decision_budget, debug_validation=debug_validation)
    return result.manifest
