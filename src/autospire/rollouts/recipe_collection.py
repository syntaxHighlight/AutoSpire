"""Collect numeric policy trajectories directly from the native recipe session."""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from math import isfinite, log
from pathlib import Path
from random import Random
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, Self, cast, runtime_checkable
from uuid import uuid4

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine import GAME_BUILD, RunTarget
from autospire.engine.catalog import (
    CatalogSources,
    DefinitionCatalog,
    build_definition_catalog,
)
from autospire.engine.session import (
    EngineOptions,
    EnginePool,
    EngineSession,
    RecipeChoicePrefix,
)
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import CommandTrace, EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue
from autospire.recipe_wire import (
    AdvanceStop,
    RecipeContinuity,
    RecipeWireReply,
    RecipeWireSuccessor,
)
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.representation.packing import settled_action
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    ScoredChoicePrefix,
    bind_choice_prefixes,
    forced_recipe_action,
)
from autospire.representation.scene_layout import SceneLayout
from autospire.representation.vocabulary import EntityVocabulary
from autospire.rng import NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts.qualification import (
    GrpoGroupPlan,
    GrpoSlot,
    GrpoSlotReport,
    online_policy_seed,
    qualified_scores,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    ArchiveScoreTarget,
    LiveArchiveError,
    NativeMilestones,
    native_progress_score,
    native_score,
)
from autospire.training.critic_credit import CriticCreditStep

if TYPE_CHECKING:
    from autospire.engine.rust_session import RustEngineSession
    from autospire.torch_model.recipe_runtime import RecipeActor

type RecipeSample = tuple[int, RecipeSelection, float] | tuple[int, RecipeSelection, float, PreparedRecipeDecision]
type RecipePrefixPublisher = Callable[[int, tuple[int, ...], int | None], Awaitable[RecipeChoicePrefix]]


class RecipeChooser(Protocol):
    async def __call__(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
    ) -> RecipeSample: ...


type PreparedRoot = tuple[PreparedRecipeDecision, float]
type PrepareRoot = Callable[[DecisionRecipes, SceneLayout | None, str | None], PreparedRoot]


@runtime_checkable
class _PreparingChooser(RecipeChooser, Protocol):
    def prepare_root(self, decision: DecisionRecipes, layout: SceneLayout | None, character: str | None) -> PreparedRoot:
        """Prepare CPU inputs and return the worker service time in seconds."""
        ...

    async def __call__(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None, prepared: PreparedRoot | None = None,
    ) -> RecipeSample: ...


@dataclass(frozen=True, slots=True)
class RecipeEpisode:
    run_id: str
    steps: tuple[RecipeStep, ...]
    behavior_logps: tuple[float, ...]
    outcome: ArchiveOutcome
    progress: NativeMilestones | None
    ascension: int
    policy_id: str
    critic_inputs: tuple[CriticInputs | None, ...] | None = None
    critic_move_vocabulary_id: str | None = None
    critic_move_count: int = 0
    critic_credit: tuple[CriticCreditStep, ...] | None = None
    native_trajectory: object | None = field(default=None, repr=False, compare=False)

    def score(self, target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS) -> float | None:
        return native_score(target, self.outcome, self.progress, self.ascension)


@dataclass(frozen=True, slots=True)
class RecipeGroupResult:
    manifest: JSONObject
    reports: tuple[GrpoSlotReport, ...]
    episodes: tuple[RecipeEpisode | None, ...]
    scores: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class RecipeEvaluation:
    manifest: JSONObject
    episodes: tuple[RecipeEpisode | None, ...]


@dataclass(slots=True)
class _Pending:
    decision: DecisionRecipes
    sample: RecipeSample
    continuity: RecipeContinuity | None
    critic_inputs: CriticInputs | None
    critic_credit: CriticCreditStep | None
    choice_prefixes: tuple[ScoredChoicePrefix, ...]
    selection_override: RecipeSelection


@dataclass(slots=True)
class _Progress:
    known: bool = True
    floors: list[int] = field(default_factory=lambda: [0, 0, 0])
    bosses: list[int] = field(default_factory=lambda: [0, 0, 0])

    def add(self, progress: wire.ExecutionProgress | None, *, aggregate: bool) -> bool:
        if progress is None:
            self.known = False
            return False
        change = progress.change
        assert change is not None
        if change.field == "zero":
            return False
        delta = change.value
        floors, bosses = delta.floors_by_act, delta.bosses_by_act
        if (len(floors) != 3 or len(bosses) != 3
                or not (any(floors) or any(bosses))
                or not aggregate and (sum(floors) > 1 or sum(bosses) > 1 or any(floors) and any(bosses) and floors != bosses)):
            raise RecipeError("Invalid recipe execution progress delta")
        for act in range(3):
            self.floors[act] += floors[act]
            self.bosses[act] += bosses[act]
        return True

    def total(self) -> NativeMilestones | None:
        if not self.known:
            return None
        a, b, c = self.floors
        x, y, z = self.bosses
        return NativeMilestones((a, b, c), (x, y, z))


class _Ledger:
    """Commit one history step per settled action. Only chunked transports need a pending action."""

    def __init__(
        self, current: DecisionRecipes, *, audit: bool = False, collect_critic_inputs: bool = False,
        record_steps: bool = True, character: str | None = None, native_opening: RecipeWireSuccessor | None = None,
    ) -> None:
        self.current = current
        self.character = character
        self.native_settlement = native_opening is not None
        self.forced = None if self.native_settlement else forced_recipe_action(current)
        self.native_steps = self.native_forced_steps = 0
        self.seen = {current.revision}
        self.steps: list[RecipeStep] = []
        self.logps: list[float] = []
        self._record_steps = record_steps
        self.critic_inputs: list[CriticInputs | None] | None = [] if collect_critic_inputs else None
        self.critic_credit: list[CriticCreditStep] | None = [] if collect_critic_inputs else None
        self._in_combat = collect_critic_inputs and ("combat", 1) in current.sections
        self._battle = 0 if self.native_settlement else int(self._in_combat)
        self._score_before = 0.0
        self.current_critic_inputs: CriticInputs | None = None
        self.pending: _Pending | None = None
        self.substantive = 0
        self.progress = _Progress()
        self.outcome: ArchiveOutcome | None = None
        self.evidence: list[JSONValue] | None = [] if audit else None
        self.initial_revision = current.revision
        self.timings: defaultdict[str, float] = defaultdict(float)

        if native_opening is not None:
            self._check_domain(current, native_opening)
            self._advance(current, native_opening)

    @property
    def count(self) -> int:
        return len(self.seen) - 1 + self.native_forced_steps

    def trace(self, trace: CommandTrace) -> None:
        self.timings["native_response_bytes"] += trace.response_bytes
        self.timings["native_round_trip_ms"] += trace.round_trip_ms
        self.timings["native_decode_ms"] += trace.response_decode_ms
        self.timings["native_request_encode_ms"] += trace.request_encode_ms
        if trace.native is not None:
            for name, value in trace.native.items():
                if (name.startswith("recipe_") or name == "public_columns_ms") and isinstance(value, (int, float)):
                    self.timings["native_" + name] += value

    @staticmethod
    def _check_domain(after: DecisionRecipes, receipt: RecipeWireSuccessor) -> None:
        if receipt.completed is False and receipt.victory is not None:
            raise RecipeError("Pending recipe action published a terminal outcome")
        assert after.routes is not None
        if bool(after.routes.actions or after.routes.choice) != (receipt.victory is None):
            raise RecipeError("Recipe action domain disagrees with the native outcome")

    def _advance(self, after: DecisionRecipes, receipt: RecipeWireSuccessor) -> None:
        progress_changed = self.progress.add(receipt.execution_progress, aggregate=self.native_settlement)
        if self.critic_credit is not None:
            if not self.progress.known:
                self.critic_credit = None
            else:
                if progress_changed:
                    progress = self.progress.total()
                    assert progress is not None
                    self._score_before = native_progress_score(progress)
                in_combat = ("combat", 1) in after.sections
                if self.native_settlement:
                    self._battle += receipt.native_battles
                elif in_combat and not self._in_combat:
                    self._battle += 1
                self._in_combat = in_combat
        self.native_steps += receipt.native_steps
        self.native_forced_steps += receipt.native_forced_steps
        self.current = after
        self.seen.add(after.revision)
        if receipt.victory is not None:
            assert receipt.outcome_source is not None
            self.outcome = ArchiveOutcome("victory" if receipt.victory else "defeat", receipt.outcome_source)
        self.forced = forced_recipe_action(after) if not self.native_settlement and self.outcome is None else None

    def _record(
        self, decision: DecisionRecipes, sample: RecipeSample, proof: RecipeContinuity | None,
        critic_inputs: CriticInputs | None, credit: CriticCreditStep | None,
        prefixes: tuple[ScoredChoicePrefix, ...], selection_override: RecipeSelection,
    ) -> None:
        pairs = proof.pairs if proof is not None else ()
        targets = RecipeTargets(
            tuple(i for i, _ in pairs), self.current.entities, tuple(j for _, j in pairs),
            proof.removed_rows if proof is not None else (),
            _from_native=self.current.native_frame is not None and decision.native_frame is not None,
        )
        ordinal, selected, probability = sample[:3]
        prepared = sample[3] if len(sample) == 4 else None
        self.steps.append(RecipeStep(
            decision, ordinal, selected, targets, prepared, after=self.current,
            history_action=settled_action(prepared, ordinal) if prepared is not None else None,
            choice_prefixes=prefixes, character=self.character, selection_override=selection_override,
        ))
        if not self.native_settlement or self.evidence is not None:
            self.logps.append(probability)
        if self.critic_inputs is not None:
            self.critic_inputs.append(critic_inputs)
        if self.critic_credit is not None:
            assert credit is not None
            self.critic_credit.append(credit)

    def commit(
        self, after: DecisionRecipes, receipt: RecipeWireSuccessor, continuity: RecipeContinuity | None,
        sample: RecipeSample | None, sequence: int, automatic_index: int | None,
        *, choice_prefixes: tuple[ScoredChoicePrefix, ...] = (),
    ) -> None:
        before = self.current
        if after.revision in self.seen or receipt.recovered_from is not None or receipt.run_start is not None:
            raise RecipeError("Recipe action has no unique direct successor in this run")
        self._check_domain(after, receipt)
        if sample is not None:
            route, selection, logp = sample[:3]
            credit = None
            if self._record_steps and self.critic_credit is not None:
                credit = CriticCreditStep(self._score_before, self._in_combat, self._battle)
            self._advance(after, receipt)
            self.substantive += 1
            if self._record_steps:
                if self.forced is None:
                    self._record(before, sample, continuity, self.current_critic_inputs, credit,
                                 choice_prefixes, receipt.selection_override)
                else:
                    self.pending = _Pending(
                        before, sample, continuity, self.current_critic_inputs, credit, choice_prefixes, receipt.selection_override,
                    )
        else:
            if self.forced is None:
                raise RecipeError("Native advance crossed a substantive recipe decision")
            route, selection = self.forced
            logp = None
            self._advance(after, receipt)
            if self.pending is not None:
                pending = self.pending
                proof = pending.continuity
                pending.continuity = proof.then(continuity) if proof is not None and continuity is not None else None
                if self.forced is None:
                    self._record(pending.decision, pending.sample, pending.continuity, pending.critic_inputs,
                                 pending.critic_credit, pending.choice_prefixes, pending.selection_override)
                    self.pending = None
        if self.evidence is not None:
            self.evidence.append({
                "before": before.revision, "after": after.revision, "sequence": sequence,
                "automatic_index": automatic_index, "route": route,
                "selection": None if selection is None else list(selection), "behavior_logp": logp,
                "completed": receipt.completed, "choice_domains": [list(domain) for _, domain, _ in choice_prefixes],
            })

    def audit_behavior(self) -> None:
        """Independently compare folded training positions to the recorded native submissions."""
        assert self.evidence is not None
        recorded = [record for record in self.evidence if isinstance(record, dict) and record["behavior_logp"] is not None]
        # An interrupted final action can still await its forced suffix.
        if self.pending is not None:
            recorded = recorded[:-1]
        for step, logp, record in zip(self.steps, self.logps, recorded, strict=True):
            if (record["before"] != step.decision.revision or record["route"] != step.command_ordinal
                    or record["selection"] != (list(step.selection) if step.selection is not None else None)
                    or record["choice_domains"] != [list(domain) for _, domain, _ in step.choice_prefixes]
                    or record["behavior_logp"] != logp):
                raise RecipeError("Recorded recipe behavior disagrees with settled history")


def _settle_reply(
    body: RecipeWireReply, vocabulary: RecipeVocabulary, ledger: _Ledger, sample: RecipeSample | None,
    sequence: int, choice_prefixes: tuple[ScoredChoicePrefix, ...], move_count: int,
    budget: int, prepare_root: PrepareRoot | None,
) -> tuple[float, tuple[str, str | None] | None, PreparedRoot | None]:
    started = perf_counter()
    bound = body.bind_with_continuity(vocabulary, ledger.current)
    critic_inputs = body.bind_critic_inputs(
        vocabulary, bound[-1][0], requested=ledger.critic_inputs is not None, move_count=move_count,
    )
    if ledger.native_settlement:
        (after, proof), = bound
        ledger.commit(after, body.successors[0], proof, sample, sequence, None, choice_prefixes=choice_prefixes)
    else:
        for index, ((after, proof), successor) in enumerate(zip(bound, body.successors, strict=True)):
            ledger.commit(after, successor, proof, None if index else sample, sequence,
                          index - 1 if index else None, choice_prefixes=() if index else choice_prefixes)
    ledger.current_critic_inputs = critic_inputs
    elapsed = _milliseconds(started)
    if body.failure is not None:
        return elapsed, ("interrupted", body.failure.message), None
    if body.stop is AdvanceStop.NO_PROGRESS:
        return elapsed, ("interrupted", "automatic recipe advance made no progress"), None
    if issues := next((s.collection_issues for s in body.successors if s.collection_issues), ()):
        return elapsed, ("policy_failure", ", ".join(issues)), None
    if ledger.outcome is not None:
        return elapsed, ("terminal", None), None
    if prepare_root is None or ledger.forced is not None or ledger.substantive >= budget:
        return elapsed, None, None
    layout = ledger.steps[-1].after_scene if ledger.steps else None
    try:
        prepared = prepare_root(ledger.current, layout, ledger.character)
    except (EngineError, PolicyResourceError):
        raise
    except Exception as error:  # noqa: BLE001 - Match the per-slot policy failure boundary in _play.
        return elapsed, ("policy_failure", str(error) or type(error).__name__), None
    return elapsed, None, prepared


async def _play(
    session: EngineSession, ledger: _Ledger, vocabulary: RecipeVocabulary, run_id: str,
    budget: int, choose: RecipeChooser, seed_for: Callable[[int], int],
    *, host_executor: ThreadPoolExecutor | None = None, character: str | None = None,
    settlement_timeout: float = 120,
) -> tuple[str, str | None]:
    native_session = cast("RustEngineSession", session) if ledger.native_settlement else None
    published_prefixes: list[tuple[int, RecipeChoicePrefix]] = []

    async def publish_prefix(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        published, trace = await session.publish_recipe_prefix(ledger.current, route, picks, target)
        ledger.trace(trace)
        published_prefixes.append((route, published))
        return published

    if ledger.outcome is not None:
        return "terminal", None

    # A transport chunk can end mid-settlement. Only policy decisions spend
    # budget or advance the seed stream, including after a forced opening.
    preparing = choose if isinstance(choose, _PreparingChooser) else None
    prepare_root = preparing.prepare_root if preparing is not None else None
    prepared = None
    continuation = 32
    deadline = perf_counter() + settlement_timeout
    while ledger.substantive < budget or ledger.forced is not None:
        sample = None
        choice_prefixes = ()
        if ledger.forced is None:
            published_prefixes.clear()
            started = perf_counter()
            try:
                seed = seed_for(ledger.substantive)
                if preparing is not None:
                    sample = await preparing(
                        run_id, ledger.current, ledger.steps, seed, publish_prefix, character=character, prepared=prepared,
                    )
                else:
                    sample = await choose(run_id, ledger.current, ledger.steps, seed, publish_prefix, character=character)
                route, selection, logp = sample[:3]
                routes = ledger.current.routes
                assert routes is not None
                choice = routes.actions[route].choice if route < len(routes.actions) else routes.choice
                if choice is not None:
                    choice_prefixes = bind_choice_prefixes(selection, [view.legal for _, view in published_prefixes])
                if len(choice_prefixes) != len(published_prefixes) or any(
                    issued_route != route or view.selection != picks
                    for (issued_route, view), (picks, _, _) in zip(published_prefixes, choice_prefixes, strict=True)
                ):
                    raise RecipeError("Policy selection disagrees with the published choice path")
                if isinstance(logp, bool) or not isfinite(logp) or logp > 0:
                    raise RecipeError("Invalid behavior log probability")
                if len(sample) == 4 and sample[3].decision is not ledger.current:
                    raise RecipeError("Prepared recipe action belongs to another decision")
            except (EngineError, PolicyResourceError):
                raise
            except Exception as error:  # noqa: BLE001 - a caller policy failure applies only to its slot
                return "policy_failure", str(error) or type(error).__name__
            finally:
                ledger.timings["policy_ms"] += _milliseconds(started)
            deadline = perf_counter() + settlement_timeout
        else:
            if perf_counter() >= deadline:
                return "interrupted", "automatic recipe settlement timed out"
            route, selection = ledger.forced
        if native_session is not None:
            assert sample is not None
            native_session.record_behavior(sample[2])
            reply = await native_session.send_recipe_action(ledger.current.revision, route, selection)
        else:
            reply = await session.send_recipe_action(ledger.current.revision, route, selection, max_steps=continuation)
        ledger.trace(reply.trace)
        body = reply.body
        if isinstance(body, dict):
            if body == {"type": "abandon_result", "outcome": "abandoned"}:
                return "abandoned", None
            if body.get("type") == "error":
                stop = "rejected" if body.get("error_kind") == "rejection" else "interrupted"
                return stop, str(body.get("message", "native action failed"))
        if not isinstance(body, RecipeWireReply) or body.kind not in (
            wire.RecipeReply.Kind.DECISION, wire.RecipeReply.Kind.ACTION_ADVANCE,
        ):
            raise RecipeError("Expected native action recipe receipt")
        if len(body.successors) - 1 > continuation:
            raise RecipeError("Native recipe continuation exceeds the requested budget")
        work = asyncio.get_running_loop().run_in_executor(
            host_executor, _settle_reply, body, vocabulary, ledger, sample,
            reply.trace.sequence, choice_prefixes, session.critic_move_count, budget, prepare_root,
        )
        try:
            elapsed, stop, prepared = await asyncio.shield(work)
        except asyncio.CancelledError:
            # Cleanup reads this ledger. Even repeated cancellation must drain the writer first.
            while not work.done():
                try:
                    await asyncio.shield(asyncio.gather(work, return_exceptions=True))
                except asyncio.CancelledError:
                    continue
            raise
        ledger.timings["recipe_binding_and_settlement_ms"] += elapsed
        if stop is not None:
            return stop
    return "budget", None


@dataclass(slots=True)
class _Attempt:
    row: JSONObject
    run: RecipeEpisode | None = None


@dataclass(frozen=True, slots=True)
class _ScheduledSeed:
    seed: str
    position: int
    policy_lane: int
    policy_episode: int


class CollectionError(ValueError):
    """Collection inputs or native boundaries cannot satisfy the rollout contract."""


class PolicyResourceError(RuntimeError):
    """The policy cannot continue collection within its resource budget."""


def _identifier() -> str:
    return str(uuid4()).upper()


def _milliseconds(since: float) -> float:
    return (perf_counter() - since) * 1000


def _write_json(path: Path, content: JSONObject) -> None:
    payload = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    with path.open("xb") as output:
        output.write(payload)


def _collection_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise CollectionError(f"collection output must be empty: {output}")


def recipe_vocabulary(catalog: DefinitionCatalog | InstalledVocabulary) -> RecipeVocabulary:
    if isinstance(catalog, InstalledVocabulary):
        return RecipeVocabulary(catalog, catalog.plan.table_size)
    return RecipeVocabulary.from_entities(
        EntityVocabulary.from_catalog(catalog.record, GAME_BUILD), catalog.canonical_card_parameters,
    )


class RecipeCollector:
    """Own the shared definition catalog and lease native recipe sessions."""

    def __init__(self, options: EngineOptions, concurrency: int, *, critic_inputs: bool = False) -> None:
        self.options = options
        self.concurrency = concurrency
        self._pool = EnginePool(options, concurrency)
        self._catalog: DefinitionCatalog | InstalledVocabulary | None = None
        self._round_stats: JSONObject = {}
        self._catalog_lock = asyncio.Lock()
        self._collect_critic_inputs = critic_inputs
        self._critic_move_vocabulary: tuple[str, int] | None = None
        workers = host_workers().settle
        self._host_executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="autospire-rollout")

    def native_stats(self) -> JSONObject:
        return self._round_stats or dict(self._pool.native_stats())

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        try:
            await self._pool.close()
        finally:
            self._host_executor.shutdown()

    async def load_catalog(self) -> DefinitionCatalog | InstalledVocabulary:
        async with self._catalog_lock:
            if self._catalog is not None:
                return self._catalog
            lease = await self._pool.acquire()
            retained = False
            try:
                session = lease.session
                from autospire.engine.rust_session import RustEngineSession

                if isinstance(session, RustEngineSession):
                    catalog = await session.load_catalog()
                else:
                    profiles = await session.load_catalog()
                    sources = await asyncio.to_thread(CatalogSources.read, self.options.repository)
                    catalog = await asyncio.to_thread(build_definition_catalog, profiles, sources)
                self._catalog = catalog
                retained = True
                return catalog
            finally:
                await lease.release(reuse=retained)

    async def prepare_grpo(
        self, seed: str, group_size: int, *, policy_id: str, policy_seed: int = 0,
        score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
        target: RunTarget | None = None,
    ) -> GrpoGroupPlan:
        plan, = await self.prepare_grpo_round(
            [(seed, target)], group_size, policy_id=policy_id, policy_seed=policy_seed, score_target=score_target,
        )
        return plan

    async def prepare_grpo_round(
        self, openings: Sequence[tuple[str, RunTarget | None]], group_size: int, *, policy_id: str, policy_seed: int = 0,
        score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
    ) -> list[GrpoGroupPlan]:
        """Freeze every group in input order with a single session lease."""
        if not openings:
            raise CollectionError("GRPO requires at least one opening")
        if type(group_size) is not int or group_size < 2:
            raise CollectionError("GRPO requires at least two original slots")
        await self.load_catalog()
        lease = await self._pool.acquire()
        retained = False
        try:
            plans = []
            for seed, target in openings:
                effective = await lease.session.probe_start(seed, target=target)
                plans.append(GrpoGroupPlan.create(
                    effective, policy_id=policy_id, group_size=group_size, policy_seed=policy_seed, score_target=score_target,
                ))
            retained = True
            return plans
        finally:
            await lease.release(reuse=retained)

    def _register_critic_vocabulary(self, session: EngineSession) -> tuple[str, int]:
        move_id = session.critic_move_vocabulary_id
        assert move_id is not None
        binding = (move_id, session.critic_move_count)
        if self._critic_move_vocabulary is None:
            self._critic_move_vocabulary = binding
        elif self._critic_move_vocabulary != binding:
            raise CollectionError("Worker critic move vocabulary differs from the collection vocabulary")
        return binding

    async def bind_critic_vocabulary(self, vocabulary: RecipeVocabulary) -> tuple[str, int]:
        """Install the recipe vocabulary and identify the native critic moves before training."""
        if not self._collect_critic_inputs:
            raise CollectionError("Recipe collector has not enabled critic inputs")
        lease = await self._pool.acquire()
        retained = False
        try:
            session = lease.session
            await session.install_recipe_vocabulary(vocabulary.message, critic_inputs=True)
            binding = self._register_critic_vocabulary(session)
            retained = True
            return binding
        finally:
            await lease.release(reuse=retained)

    async def _capture_recipe(
        self, *, vocabulary: RecipeVocabulary, seed: str, run_id: str, policy_id: str,
        choose: RecipeChooser, finish: Callable[[str], None] | None, seed_for: Callable[[int], int],
        budget: int, plan: GrpoGroupPlan | None, debug_validation: bool = False,
        diagnostic: bool = False, target: RunTarget | None = None,
    ) -> _Attempt:
        started = perf_counter()
        row: JSONObject = {"run_id": run_id, "seed": seed}
        result = _Attempt(row)
        retained = False
        ledger: _Ledger | None = None
        try:
            lease = await self._pool.acquire()
            try:
                row["cold_process_ready"] = lease.session.is_primed
                opening = await lease.start_recipe_run(
                    seed, vocabulary, critic_inputs=self._collect_critic_inputs, target=target,
                )
                session = lease.session
                move_id, move_count = self._register_critic_vocabulary(session) if self._collect_critic_inputs else (None, 0)
                effective = opening.effective
                if plan is not None and effective != plan.start:
                    raise CollectionError("Native recipe start disagrees with the GRPO plan")
                row.update(
                    seed=effective.seed, character=effective.character, ascension=effective.ascension,
                    reuse_started=opening.reused,
                )
                if lease.warm_start_failure is not None:
                    row["cold_process_ready"] = True
                    row["warm_start_failure"] = str(lease.warm_start_failure)
                assert isinstance(opening.body, RecipeWireReply)
                (current, _), = opening.body.bind_with_continuity(vocabulary)
                initial = opening.body.successors[0]
                if initial.recovered_from is not None:
                    raise RecipeError("Native recipe start has recovered execution")
                native_session = cast("RustEngineSession", session) if getattr(session, "native_settlement", False) else None
                ledger = _Ledger(
                    current, audit=debug_validation,
                    collect_critic_inputs=self._collect_critic_inputs, record_steps=not diagnostic or debug_validation,
                    character=effective.character,
                    native_opening=initial if native_session is not None else None,
                )
                ledger.trace(opening.trace)
                try:
                    ledger.current_critic_inputs = opening.body.bind_critic_inputs(
                        vocabulary, current, requested=self._collect_critic_inputs, move_count=session.critic_move_count,
                    )
                    if initial.collection_issues:
                        stop, detail = "policy_failure", ", ".join(initial.collection_issues)
                    else:
                        if native_session is not None and not diagnostic:
                            native_session.begin_trajectory()
                        stop, detail = await _play(
                            session, ledger, vocabulary, run_id, budget, choose, seed_for,
                            host_executor=self._host_executor, character=effective.character,
                            settlement_timeout=self.options.timeout,
                        )
                    if debug_validation:
                        ledger.audit_behavior()
                except (EngineError, OSError, ValueError) as error:
                    stop, detail = "interrupted", str(error)
                row.update(stop=stop, failure=detail)
                if stop == "terminal" and not diagnostic:
                    assert ledger.outcome is not None
                    inputs = None if ledger.critic_inputs is None else tuple(ledger.critic_inputs)
                    trajectory = native_session.take_trajectory() if native_session is not None else None
                    logps = trajectory.logps(ledger.steps) if trajectory is not None else tuple(ledger.logps)
                    if debug_validation and trajectory is not None and logps != tuple(ledger.logps):
                        raise RecipeError("Native trajectory disagrees with sampled behavior")
                    result.run = RecipeEpisode(
                        run_id, tuple(ledger.steps), logps, ledger.outcome,
                        ledger.progress.total(), effective.ascension, policy_id,
                        inputs, move_id, move_count,
                        None if ledger.critic_credit is None else tuple(ledger.critic_credit),
                        trajectory,
                    )
                retained = stop != "interrupted" and session.can_reuse
            finally:
                await lease.release(reuse=retained)
        except (EngineError, OSError, ValueError) as error:
            if row.get("failure"):
                row["finalization_failure"] = str(error)
            else:
                row.update(stop="collection_failure", failure=str(error))
            result.run = None
        finally:
            if finish is not None:
                finish(run_id)
            row["wall_ms"] = _milliseconds(started)
            if ledger is not None:
                row["timings"] = dict(ledger.timings)
                counts: JSONObject = {"substantive": ledger.substantive, "trusted_successors": ledger.count}
                if ledger.native_settlement:
                    counts.update(native_steps=ledger.native_steps, native_forced_steps=ledger.native_forced_steps)
                row["counts"] = counts
                row["last_verified_native_step"] = {"revision": ledger.count, "native_revision": ledger.current.revision}
        return result

    async def collect_recipes(
        self, output: Path, seeds: Sequence[str], *, vocabulary: RecipeVocabulary, decision_budget: int,
        policy_id: str, choose: RecipeChooser, finish: Callable[[str], None] | None = None,
        policy_seed: int = 0, debug_validation: bool = False,
        on_run_finished: Callable[[int], None] | None = None, target: RunTarget | None = None,
        rollout_concurrency: int | None = None, credits: asyncio.Semaphore | None = None,
    ) -> RecipeEvaluation:
        """Collect in seed order and report the cumulative number of finished attempts across lanes."""
        if (not seeds or any(not seed.strip() for seed in seeds) or type(decision_budget) is not int or decision_budget <= 0
                or not policy_id.strip() or type(policy_seed) is not int or not 0 <= policy_seed < 2**64
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe collection needs seeds, a policy identity, a UInt64 stream and a positive budget")
        lanes = min(len(seeds), rollout_concurrency or self.concurrency, self.concurrency)
        schedule = [
            [_ScheduledSeed(seeds[index], index, 1, index) for index in range(lane, len(seeds), lanes)]
            for lane in range(lanes)
        ]
        return await self._collect_recipe_lanes(
            output, seeds, schedule, vocabulary=vocabulary, decision_budget=decision_budget, policy_id=policy_id,
            choose=choose, finish=finish, policy_seed=policy_seed,
            debug_validation=debug_validation, on_run_finished=on_run_finished, target=target, credits=credits,
        )

    async def _collect_recipe_lanes(
        self, output: Path, seeds: Sequence[str], schedule: Sequence[Sequence[_ScheduledSeed]], *,
        vocabulary: RecipeVocabulary, decision_budget: int, policy_id: str, choose: RecipeChooser,
        finish: Callable[[str], None] | None, policy_seed: int, debug_validation: bool,
        on_run_finished: Callable[[int], None] | None = None, diagnostic: bool = False, target: RunTarget | None = None,
        credits: asyncio.Semaphore | None = None,
    ) -> RecipeEvaluation:
        await self.load_catalog()
        _collection_output(output)
        started = perf_counter()
        completed_runs = 0

        async def capture(lane: int, work: Sequence[_ScheduledSeed]) -> list[_Attempt]:
            nonlocal completed_runs
            attempts = []
            for number, job in enumerate(work):
                async with credits if credits is not None else nullcontext():
                    result = await self._capture_recipe(
                        vocabulary=vocabulary, seed=job.seed, run_id=_identifier(), policy_id=policy_id,
                        choose=choose, finish=finish,
                        seed_for=partial(online_policy_seed, policy_seed, job.policy_lane, job.policy_episode, job.seed),
                        budget=decision_budget, plan=None,
                        debug_validation=debug_validation, diagnostic=diagnostic, target=target,
                    )
                result.row.update(lane=lane, episode=number + 1)
                attempts.append(result)
                if on_run_finished is not None:
                    completed_runs += 1
                    on_run_finished(completed_runs)
            return attempts

        async with asyncio.TaskGroup() as tasks:
            lanes = [tasks.create_task(capture(lane, work)) for lane, work in enumerate(schedule, 1)]
        attempts = [item for lane in lanes for item in lane.result()]
        manifest = _manifest(attempts, started, policy_id, vocabulary, self.options.rng_mode)
        manifest.update(seeds=list(seeds), lanes=[
            {"lane": number + 1, "episodes": [item.row for item in lane.result()]} for number, lane in enumerate(lanes)
        ])
        _write_json(output / "summary.json", manifest)
        if diagnostic:
            return RecipeEvaluation(manifest, ())
        ordered: list[RecipeEpisode | None] = [None] * len(attempts)
        for lane, work in zip(lanes, schedule, strict=True):
            for result, job in zip(lane.result(), work, strict=True):
                ordered[job.position] = result.run
        return RecipeEvaluation(manifest, tuple(ordered))

    async def stream(
        self, plans: asyncio.Queue[GrpoGroupPlan | None], *, vocabulary: RecipeVocabulary,
        decision_budget: int, policy_id: str | None = None, choose: RecipeActor, rollout_concurrency: int,
        on_group_ready: Callable[[GrpoGroupPlan, RecipeGroupResult], None],
        on_slot_finished: Callable[[], None], debug_validation: bool = False,
        on_release_ready: Callable[[Callable[[Sequence[str]], None]], None] | None = None,
    ) -> JSONObject:
        """Run a streaming group queue until its sentinel and all slots have drained."""
        from .native_round import Stream, capture

        started: dict[str, float] = {}
        seen: set[str] = set()

        async def refills() -> AsyncIterator[list[GrpoGroupPlan]]:
            while True:
                plan = await plans.get()
                batch = []
                while plan is not None:
                    if (policy_id is not None and plan.policy_id != policy_id
                            or plan.start.rng_mode != self.options.rng_mode
                            or plan.start.rng_implementation != NATIVE_RNG_IMPLEMENTATION):
                        raise CollectionError("Streaming group does not match the frozen policy")
                    for slot in plan.slots:
                        if slot.run_id in seen:
                            raise CollectionError("Duplicate streaming slot")
                        seen.add(slot.run_id)
                    started[plan.slots[0].run_id] = perf_counter()
                    batch.append(plan)
                    if plans.empty():
                        break
                    plan = plans.get_nowait()
                if batch:
                    yield batch
                if plan is None:
                    return

        def sealed(plan: GrpoGroupPlan, attempts: list[tuple[_Attempt, str | None]]) -> None:
            results = [(_report(plan, slot, item), item, reason)
                       for slot, (item, reason) in zip(plan.slots, attempts, strict=True)]
            began = started.pop(plan.slots[0].run_id)
            on_group_ready(plan, _group_result(plan, results, began, vocabulary, self.options.rng_mode))

        batches = refills()
        initial = await anext(batches, None)
        if initial is None:
            return {}
        critic = await self.bind_critic_vocabulary(vocabulary) if self._collect_critic_inputs else None
        _, stats = await capture(
            initial, vocabulary, choose, capacity=min(rollout_concurrency, self.concurrency),
            timeout=self.options.timeout, budget=decision_budget, critic=critic, audit=debug_validation,
            executor=self._host_executor, on_finished=None, on_producers=None, finish=choose.finish,
            stream=Stream(batches, on_slot_finished, sealed, on_release_ready),
        )
        return stats

    async def collect_recipe_round(
        self, outputs_and_plans: Sequence[tuple[Path, GrpoGroupPlan]], *, vocabulary: RecipeVocabulary,
        decision_budget: int, policy_id: str, choose: RecipeChooser, finish: Callable[[str], None] | None = None,
        rollout_concurrency: int | None = None, debug_validation: bool = False,
        on_group_ready: Callable[[GrpoGroupPlan, RecipeGroupResult], Awaitable[None]] | None = None,
        on_producer_count: Callable[[int], None] | None = None,
        on_slot_finished: Callable[[int], None] | None = None,
        write_summary: Callable[[Path, JSONObject], None] = _write_json,
    ) -> tuple[RecipeGroupResult, ...]:
        if (not outputs_and_plans or type(decision_budget) is not int or decision_budget <= 0
                or rollout_concurrency is not None and (type(rollout_concurrency) is not int or rollout_concurrency <= 0)):
            raise CollectionError("Recipe round needs frozen plans and a positive collection budget")
        await self.load_catalog()
        slots = [slot for _, plan in outputs_and_plans for slot in plan.slots]
        if len({slot.run_id for slot in slots}) != len(slots):
            raise CollectionError("Recipe round requires distinct original run identities")
        concurrency = min(rollout_concurrency or self.concurrency, self.concurrency, len(slots))
        for output, plan in outputs_and_plans:
            if (plan.start.rng_mode != self.options.rng_mode or plan.start.rng_implementation != NATIVE_RNG_IMPLEMENTATION
                    or plan.policy_id != policy_id):
                raise CollectionError("Recipe round does not match the frozen plan")
            _collection_output(output)

        started = perf_counter()
        credits = asyncio.Semaphore(concurrency)
        producers = concurrency
        remaining = len(slots)
        if on_producer_count is not None:
            on_producer_count(producers)

        native_results = None
        if isinstance(vocabulary.message, InstalledVocabulary):
            from autospire.torch_model.recipe_runtime import RecipeActor

            if isinstance(choose, RecipeActor):
                from .native_round import capture

                critic = await self.bind_critic_vocabulary(vocabulary) if self._collect_critic_inputs else None
                native_results, self._round_stats = await capture(
                    [plan for _, plan in outputs_and_plans], vocabulary, choose,
                    capacity=concurrency, timeout=self.options.timeout, budget=decision_budget,
                    critic=critic, audit=debug_validation, executor=self._host_executor,
                    on_finished=on_slot_finished, on_producers=on_producer_count, finish=finish,
                )

        async def collect_slot(
            plan: GrpoGroupPlan, slot: GrpoSlot, target: RunTarget,
        ) -> tuple[GrpoSlotReport, _Attempt, str | None]:
            nonlocal producers, remaining
            if native_results is not None:
                result, retry_reason = native_results[slot.run_id]
                return _report(plan, slot, result), result, retry_reason
            retry_reason = None
            fallback = None
            async with credits:
                for attempt in range(2):
                    result = await self._capture_recipe(
                        vocabulary=vocabulary, seed=plan.start.seed, run_id=slot.run_id, policy_id=policy_id,
                        choose=choose, finish=finish, seed_for=slot.seed, budget=decision_budget,
                        plan=plan, debug_validation=debug_validation, target=target,
                    )
                    report = _report(plan, slot, result)
                    if report.score is not None or attempt:
                        break
                    fallback = result if result.run is not None else None
                    retry_reason = report.stop if report.failure_code == "collection_failure" else report.failure_code
            remaining -= 1
            if on_slot_finished is not None:
                on_slot_finished(len(slots) - remaining)
            if remaining < producers:
                producers = remaining
                if on_producer_count is not None:
                    on_producer_count(producers)
            if (fallback is not None and report.score is None and
                    (result.run is None or not any(step.targets for step in result.run.steps))):
                result = fallback
            return report, result, retry_reason

        async def collect_group(output: Path, plan: GrpoGroupPlan) -> RecipeGroupResult:
            target = RunTarget(plan.start.character, plan.start.ascension)
            async with asyncio.TaskGroup() as tasks:
                members = [tasks.create_task(collect_slot(plan, slot, target)) for slot in plan.slots]
            results = [member.result() for member in members]
            result = _group_result(plan, results, started, vocabulary, self.options.rng_mode)
            write_summary(output / "summary.json", result.manifest)
            if on_group_ready is not None:
                await on_group_ready(plan, result)
            return result

        async with asyncio.TaskGroup() as tasks:
            groups = [tasks.create_task(collect_group(output, plan)) for output, plan in outputs_and_plans]
        return tuple(group.result() for group in groups)


def _group_result(
    plan: GrpoGroupPlan, results: Sequence[tuple[GrpoSlotReport, _Attempt, str | None]], started: float,
    vocabulary: RecipeVocabulary, rng_mode: str,
) -> RecipeGroupResult:
    reports = tuple(report for report, _, _ in results)
    attempts = [attempt for _, attempt, _ in results]
    scores = qualified_scores(plan, reports)
    manifest = _manifest(attempts, started, plan.policy_id, vocabulary, rng_mode)
    retry_counts = Counter(reason for _, _, reason in results if reason is not None)
    valid = sum(report.score is not None for report in reports)
    manifest["lanes"] = [attempt.row for attempt in attempts]
    manifest["grpo_pipeline"] = {"capture_wall_ms": manifest["wall_ms"]}
    manifest["grpo"] = {
        "score_target": plan.score_target.value,
        "planned_slots": len(reports), "valid_slots": valid, "missing_slots": len(reports) - valid,
        "group_complete": valid == len(reports), "attempted_groups": 1, "complete_groups": int(valid == len(reports)),
        "retried_slots": retry_counts.total(), "retry_reasons": dict(retry_counts),
        "failures": dict(Counter(report.failure_code for report in reports if report.failure_code is not None)),
        "victories": sum(report.outcome is not None and report.outcome.result == "victory" for report in reports),
        "defeats": sum(report.outcome is not None and report.outcome.result == "defeat" for report in reports),
        "group": {"scores": list(scores),
                  "run_ids": [r.slot.run_id for r in reports if r.score is not None]} if scores is not None else None,
        "slots": [r.to_json() for r in reports],
    }
    return RecipeGroupResult(manifest, reports, tuple(item.run for item in attempts), scores)


def _report(plan: GrpoGroupPlan, slot: GrpoSlot, result: _Attempt) -> GrpoSlotReport:
    row = result.row
    stop = str(row["stop"])
    score = None
    detail = None
    failure_code = None
    run = result.run
    if run is None:
        failure_code = "collection_failure"
        detail = str(row.get("failure") or stop)
    else:
        try:
            score = run.score(plan.score_target)
            if score is None:
                failure_code = "unknown_score"
        except LiveArchiveError as error:
            failure_code, detail = "invalid_score", str(error)
    counts = row.get("counts")
    steps = counts["trusted_successors"] if isinstance(counts, dict) else None
    decisions = counts["substantive"] if isinstance(counts, dict) else None
    return GrpoSlotReport(
        slot, stop, steps if isinstance(steps, int) else None, decisions if isinstance(decisions, int) else None,
        run.outcome if run is not None else None, score, failure_code, detail,
    )


def _manifest(
    attempts: Sequence[_Attempt], began: float, policy_id: str, vocabulary: RecipeVocabulary, rng_mode: str,
) -> JSONObject:
    counts: Counter[str] = Counter()
    timings: defaultdict[str, float] = defaultdict(float)
    eligible_runs = eligible_decisions = 0
    for item in attempts:
        raw_counts = item.row.get("counts")
        if isinstance(raw_counts, dict):
            run_counts = {k: v for k, v in raw_counts.items() if type(v) is int}
            counts.update(run_counts)
            if item.row.get("stop") == "terminal":
                # A verified terminal settles every substantive action in the confirmed prefix.
                eligible_runs += 1
                eligible_decisions += run_counts["substantive"]
        raw_timings = item.row.get("timings")
        if isinstance(raw_timings, dict):
            for key, value in raw_timings.items():
                if isinstance(value, (int, float)):
                    timings[key] += value
    return {
        "type": "recipe_collection_summary", "model": {"policy_id": policy_id},
        "vocabulary_id": vocabulary.message.vocabulary_id, "rng_mode": rng_mode,
        "rng_implementation": NATIVE_RNG_IMPLEMENTATION, "wall_ms": _milliseconds(began),
        "verified_training_eligible_runs": eligible_runs, "verified_training_eligible_decisions": eligible_decisions,
        "cold_processes_ready": sum(item.row.get("cold_process_ready") is True for item in attempts),
        "failed_episodes": sum(item.row.get("failure") is not None for item in attempts),
        "reused_starts": sum(item.row.get("reuse_started") is True for item in attempts),
        "counts": dict(counts), "timings": dict(timings),
    }


async def _uniform_recipe(
    run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
    publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
) -> RecipeSample:
    del run_id, steps, character
    rng = Random(seed)
    routes = decision.routes
    assert routes is not None
    count = len(routes.actions) + int(routes.choice is not None)
    if not count:
        raise RecipeError("Recipe decision has no legal root")
    ordinal = rng.randrange(count) if count > 1 else 0
    logp = -log(count)
    choice = routes.actions[ordinal].choice if ordinal < len(routes.actions) else routes.choice
    if choice is None:
        return ordinal, None, logp
    prefix = await publish_prefix(ordinal, (), None)
    while True:
        legal = prefix.legal
        token = rng.choice(legal) if len(legal) != 1 else legal[0]
        logp -= log(len(legal))
        if token == "cancel":
            return ordinal, None, logp
        if token == "submit":
            return ordinal, prefix.selection, logp
        prefix = await publish_prefix(ordinal, prefix.selection, token)


async def collect_recipe_diagnostic(
    options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
    debug_validation: bool = False,
) -> JSONObject:
    if not seeds or any(not seed.strip() for seed in seeds) or decision_budget <= 0:
        raise CollectionError("Recipe collection needs seeds and a positive decision budget")
    async with RecipeCollector(options, lanes) as collector:
        catalog = await collector.load_catalog()
        vocabulary = recipe_vocabulary(catalog)
        schedule = [
            [_ScheduledSeed(seed, lane * len(seeds) + number, lane + 1, number) for number, seed in enumerate(seeds)]
            for lane in range(lanes)
        ]
        result = await collector._collect_recipe_lanes(
            output, seeds, schedule, vocabulary=vocabulary, decision_budget=decision_budget, policy_seed=0,
            policy_id="recipe-diagnostic-uniform-root-prefix-v1", choose=_uniform_recipe, finish=None,
            debug_validation=debug_validation, diagnostic=True,
        )
    return result.manifest
