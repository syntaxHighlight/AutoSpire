"""Original GRPO slots, forced settlement, and diagnostic capture."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from weakref import ReferenceType, ref

import pytest

import autospire.rollouts.collector as collector_module
from autospire.actions import ActionRoot, ActionSpace, BoundActions, CompleteAction
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    RuntimeIdentity,
    StartedRun,
)
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
from autospire.history import (
    ArchiveContinuity,
    DecisionRef,
    DecisionSnapshot,
    PolicyInput,
    PolicyResourceError,
    SampledAction,
)
from autospire.identity import content_id, digest_bytes
from autospire.json_types import JSONObject
from autospire.observation import ModelDeckProjection
from autospire.publication import Publication
from autospire.rollouts.collector import (
    CollectionError,
    CollectionResult,
    LiveCollector,
    StatelessPolicy,
    collect_diagnostic,
)
from autospire.rollouts.qualification import (
    BoundSlotResult,
    GrpoGroupPlan,
    GrpoSlot,
    GrpoSlotReport,
)
from autospire.rollouts.trajectory import (
    GAME_BUILD,
    ORIGINAL_GAME_SHA256,
    ArchiveScoreTarget,
    TrajectoryResult,
    VerifiedLiveRun,
    _ValidatedTrajectory,
)

_OPTIONS = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
_ENGINE = "a" * 64
_RUNTIME = RuntimeIdentity(_ENGINE, ORIGINAL_GAME_SHA256, {"source": "isolated_default"}, {})
_OPTIONS_ONE = (CompleteAction("choose", selected=("a",), control="submit"),
                CompleteAction("choose", selected=("b",), control="submit"))
_LEAVE = CompleteAction("leave", scope="rewards")
_LEAVE_COMMAND: JSONObject = {"cmd": "action", "action": "leave_rewards", "args": {}}
_RESOLVED: JSONObject = {
    "game_build": GAME_BUILD, "parameter_sources_id": "b" * 64, "accepted_tag_vocabulary": [],
    "categories": [], "definitions": [],
}
_CATALOG = SimpleNamespace(
    id=content_id("definition_catalog", _RESOLVED), record={**_RESOLVED, "id": content_id("definition_catalog", _RESOLVED)},
)


def _trace(command: str, sequence: int, response_type: str) -> CommandTrace:
    return CommandTrace(command, sequence, response_type, 100, 2, 1, 1, None)


def _publication(
    revision: str, phase: str, *, forced: bool = False, terminal_source: str | None = None,
) -> JSONObject:
    frame: JSONObject = {
        "type": "decision", "decision": phase, "context": {"ascension": 0},
        "autospire": {
            "schema": Publication.schema, "action_ir_schema": Publication.action_ir_schema, "revision": revision,
            "character": "CHARACTER.IRONCLAD",
            "legal_actions": [{"command": _LEAVE_COMMAND, "parameters": []}] if forced else [{}, {}],
            "rewards": [] if forced else None,
        },
    }
    if phase == "game_over":
        frame.update(victory=False, outcome_source=terminal_source)
    return frame


def _prepare_fake(
    publication: Publication, ref: DecisionRef, catalog: SimpleNamespace, publication_id: str,
    previous_model_deck: ModelDeckProjection | None = None,
) -> collector_module._Prepared:
    scene: JSONObject
    space = None
    routes: dict[CompleteAction, JSONObject] = {}
    if publication.is_terminal:
        scene = {"type": "terminal", "result": "defeat"}
    elif publication.phase == "reward_screen":
        scene = {"type": "rewards", "entries": {"state": "known", "value": []}}
        space = ActionSpace((ActionRoot(_LEAVE),))
        routes = {_LEAVE: _LEAVE_COMMAND}
    else:
        scene = {"type": "event"}
        space = ActionSpace(tuple(ActionRoot(action) for action in _OPTIONS_ONE))
        routes = {
            action: {"cmd": "action", "action": "choose_option", "args": {"option_index": index}}
            for index, action in enumerate(_OPTIONS_ONE)
        }
    if not publication.is_terminal:
        scene["battle"] = {"state": "known", "value": {"enemies": {"state": "known", "value": [
            {"key": f"{publication.revision}:enemy:{index}"} for index in range(3)
        ]}}}
    binding = BoundActions(publication.revision, space, scene, _finite_routes=routes)
    observation: JSONObject = {
        "scene": scene, "card_refs": [],
        "player": {
            "character": {"state": "known", "value": "CHARACTER.IRONCLAD"}, "ascension": {"state": "known", "value": 0},
        },
    }
    snapshot = DecisionSnapshot(ref, publication.revision, catalog.id, publication_id, observation, space)
    return collector_module._Prepared(publication, binding, snapshot)


class _FakeSession:
    ready: JSONObject = {"type": "ready", "run_progress_scope": "per_run_v1"}
    startup_traces = (_trace("autospire_runtime_identity", 1, "runtime_identity"),)
    runtime = SimpleNamespace(
        crystal_sha256=None,
        check_files=lambda: None,
        producer={"producer": "local_fork_release_v1", "game_build": GAME_BUILD,
                  "game_sha256": ORIGINAL_GAME_SHA256, "engine_sha256": _ENGINE},
    )

    def __init__(self, fail_second: bool, *, fuse: bool = False, native_archive: bool = False) -> None:
        self.attempts = 0
        self.commands: list[JSONObject] = []
        self.sequence = 1
        self.revision = "r0"
        self.retired = False
        self.retirement_pending = False
        self.fail_second = fail_second
        self.fuse = fuse
        if native_archive:
            self.ready = {**self.ready, "native_public_archive": True}
        self.native_archive: Path | None = None

    @property
    def is_primed(self) -> bool:
        return not self.attempts

    @property
    def can_reuse(self) -> bool:
        return bool(self.attempts) and not self.retirement_pending

    @property
    def is_running(self) -> bool:
        return not self.retirement_pending

    async def probe_start(self, seed: str) -> EffectiveStart:
        return EffectiveStart(seed, "CHARACTER.IRONCLAD", 0, "legacy_default",
                              rng_mode="exact", rng_implementation="native_v1")

    async def load_identity(self) -> RuntimeIdentity:
        return _RUNTIME

    async def seal_public_archive(self) -> JSONObject:
        assert self.native_archive is not None
        payload = self.native_archive.read_bytes()
        return {
            "file": self.native_archive.name, "byte_count": len(payload), "prefix_sha256": digest_bytes(payload),
            "frame_count": 3 if self.fuse else 4, "write_ms": 0, "last_revision": self.revision,
        }

    async def start(self, seed: str) -> StartedRun:
        if self.retirement_pending:
            self.sequence = 1
        reused = self.can_reuse
        self.retirement_pending = False
        self.attempts += 1
        self.sequence += 1
        self.revision = "r0"
        frame = _publication(self.revision, "event_choice")
        frame["run_start"] = {
            "seed": seed, "character": "CHARACTER.IRONCLAD", "ascension": 0, "act_pool": "legacy_default",
            "rng_mode": "exact", "rng_implementation": "native_v1",
        }
        return StartedRun(
            seed, "CHARACTER.IRONCLAD", 0, "legacy_default", frame, _trace("start_run", self.sequence, "decision"), reused,
            rng_mode="exact", rng_implementation="native_v1",
        )

    async def send_reply(self, command: JSONObject) -> EngineReply:
        self.sequence += 1
        self.commands.append(command)
        if self.revision == "r0":
            assert command.get("action") == "choose_option"
            self.revision = "r1"
            frame = _publication(self.revision, "reward_screen", forced=True)
            frame["entity_continuity"] = {
                "from_revision": "r0", "to_revision": "r1", "enemies": [
                    {"before": 0, "after": 2}, {"before": 1, "after": 0},
                ],
            }
            if self.fuse:
                assert command.get("advance") == {"revision": "r0", "max_steps": 2}
                self.revision = "r2"
                frame = {"type": "action_advance_result", "action_after": frame, "advance": _forced_reply(self.revision)}
        elif self.revision == "r1":
            assert command == {"cmd": "advance", "revision": "r1", "max_steps": 2}
            self.revision = "r2"
            frame = _forced_reply(self.revision)
        else:
            assert command.get("action") == "choose_option"
            outcome = "unverified" if self.attempts == 2 and self.fail_second else "run_ended_defeat"
            self.revision = "r3"
            frame = _publication(self.revision, "game_over", terminal_source=outcome)
        return EngineReply(frame, b"", _trace(str(command["cmd"]), self.sequence, str(frame["type"])))

    async def retire(self) -> JSONObject:
        self.retired = True
        self.retirement_pending = True
        return {"code": 0, "signal": None}


def _forced_reply(revision: str) -> JSONObject:
    return {
        "type": "advance_result", "version": 2, "start_revision": "r1", "stop": "external",
        "steps": [{
            "command": _LEAVE_COMMAND, "completed": True, "after": _publication(revision, "event_choice"),
            "entity_continuity": {"from_revision": "r1", "to_revision": revision,
                                  "enemies": [{"before": 2, "after": 1}], "removed_enemies": [0]},
        }],
    }


class _FakeLease:
    warm_start_failure = None

    def __init__(self, session: _FakeSession) -> None:
        self.session = session

    async def start_run(self, seed: str, *, native_archive: Path | None = None) -> StartedRun:
        started = await self.session.start(seed)
        self.session.native_archive = native_archive
        if native_archive is not None:
            native_archive.write_bytes(f"attempt {self.session.attempts}".encode())
        return started

    async def release(self, *, reuse: bool = False) -> None:
        if not reuse:
            await self.session.retire()


def _fake_collector(
    monkeypatch: pytest.MonkeyPatch, *, fail_second: bool = False, concurrency: int = 1, fuse: bool = False,
    native_archive: bool = False,
) -> tuple[LiveCollector, _FakeSession]:
    session = _FakeSession(fail_second, fuse=fuse, native_archive=native_archive)
    live = LiveCollector(_OPTIONS, concurrency)

    async def acquire() -> _FakeLease:
        return _FakeLease(session)

    live._catalog = _CATALOG
    live._runtime = _RUNTIME
    monkeypatch.setattr(live._pool, "acquire", acquire)
    monkeypatch.setattr(collector_module, "_prepare", _prepare_fake)
    return live, session


@pytest.mark.parametrize("debug_validation", [False, True])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("fuse", [False, True])
def test_capture_retains_settled_history_and_original_group_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed: bool, fuse: bool, debug_validation: bool,
) -> None:
    live, session = _fake_collector(monkeypatch, fail_second=failed, fuse=fuse)
    timeline_checks = 0
    validate_timeline = _ValidatedTrajectory._validate_timeline

    def observe_timeline(ledger: _ValidatedTrajectory, bootstrap: JSONObject) -> None:
        nonlocal timeline_checks
        timeline_checks += 1
        validate_timeline(ledger, bootstrap)

    monkeypatch.setattr(_ValidatedTrajectory, "_validate_timeline", observe_timeline)
    choices: list[tuple[PolicyInput, int, tuple[bytes, ...]]] = []
    finished: list[str] = []

    async def choose(input_: PolicyInput, policy_seed: int) -> SampledAction:
        scene_keys = (str(len(choices)).encode(),)
        choices.append((input_, policy_seed, scene_keys))
        return SampledAction(_OPTIONS_ONE[0], -0.5, scene_keys)

    class Policy:
        __call__ = staticmethod(choose)

        def finish(self, run_id: str) -> None:
            finished.append(run_id)

    async def run() -> None:
        async with live:
            plan = await live.prepare_grpo("TEST", 2, policy_id="locked-model",
                                           policy_seed=27, score_target=ArchiveScoreTarget.VICTORY_BINARY)
            result = await live.collect(tmp_path, ["TEST"], decision_budget=3, group_plan=plan, policy_id="locked-model",
                                        choose=Policy(), in_memory=True, rollout_concurrency=8,
                                        debug_validation=debug_validation)
        assert len(result.runs) == 2, result.manifest
        assert timeline_checks == (len(result.runs) if debug_validation else 0)
        assert [run.identity.run_id for run in result.runs] == [slot.run_id for slot in plan.slots][:len(result.runs)]
        played = (*plan.slots, plan.slots[-1]) if failed else plan.slots
        assert finished == [slot.run_id for slot in played]
        assert result.runs[0].transitions[1].automatic_index == 0
        first, forced = result.runs[0].transitions[:2]
        assert first.continuity == ArchiveContinuity(enemy_pairs=((0, 2), (1, 0)))
        assert forced.continuity == ArchiveContinuity(enemy_pairs=((2, 1),), removed_enemies=(0,))
        assert (first.sequence == forced.sequence) == fuse
        assert sum(command["cmd"] == "advance" for command in session.commands) == (0 if fuse else len(played))
        assert result.runs[0].policy_decisions[0].behavior.log_probability == -0.5
        assert result.runs[0].policy_decisions[1].input.history.entries(0)[0].after.revision == 2
        assert choices[0][0].history.count == 0 and choices[1][0].history.count == 1
        assert choices[1][0].history.entries(0)[0].continuity == ArchiveContinuity(
            enemy_pairs=((0, 1),), removed_enemies=(1,),
        )
        assert [seed for _, seed, _ in choices] == [slot.seed(revision) for slot in played for revision in (0, 2)]
        first_keys = tuple(keys for _, _, keys in choices[:2])
        second_keys = tuple(keys for _, _, keys in choices[-2:])
        for verified, keys_by_step in zip(result.runs, (first_keys, second_keys), strict=True):
            assert [entry.before.revision for entry in verified.settled_history] == [0, 2]
            for entry, decision, keys in zip(verified.settled_history, verified.policy_decisions, keys_by_step, strict=True):
                assert decision.behavior is not None
                assert entry.scene_keys is decision.behavior.scene_keys is keys
        if failed:
            assert choices[-2][0].history.count == 0
        assert result.group is not None
        assert session.retired == failed
        assert result.manifest["reused_starts"] == int(not failed) and session.attempts == len(played)
        assert result.manifest["failed_episodes"] == 0
        assert result.manifest["grpo"]["retried_slots"] == int(failed)
        assert result.manifest["rollout_concurrency"] == 1
        assert result.manifest["rng_mode"] == "exact"
        assert result.manifest["rng_implementation"] == "native_v1"
        assert plan.start.start_fields()["rng_mode"] == "exact"
        assert plan.start.start_fields()["rng_implementation"] == "native_v1"
        assert json.loads((tmp_path / "grpo-plan.json").read_bytes()) == plan.to_json()
        assert set(path.name for path in tmp_path.iterdir()) == {"summary.json", "grpo-plan.json"}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("fault", "stop", "detail", "steps", "decisions"),
    [
        ("replay", "collection_failure", "Successor did not bind a new decision", None, None),
        ("sequence", "collection_failure", "native direct command sequence was reused", None, None),
        ("rejected", "rejected", "native action rejected", 2, 1),
    ],
)
def test_live_settlement_excludes_uncommitted_native_replies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str, stop: str, detail: str,
    steps: int | None, decisions: int | None,
) -> None:
    live, session = _fake_collector(monkeypatch)
    send_reply = session.send_reply

    async def send_invalid_terminal(command: JSONObject) -> EngineReply:
        reply = await send_reply(command)
        if session.attempts < 2 or reply.frame.get("decision") != "game_over":
            return reply
        if fault == "replay":
            return replace(reply, body=_publication("r0", "game_over", terminal_source="run_ended_defeat"))
        if fault == "sequence":
            return replace(reply, trace=replace(reply.trace, sequence=reply.trace.sequence - 1))
        return replace(reply, body={"type": "error", "error_kind": "rejection", "message": detail},
                       trace=replace(reply.trace, response_type="error"))

    monkeypatch.setattr(session, "send_reply", send_invalid_terminal)

    async def run() -> None:
        async with live:
            result = await live.collect(
                tmp_path, ["TEST"], decision_budget=3, group_size=2, in_memory=True,
                score_target=ArchiveScoreTarget.VICTORY_BINARY,
            )
        good, failed = result.slot_reports
        assert good.score == 0.0 and good.steps == 3 and good.policy_decisions == 2
        assert failed.stop == stop and failed.failure_code == "collection_failure"
        assert failed.detail is not None and detail in failed.detail
        assert failed.steps == steps and failed.policy_decisions == decisions
        assert failed.score is None and failed.outcome is None
        assert result.group is None and len(result.runs) == 1

    asyncio.run(run())


def test_plan_rng_mismatch_stops_before_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    live, session = _fake_collector(monkeypatch)

    async def run() -> None:
        async with live:
            exact = await live.prepare_grpo("TEST", 2, policy_id=collector_module.DIAGNOSTIC_POLICY_ID)
            other = replace(exact, start=replace(exact.start, rng_mode="distribution_equivalent"))
            assert other.plan_id != exact.plan_id
            with pytest.raises(CollectionError, match="RNG mode or implementation differs"):
                await live.collect(tmp_path, ["TEST"], decision_budget=3, group_plan=other, in_memory=True)
        assert session.attempts == 0
        assert list(tmp_path.iterdir()) == []

    asyncio.run(run())


def test_policy_resource_exhaustion_aborts_collection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    live, _ = _fake_collector(monkeypatch)

    async def choose(input_: PolicyInput, policy_seed: int) -> tuple[CompleteAction, float]:
        raise PolicyResourceError("history budget exhausted")

    async def run() -> None:
        async with live:
            with pytest.raises(PolicyResourceError, match="history budget exhausted"):
                await live.collect(tmp_path, ["TEST"], decision_budget=3, group_size=2,
                                   policy_id="locked-model", choose=StatelessPolicy(choose), in_memory=True)

    asyncio.run(run())


def test_streamed_preparation_overlaps_capture_and_bounds_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    live, session = _fake_collector(monkeypatch)

    async def run() -> None:
        first_preparing = asyncio.Event()
        second_started = asyncio.Event()
        unblock = asyncio.Event()
        completed: list[tuple[int, str, float]] = []
        start = session.start

        async def observe_start(seed: str) -> StartedRun:
            receipt = await start(seed)
            if session.attempts == 2:
                second_started.set()
            return receipt

        async def consume(report: GrpoSlotReport, run: VerifiedLiveRun, reuse: object) -> bool:
            if report.slot.group_slot == 0:
                first_preparing.set()
                await unblock.wait()
            assert report.score is not None
            completed.append((report.slot.group_slot, run.identity.run_id, report.score))
            return True

        monkeypatch.setattr(session, "start", observe_start)
        async with live, asyncio.timeout(3):
            collection = asyncio.create_task(live.collect(
                tmp_path, ["TEST"], decision_budget=3, group_size=6,
                score_target=ArchiveScoreTarget.VICTORY_BINARY, in_memory=True, consume_grpo_run=consume,
            ))
            await first_preparing.wait()
            await second_started.wait()
            await asyncio.sleep(0)
            assert session.attempts == 2
            unblock.set()
            result = await collection
        assert result.runs == () and result.group is None and result.streamed_group is not None
        assert result.streamed_group.run_ids == tuple(item[1] for item in completed)
        assert result.streamed_group.scores == tuple(item[2] for item in completed) == (0.0,) * 6
        assert [report.slot.group_slot for report in result.slot_reports] == list(range(6))
        assert result.manifest["grpo_pipeline"]["peak_pending_runs"] == 1
        assert result.manifest["verified_training_eligible_runs"] == 6
        assert result.manifest["verified_training_eligible_decisions"] == 12
        assert result.manifest["grpo"]["group"] == result.streamed_group.to_json()

    asyncio.run(run())


def test_streamed_preparation_preserves_slot_order_and_unscored_auxiliary_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    live, _ = _fake_collector(monkeypatch)
    qualify = collector_module.qualify_slot

    def qualify_without_summary(
        plan: GrpoGroupPlan, slot: GrpoSlot, result: TrajectoryResult,
    ) -> tuple[GrpoSlotReport, VerifiedLiveRun | None]:
        assert isinstance(result, BoundSlotResult)
        return qualify(plan, slot, replace(result, summary={}))

    monkeypatch.setattr(collector_module, "qualify_slot", qualify_without_summary)

    async def run() -> None:
        second_prepared = asyncio.Event()
        order: list[int] = []

        async def consume(report: GrpoSlotReport, run: VerifiedLiveRun, reuse: object) -> bool:
            assert report.failure_code == "unknown_score"
            assert report.slot.run_id == run.identity.run_id
            if report.slot.group_slot == 0:
                await second_prepared.wait()
            else:
                second_prepared.set()
            order.append(report.slot.group_slot)
            return True

        async with live, asyncio.timeout(3):
            result = await live.collect(
                tmp_path, ["TEST"], decision_budget=3, group_size=2, in_memory=True,
                consume_grpo_run=consume, preparation_concurrency=2,
            )
        assert order == [1, 0]
        assert [report.slot.group_slot for report in result.slot_reports] == [0, 1]
        assert result.streamed_group is None and result.runs == ()
        assert result.manifest["verified_training_eligible_runs"] == 2
        assert result.manifest["grpo"]["failures"] == {"unknown_score": 2}

    asyncio.run(run())


@pytest.mark.parametrize("retry_outcome", ["qualified", "unverified", "uncovered"])
def test_round_seals_partial_group_during_later_capture_and_reuses_only_selected_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retry_outcome: str,
) -> None:
    live, session = _fake_collector(monkeypatch)

    async def exercise() -> None:
        async with live, asyncio.timeout(3):
            first = await live.prepare_grpo("FIRST", 3, policy_id="frozen", score_target=ArchiveScoreTarget.VICTORY_BINARY)
            second = await live.prepare_grpo("SECOND", 2, policy_id="frozen", score_target=ArchiveScoreTarget.VICTORY_BINARY)
            first_ready, second_started = asyncio.Event(), asyncio.Event()
            missing = first.slots[1]
            selected: dict[str, int] = {}
            producers: list[int] = []
            sealed: list[str] = []
            qualify = collector_module.qualify_slot

            def report_ineligible_slot(
                plan: GrpoGroupPlan, slot: GrpoSlot, result: TrajectoryResult,
            ) -> tuple[GrpoSlotReport, VerifiedLiveRun | None]:
                report, run = qualify(plan, slot, result)
                if slot == missing:
                    if session.attempts == 3 and retry_outcome == "unverified":
                        return replace(report, score=None, failure_code="invalid_receipt"), None
                    return replace(report, score=None, failure_code="unknown_score"), run
                return report, run

            async def choose(input_: PolicyInput, seed: int) -> tuple[CompleteAction, float]:
                if input_.decision.ref.run_id == second.slots[0].run_id:
                    second_started.set()
                    await first_ready.wait()
                return _OPTIONS_ONE[0], -0.5

            def detach(run_id: str) -> AbstractContextManager[int]:
                return nullcontext(session.attempts)

            async def consume(report: GrpoSlotReport, run: VerifiedLiveRun, reuse: int) -> bool:
                assert report.slot.run_id == run.identity.run_id
                assert run.identity.run_id not in selected
                if report.slot == missing and retry_outcome == "uncovered" and reuse == 3:
                    return False
                selected[run.identity.run_id] = reuse
                return True

            async def ready(plan: GrpoGroupPlan, result: CollectionResult) -> None:
                sealed.append(plan.plan_id)
                if plan == first:
                    await second_started.wait()
                    assert result.streamed_group is not None
                    assert result.streamed_group.run_ids == (first.slots[0].run_id, first.slots[2].run_id)
                    assert result.manifest["grpo"]["valid_slots"] == 2
                    assert result.manifest["grpo"]["missing_slots"] == result.manifest["grpo"]["retried_slots"] == 1
                    assert selected[missing.run_id] == (3 if retry_outcome == "qualified" else 2)
                    first_ready.set()

            monkeypatch.setattr(collector_module, "qualify_slot", report_ineligible_slot)
            groups = await live.collect_round(
                ((tmp_path / "first", first), (tmp_path / "second", second)),
                decision_budget=3, policy_id="frozen", choose=StatelessPolicy(choose),
                consume_grpo_run=consume, detach_preparation=detach, on_group_ready=ready,
                on_producer_count=producers.append,
            )
            assert sealed == [first.plan_id, second.plan_id]
            assert producers == [1, 0] and session.attempts == 6
            assert len(groups) == 2 and len(selected) == 5

    asyncio.run(exercise())


@pytest.mark.parametrize("native_archive", [False, True])
def test_disk_grpo_keeps_verified_auxiliary_archive_when_retry_cannot_settle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native_archive: bool,
) -> None:
    live, session = _fake_collector(monkeypatch, fail_second=True, native_archive=native_archive)

    async def exercise() -> CollectionResult:
        async with live:
            return await live.collect(tmp_path, ["TEST"], decision_budget=3, group_size=2)

    result = asyncio.run(exercise())
    # The first slot's retry fails native qualification. The second slot's retry
    # supplies a more recent verified archive with the same missing score.
    assert session.attempts == 4
    assert len(result.runs) == 2 and result.group is None
    assert [report.failure_code for report in result.slot_reports] == ["collection_failure", "unknown_score"]
    assert result.manifest["grpo"]["retried_slots"] == 2
    lanes = result.manifest["lanes"]
    assert isinstance(lanes, list) and len(lanes) == 2
    archives = sorted(tmp_path.glob("lane-*.jsonl"))
    assert [archive.name for archive in archives] == ["lane-1.jsonl", "lane-2.jsonl"]
    assert not list(tmp_path.glob(".grpo-retry-*"))
    for archive, lane, attempt in zip(archives, lanes, (1, 4), strict=True):
        assert isinstance(lane, dict)
        evidence = json.loads(archive.read_bytes().splitlines()[-1])
        assert evidence["terminal_qualification"] == lane["terminal_qualification"]
        assert evidence["archive_prefix_sha256"] == lane["archive_prefix_sha256"]
        if native_archive:
            native = archive.with_suffix(".public.pb")
            payload = native.read_bytes()
            assert payload == f"attempt {attempt}".encode()
            assert evidence["native_archive"] == lane["native_archive"] == {
                "file": native.name, "byte_count": len(payload), "frame_count": 4,
                "prefix_sha256": digest_bytes(payload),
            }


@pytest.mark.parametrize("interrupted_sidecar", [False, True])
def test_disk_grpo_retry_drops_stale_native_file_when_no_archive_is_qualified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interrupted_sidecar: bool,
) -> None:
    live, session = _fake_collector(monkeypatch, fail_second=True, native_archive=True)
    qualify = collector_module.qualify_slot

    def reject_fallback(
        plan: GrpoGroupPlan, slot: GrpoSlot, result: TrajectoryResult,
    ) -> tuple[GrpoSlotReport, VerifiedLiveRun | None]:
        report, run = qualify(plan, slot, result)
        return (report, None) if slot.group_slot == 0 and session.attempts == 1 else (report, run)

    monkeypatch.setattr(collector_module, "qualify_slot", reject_fallback)
    if not interrupted_sidecar:
        start = _FakeLease.start_run

        async def fail_retry_start(
            lease: _FakeLease, seed: str, *, native_archive: Path | None = None,
        ) -> StartedRun:
            assert native_archive is not None
            if native_archive.name == "lane-1.public.pb" and native_archive.parent != tmp_path:
                raise EngineError("native startup failed before publishing an archive")
            return await start(lease, seed, native_archive=native_archive)

        monkeypatch.setattr(_FakeLease, "start_run", fail_retry_start)

    async def exercise() -> CollectionResult:
        async with live:
            return await live.collect(tmp_path, ["TEST"], decision_budget=3, group_size=2)

    result = asyncio.run(exercise())
    lanes = result.manifest["lanes"]
    assert isinstance(lanes, list)
    lane = lanes[0]
    assert isinstance(lane, dict) and lane["failed"] is True and "native_archive" not in lane
    sidecar = tmp_path / "lane-1.jsonl"
    native = tmp_path / "lane-1.public.pb"
    if interrupted_sidecar:
        assert json.loads(sidecar.read_bytes().splitlines()[-1])["stop"] == "interrupted"
        assert native.read_bytes() == b"attempt 2"
    else:
        assert not sidecar.exists() and not native.exists()


@pytest.mark.parametrize("mode", ["failure", "consumer_cancel", "caller_cancel"])
def test_streamed_preparation_failure_or_cancellation_releases_raw_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str,
) -> None:
    live, session = _fake_collector(monkeypatch, concurrency=2)

    async def run() -> None:
        consumer_started = asyncio.Event()
        unblock = asyncio.Event()
        raw_runs: list[ReferenceType[VerifiedLiveRun]] = []
        offer = collector_module._GrpoPreparation.offer

        def observe_offer(
            preparation: collector_module._GrpoPreparation, group: collector_module._GrpoCapture,
            report: GrpoSlotReport, item: collector_module._PreparationInput,
            fallback: collector_module._PreparationInput | None,
        ) -> Awaitable[None]:
            raw_runs.append(ref(item.run))
            return offer(preparation, group, report, item, fallback)

        monkeypatch.setattr(collector_module._GrpoPreparation, "offer", observe_offer)

        async def consume(report: GrpoSlotReport, run: VerifiedLiveRun, reuse: object) -> bool:
            consumer_started.set()
            await unblock.wait()
            if mode == "consumer_cancel":
                raise asyncio.CancelledError
            raise ValueError("preparation failed")

        async with live, asyncio.timeout(3):
            collection = asyncio.create_task(live.collect(
                tmp_path, ["TEST"], decision_budget=3, group_size=5,
                in_memory=True, consume_grpo_run=consume,
            ))
            await consumer_started.wait()
            await asyncio.sleep(0)
            assert session.attempts == 6
            if mode == "caller_cancel":
                collection.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await collection
            else:
                unblock.set()
                with pytest.raises(CollectionError, match="GRPO preparation"):
                    await collection
            assert raw_runs and all(raw_run() is None for raw_run in raw_runs)
        assert (tmp_path / "grpo-plan.json").is_file()

    asyncio.run(run())


def test_independent_projections_overlap_with_bounded_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    rendezvous = Barrier(2)

    def concurrent_projection(
        publication: Publication, ref: DecisionRef, catalog: SimpleNamespace, publication_id: str,
        previous_model_deck: ModelDeckProjection | None = None,
    ) -> collector_module._Prepared:
        rendezvous.wait(timeout=3)
        return _prepare_fake(publication, ref, catalog, publication_id, previous_model_deck)

    monkeypatch.setattr(collector_module, "_prepare", concurrent_projection)

    async def run() -> None:
        workers = collector_module._Projection(2)
        publication = Publication.from_frame(_publication("r0", "event_choice"))
        prepared = await asyncio.gather(*(
            workers.prepare(publication, DecisionRef(run_id, 0), _CATALOG, "publication")
            for run_id in ("left", "right")
        ))
        assert [value.snapshot.ref.run_id for value, _, _ in prepared] == ["left", "right"]
        assert workers.calls == 2 and workers.peak_active == 2

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_diagnostic_collection_writes_shared_catalog_and_reuses_process(tmp_path: Path) -> None:
    manifest = asyncio.run(collect_diagnostic(
        _OPTIONS, output=tmp_path, seeds=["PY314T-ONE", "PY314T-TWO"], lanes=1, decision_budget=8,
    ))
    assert manifest["failed"] is False, manifest
    assert manifest["reused_starts"] == 1
    assert manifest["counts"]["trusted_successors"] == 16
    assert (tmp_path / "lane-1-run-1.jsonl").is_file()
    assert (tmp_path / "lane-1-run-2.jsonl").is_file()
    assert (tmp_path / manifest["catalog"]["file"]).is_file()
