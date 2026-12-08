from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from autospire.engine import RunTarget
from autospire.engine.session import (
    EngineOptions,
    EnginePool,
    EngineRuntime,
    EngineSession,
    StartedRun,
    StartFailure,
    _effective_start,
)
from autospire.engine.transport import (
    CommandTrace,
    EngineError,
    EngineReply,
    EngineTransport,
)
from autospire.json_types import JSONObject

_OPTIONS = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
_TRACE = CommandTrace("start_run", 2, "error", 1, 1.0, 1.0, 1.0, None)
_EXACT = {"rng_mode": "exact", "rng_implementation": "native_v1"}


def _start_failure(attempted: bool | None, *, warm: bool) -> StartFailure:
    frame: JSONObject = {
        "type": "error",
        "error_kind": "fault",
        "error_code": "reuse_unavailable",
        "start_attempted": attempted,
    }
    return StartFailure(EngineReply(frame, b"", _TRACE), warm=warm)


class _FakeSession:
    def __init__(self, *, warm_failure: StartFailure | None = None) -> None:
        self.is_running = True
        self.started = False
        self.reuse_count = 0
        self.close_count = 0
        self.starts: list[tuple[str, bool]] = []
        self.warm_failure = warm_failure

    @property
    def is_primed(self) -> bool:
        return not self.started and self.is_running

    @property
    def can_reuse(self) -> bool:
        return self.started and self.is_running

    async def start_run(self, seed: str, *, reuse: bool = False, native_archive: Path | None = None) -> StartedRun:
        assert native_archive is None
        self.starts.append((seed, reuse))
        self.started = True
        if reuse and self.warm_failure is not None:
            await self.retire()
            raise self.warm_failure
        if reuse:
            self.reuse_count += 1
        return StartedRun(
            seed, "CHARACTER.IRONCLAD", 0, "standard_unlocked", {}, _TRACE, reuse,
            rng_mode="exact", rng_implementation="native_v1",
        )

    async def close(self) -> JSONObject:
        if self.is_running:
            self.close_count += 1
            self.is_running = False
        return {"code": 0, "signal": None}

    async def retire(self) -> JSONObject:
        return await self.close()


def test_rng_mode_is_validated_and_explicit_in_native_commands() -> None:
    explicit = replace(_OPTIONS, rng_mode="exact")
    for start in (explicit.start_command("SAMPLE"), _OPTIONS.start_command("SAMPLE", reuse=True),
                  _OPTIONS.start_command("SAMPLE", preflight=True)):
        assert start["rng_mode"] == "exact"
    with pytest.raises(ValueError, match="Unsupported RNG mode"):
        replace(_OPTIONS, rng_mode="distribution_equivalent")


def test_act_pool_defaults_to_standard_and_native_profile_uses_reported_start() -> None:
    assert _OPTIONS.start_command("SAMPLE")["act_pool"] == "standard_unlocked"
    assert _OPTIONS.start_command("SAMPLE", preflight=True)["act_pool"] == "standard_unlocked"
    profile = replace(_OPTIONS, act_pool="native_profile")
    command = profile.start_command("SAMPLE")
    assert command["act_pool"] == "native_profile" and "ascension" not in command
    receipt: JSONObject = {
        "seed": "NATIVESEED", "character": "CHARACTER.IRONCLAD", "ascension": 6,
        "act_pool": "native_profile", **_EXACT,
    }
    effective = _effective_start(profile, "SAMPLE", receipt)
    assert (effective.seed, effective.ascension, effective.act_pool) == ("NATIVESEED", 6, "native_profile")
    with pytest.raises(EngineError, match="effective start"):
        _effective_start(_OPTIONS, "SAMPLE", receipt)


def test_explicit_target_sets_native_command_and_expected_receipt() -> None:
    options = replace(_OPTIONS, ascension=3)
    target = RunTarget("CHARACTER.SILENT", 7)
    command = options.start_command("SAMPLE", preflight=True, target=target)
    assert command["character"] == "SILENT" and command["ascension"] == 7
    assert options.start_command("SAMPLE")["character"] == "Ironclad"
    assert "ascension" not in options.start_command("SAMPLE", target=RunTarget("SILENT", None))
    receipt: JSONObject = {
        "seed": "SAMPLE", "character": "CHARACTER.SILENT", "ascension": 7,
        "act_pool": "standard_unlocked", **_EXACT,
    }
    assert _effective_start(options, "SAMPLE", receipt, target=target).ascension == 7
    with pytest.raises(EngineError, match="different seed or ascension"):
        _effective_start(options, "SAMPLE", {**receipt, "ascension": 3}, target=target)
    with pytest.raises(EngineError, match="effective start"):
        _effective_start(options, "SAMPLE", {**receipt, "character": "CHARACTER.IRONCLAD"}, target=target)


@pytest.mark.parametrize(("key", "value"), [
    ("rng_mode", "distribution_equivalent"), ("rng_implementation", "native_v2"),
])
def test_native_rng_receipt_must_match_requested_mode_and_expected_implementation(key: str, value: str) -> None:
    receipt: JSONObject = {
        "seed": "SAMPLE", "character": "CHARACTER.IRONCLAD", "ascension": 0, "act_pool": "standard_unlocked",
        **_EXACT,
    }
    assert _effective_start(_OPTIONS, "SAMPLE", receipt).rng_mode == "exact"
    receipt[key] = value
    with pytest.raises(EngineError, match="different RNG mode or implementation"):
        _effective_start(_OPTIONS, "SAMPLE", receipt)


@pytest.mark.parametrize("ready", [
    {"automatic_advance_version": 2, "run_progress_scope": "per_run_v1", "run_reuse_version": 1},
    {"automatic_advance_version": 2, "run_reuse_version": 2},
])
def test_launch_requires_the_isolated_run_contract(monkeypatch: pytest.MonkeyPatch, ready: JSONObject) -> None:
    transport = AsyncMock(spec=EngineTransport)
    transport.ready = ready
    monkeypatch.setattr(EngineTransport, "launch", AsyncMock(return_value=transport))
    runtime = Mock(spec=EngineRuntime, options=_OPTIONS)
    with pytest.raises(EngineError, match="per-run isolation"):
        asyncio.run(EngineSession.launch(_OPTIONS, runtime=runtime))
    transport.retire.assert_awaited_once()


@pytest.mark.parametrize(("attempted", "expected_launches"), [(False, 2), (True, 1), (None, 1)])
def test_warm_fallback_requires_same_command_proof(
    monkeypatch: pytest.MonkeyPatch, attempted: bool | None, expected_launches: int
) -> None:
    async def run() -> None:
        workers: list[_FakeSession] = []
        failure = _start_failure(attempted, warm=True)

        async def launch() -> _FakeSession:
            worker = _FakeSession(warm_failure=failure if not workers else None)
            workers.append(worker)
            return worker

        async with EnginePool(_OPTIONS, 1) as pool:
            monkeypatch.setattr(pool, "_launch", launch)
            first = await pool.acquire()
            await first.start_run("FIRST")
            await first.release(reuse=True)
            second = await pool.acquire()
            if attempted is False:
                start = await second.start_run("SECOND")
                assert start.seed == "SECOND" and not start.reused
                assert (start.rng_mode, start.rng_implementation) == ("exact", "native_v1")
                assert second.warm_start_failure is failure
                assert second.session is workers[1]
            else:
                with pytest.raises(StartFailure) as raised:
                    await second.start_run("SECOND")
                assert raised.value.outcome_unknown
            assert len(workers) == expected_launches
            assert workers[0].starts == [("FIRST", False), ("SECOND", True)]
            with pytest.raises(EngineError, match="already attempted"):
                await second.start_run("THIRD")
            await second.release()

    asyncio.run(run())


def test_released_lease_cannot_return_a_new_owner_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        worker = _FakeSession()

        async def launch() -> _FakeSession:
            return worker

        async with EnginePool(_OPTIONS, 1) as pool:
            monkeypatch.setattr(pool, "_launch", launch)
            first = await pool.acquire()
            await first.start_run("FIRST")
            await first.release(reuse=True)
            second = await pool.acquire()
            await first.release()
            with pytest.raises(EngineError, match="released"):
                await first.start_run("LATE")
            assert worker.is_running
            start = await second.start_run("SECOND")
            assert start.reused
        assert worker.close_count == 1

    asyncio.run(run())


def test_cancel_during_startup_returns_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        worker = _FakeSession()
        starting = asyncio.Event()
        hang = asyncio.Event()

        async def launch() -> _FakeSession:
            if not starting.is_set():
                starting.set()
                await hang.wait()
            return worker

        async with EnginePool(_OPTIONS, 1) as pool:
            monkeypatch.setattr(pool, "_launch", launch)
            cancelled = asyncio.create_task(pool.acquire())
            await starting.wait()
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            async with asyncio.timeout(1):
                lease = await pool.acquire()
            assert lease.session is worker
            await lease.release()

    asyncio.run(run())


def test_pool_recycles_worker_after_max_reuses(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        workers: list[_FakeSession] = []

        async def launch() -> _FakeSession:
            worker = _FakeSession()
            workers.append(worker)
            return worker

        async with EnginePool(_OPTIONS, 1, max_reuses=2) as pool:
            monkeypatch.setattr(pool, "_launch", launch)
            for idx, expected_worker, expected_reused in (
                (0, 0, False), (1, 0, True), (2, 0, True), (3, 1, False),
            ):
                lease = await pool.acquire()
                assert lease.session is workers[expected_worker]
                started = await lease.start_run(f"SEED{idx}")
                assert started.reused is expected_reused
                await lease.release(reuse=True)
            assert workers[0].close_count == 1
            assert workers[1].is_running
        assert workers[1].close_count == 1

        primed_workers: list[_FakeSession] = []

        async def launch_primed() -> _FakeSession:
            worker = _FakeSession()
            primed_workers.append(worker)
            return worker

        async with EnginePool(_OPTIONS, 1, max_reuses=0) as pool:
            monkeypatch.setattr(pool, "_launch", launch_primed)
            # Primed (not yet started) session is still returned to idle even with max_reuses=0.
            primed = await pool.acquire()
            await primed.release(reuse=True)
            first = await pool.acquire()
            assert first.session is primed_workers[0]
            await first.start_run("COLD1")
            await first.release(reuse=True)
            assert primed_workers[0].close_count == 1
            second = await pool.acquire()
            assert second.session is primed_workers[1]
            await second.release()

    asyncio.run(run())

    with pytest.raises(ValueError, match="max_reuses"):
        EnginePool(_OPTIONS, 1, max_reuses=-1)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_real_engine_reuses_process_with_isolated_profile() -> None:
    async def run() -> None:
        async with EnginePool(_OPTIONS, 1) as pool:
            first = await pool.acquire()
            session = first.session
            ready = session.ready
            assert ready["run_progress_scope"] == "per_run_v1"
            _, identity = await session.load_catalog()
            assert await session.load_identity() == identity
            assert identity.progress_profile["source"] in ("isolated_default", "native_progress_copy")
            preflight = await session.probe_start("PY314TPROTO")
            cold = await first.start_run(preflight.seed)
            assert cold.seed == preflight.seed and not cold.reused
            assert (preflight.rng_mode, preflight.rng_implementation) == ("exact", "native_v1")
            assert (cold.rng_mode, cold.rng_implementation) == ("exact", "native_v1")
            assert isinstance(cold.frame["run_start"], dict) and _EXACT.items() <= cold.frame["run_start"].items()
            assert [trace.command for trace in session.startup_traces] == [
                "autospire_static_catalog", "autospire_grpo_start"
            ]
            assert cold.trace.sequence == 3
            frame = cold.frame
            for _ in range(6):
                if frame.get("decision") == "map_select":
                    break
                publication = frame["autospire"]
                assert isinstance(publication, dict)
                legal = publication["legal_actions"]
                assert isinstance(legal, list)
                action = legal[0]
                assert isinstance(action, dict)
                command = action["command"]
                assert isinstance(command, dict)
                frame = await session.send(command)
            assert frame.get("decision") == "map_select"
            await first.release(reuse=True)
            second = await pool.acquire()
            assert second.session is session
            hot = await second.start_run("PY314TWARM")
            assert hot.reused and second.warm_start_failure is None
            assert isinstance(hot.frame["run_start"], dict) and _EXACT.items() <= hot.frame["run_start"].items()
            assert hot.seed == "PY314TWARM" and hot.frame["decision"] == cold.frame["decision"]
            assert await session.close() == {"code": 0, "signal": None}
            await second.release()

    asyncio.run(run())
