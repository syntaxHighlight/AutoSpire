from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.engine.session import (
    EngineOptions,
    EnginePool,
    StartedRun,
    StartFailure,
    _effective_start,
)
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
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
        return StartedRun(
            seed, "CHARACTER.IRONCLAD", 0, "legacy_default", {}, _TRACE, reuse,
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


@pytest.mark.parametrize(("key", "value"), [
    ("rng_mode", "distribution_equivalent"), ("rng_implementation", "native_v2"),
])
def test_native_rng_receipt_must_match_requested_mode_and_expected_implementation(key: str, value: str) -> None:
    receipt: JSONObject = {
        "seed": "SAMPLE", "character": "CHARACTER.IRONCLAD", "ascension": 0, "act_pool": "legacy_default",
        **_EXACT,
    }
    assert _effective_start(_OPTIONS, "SAMPLE", receipt).rng_mode == "exact"
    receipt[key] = value
    with pytest.raises(EngineError, match="different RNG mode or implementation"):
        _effective_start(_OPTIONS, "SAMPLE", receipt)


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


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_real_engine_reuses_process_with_isolated_profile() -> None:
    async def run() -> None:
        async with EnginePool(_OPTIONS, 1) as pool:
            first = await pool.acquire()
            session = first.session
            ready = session.ready
            assert ready["run_progress_scope"] == "per_run_v1"
            cat = await session.load_catalog()
            identity = await session.load_identity()
            assert cat.frame["runtime_identity"] == identity.frame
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
