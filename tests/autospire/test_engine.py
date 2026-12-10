from __future__ import annotations

import asyncio
import os
from base64 import b64encode
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from autospire import public_decision_pb as wire
from autospire.engine import GAME_BUILD, RunTarget
from autospire.engine.catalog import CatalogSources, build_definition_catalog
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    EnginePool,
    EngineRuntime,
    EngineSession,
    StartedRecipeRun,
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
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import RecipeVocabulary
from autospire.representation.vocabulary import EntityVocabulary

_OPTIONS = EngineOptions(Path("vendor/sts2-cli"))
_TRACE = CommandTrace("start_run", 2, "error", 1, 1.0, 1.0, 1.0, None)
_EXACT = {"rng_mode": "exact", "rng_implementation": "native_v1"}
_VOCABULARY = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="TEST-VOCAB"), 1)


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

    async def install_recipe_vocabulary(
        self, vocabulary: wire.RecipeVocabulary, *, critic_inputs: bool = False,
    ) -> None:
        assert vocabulary.vocabulary_id == _VOCABULARY.message.vocabulary_id and not critic_inputs

    async def start_recipe_run(
        self, seed: str, *, reuse: bool = False, target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        assert target is None
        self.starts.append((seed, reuse))
        self.started = True
        if reuse and self.warm_failure is not None:
            await self.retire()
            raise self.warm_failure
        if reuse:
            self.reuse_count += 1
        effective = EffectiveStart(
            seed, "CHARACTER.IRONCLAD", 0, "standard_unlocked",
            rng_mode="exact", rng_implementation="native_v1",
        )
        return StartedRecipeRun({}, b"", _TRACE, effective, reuse)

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


def test_act_pool_is_fixed_to_standard_unlocked() -> None:
    assert _OPTIONS.start_command("SAMPLE")["act_pool"] == "standard_unlocked"
    assert _OPTIONS.start_command("SAMPLE", preflight=True)["act_pool"] == "standard_unlocked"
    with pytest.raises(ValueError, match="act pool"):
        replace(_OPTIONS, act_pool="native_profile")
    receipt: JSONObject = {
        "seed": "SAMPLE", "character": "CHARACTER.IRONCLAD", "ascension": 0,
        "act_pool": "native_profile", **_EXACT,
    }
    with pytest.raises(EngineError, match="effective start"):
        _effective_start(_OPTIONS, "SAMPLE", receipt)


def test_runtime_resolve_accepts_custom_path_prefers_local_dotnet_and_falls_back_to_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fork = tmp_path / "fork"
    assembly = fork / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assembly.parent.mkdir(parents=True)
    assembly.write_bytes(b"headless")
    game = fork / "lib/sts2.dll"
    game.parent.mkdir(parents=True)
    game.write_bytes(b"game")
    custom_dotnet = tmp_path / "custom-dir/my-dotnet"
    custom_dotnet.parent.mkdir(parents=True)
    custom_dotnet.write_bytes(b"#!/bin/sh\n")
    custom_dotnet.chmod(0o755)

    runtime = EngineRuntime.resolve(EngineOptions(Path("fork"), custom_dotnet, repository=tmp_path))
    assert runtime.host == custom_dotnet.resolve()
    assert runtime.assembly == assembly.resolve()
    assert runtime.game == game.resolve()
    assert runtime.environment["STS2_LIB"] == str((fork / "lib").resolve())

    # Without .local/runtime/dotnet/dotnet, default Path("dotnet") falls back to PATH.
    monkeypatch.setattr("autospire.engine.session.shutil.which", lambda name: str(custom_dotnet) if name == "dotnet" else None)
    via_path = EngineRuntime.resolve(EngineOptions(Path("fork"), Path("dotnet"), repository=tmp_path))
    assert via_path.host == custom_dotnet.resolve()

    # When .local/runtime/dotnet/dotnet exists and is executable, default Path("dotnet") prefers it over PATH.
    local_dotnet = tmp_path / ".local/runtime/dotnet/dotnet"
    local_dotnet.parent.mkdir(parents=True)
    local_dotnet.write_bytes(b"#!/bin/sh\n")
    local_dotnet.chmod(0o755)
    via_local = EngineRuntime.resolve(EngineOptions(Path("fork"), Path("dotnet"), repository=tmp_path))
    assert via_local.host == local_dotnet.resolve()

    custom_dotnet.chmod(0o644)
    with pytest.raises(EngineError, match="not executable"):
        EngineRuntime.resolve(EngineOptions(Path("fork"), custom_dotnet, repository=tmp_path))


def test_runtime_resolve_falls_back_to_sts2_game_dir_when_fork_lib_lacks_game_dll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fork = tmp_path / "fork"
    assembly = fork / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assembly.parent.mkdir(parents=True)
    assembly.write_bytes(b"headless")
    custom_dotnet = tmp_path / "dotnet"
    custom_dotnet.write_bytes(b"#!/bin/sh\n")
    custom_dotnet.chmod(0o755)
    options = EngineOptions(Path("fork"), custom_dotnet, repository=tmp_path)

    monkeypatch.delenv("STS2_GAME_DIR", raising=False)
    with pytest.raises(EngineError, match="native game assembly"):
        EngineRuntime.resolve(options)

    empty_dir = tmp_path / "empty-game-dir"
    empty_dir.mkdir()
    monkeypatch.setenv("STS2_GAME_DIR", str(empty_dir))
    with pytest.raises(EngineError, match="native game assembly"):
        EngineRuntime.resolve(options)

    installed_dir = tmp_path / "installed-game"
    installed_dir.mkdir()
    installed_game = installed_dir / "sts2.dll"
    installed_game.write_bytes(b"installed-game")
    monkeypatch.setenv("STS2_GAME_DIR", str(installed_dir))
    fallback = EngineRuntime.resolve(options)
    assert fallback.game == installed_game.resolve()
    assert fallback.environment["STS2_LIB"] == str((fork / "lib").resolve())

    local_game = fork / "lib/sts2.dll"
    local_game.parent.mkdir(parents=True)
    local_game.write_bytes(b"local-game")
    preferred = EngineRuntime.resolve(options)
    assert preferred.game == local_game.resolve()


def test_install_recipe_vocabulary_caches_binding_and_validates_handshake() -> None:
    async def run() -> None:
        vocabulary = wire.RecipeVocabulary(vocabulary_id="VOCAB-1", definitions=["CARD.STRIKE"])
        other = wire.RecipeVocabulary(vocabulary_id="VOCAB-2", definitions=["CARD.DEFEND"])
        expected_payload = b64encode(vocabulary.to_binary()).decode("ascii")
        trace = CommandTrace("autospire_install_recipe_vocabulary", 1, "recipe_vocabulary_installed", 16, 1.0, 1.0, 1.0, None)
        sent: list[JSONObject] = []

        async def send_reply(command: JSONObject) -> EngineReply:
            sent.append(dict(command))
            vocab_id = "VOCAB-2" if len(sent) == 3 else "VOCAB-1"
            frame: JSONObject = {"type": "recipe_vocabulary_installed", "vocabulary_id": vocab_id}
            if command.get("critic_inputs"):
                frame["critic_move_count"] = 12.0
                frame["critic_move_vocabulary_id"] = "MOVES-V1"
            return EngineReply(frame, b"", trace)

        transport = AsyncMock(spec=EngineTransport)
        transport.send_reply.side_effect = send_reply
        session = EngineSession(_OPTIONS, Mock(spec=EngineRuntime, options=_OPTIONS), transport)

        await session.install_recipe_vocabulary(vocabulary)
        await session.install_recipe_vocabulary(vocabulary)
        assert sent == [{"cmd": "autospire_install_recipe_vocabulary", "vocabulary": expected_payload}]
        assert session.critic_move_count == 0 and session.critic_move_vocabulary_id is None

        await session.install_recipe_vocabulary(vocabulary, critic_inputs=True)
        await session.install_recipe_vocabulary(vocabulary, critic_inputs=True)
        assert len(sent) == 2
        assert sent[1] == {
            "cmd": "autospire_install_recipe_vocabulary", "vocabulary": expected_payload, "critic_inputs": True,
        }
        assert session.critic_move_count == 12 and session.critic_move_vocabulary_id == "MOVES-V1"

        await session.install_recipe_vocabulary(other)
        assert len(sent) == 3

    asyncio.run(run())


@pytest.mark.parametrize(("critic_inputs", "reply_frame", "error"), [
    (False, {"type": "recipe_vocabulary_installed", "vocabulary_id": "WRONG"}, "did not install the model recipe vocabulary"),
    (False, {"type": "other", "vocabulary_id": "TEST-VOCAB"}, "did not install the model recipe vocabulary"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB", "critic_move_vocabulary_id": "M"},
     "critic move vocabulary size"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB",
            "critic_move_count": -1, "critic_move_vocabulary_id": "M"}, "critic move vocabulary size"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB",
            "critic_move_count": True, "critic_move_vocabulary_id": "M"}, "critic move vocabulary size"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB",
            "critic_move_count": 2**32 + 1, "critic_move_vocabulary_id": "M"}, "critic move vocabulary size"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB",
            "critic_move_count": 4, "critic_move_vocabulary_id": ""}, "critic move vocabulary"),
    (True, {"type": "recipe_vocabulary_installed", "vocabulary_id": "TEST-VOCAB",
            "critic_move_count": 4}, "critic move vocabulary"),
])
def test_install_recipe_vocabulary_rejects_invalid_handshake_replies(
    critic_inputs: bool, reply_frame: JSONObject, error: str,
) -> None:
    async def run() -> None:
        trace = CommandTrace("autospire_install_recipe_vocabulary", 1, "recipe_vocabulary_installed", 16, 1.0, 1.0, 1.0, None)
        transport = AsyncMock(spec=EngineTransport)
        transport.send_reply.return_value = EngineReply(reply_frame, b"", trace)
        session = EngineSession(_OPTIONS, Mock(spec=EngineRuntime, options=_OPTIONS), transport)
        with pytest.raises(EngineError, match=error):
            await session.install_recipe_vocabulary(_VOCABULARY.message, critic_inputs=critic_inputs)
        # Failed handshake must not cache the binding.
        with pytest.raises(EngineError, match=error):
            await session.install_recipe_vocabulary(_VOCABULARY.message, critic_inputs=critic_inputs)
        assert transport.send_reply.await_count == 2

    asyncio.run(run())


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
            await first.start_recipe_run("FIRST", _VOCABULARY)
            await first.release(reuse=True)
            second = await pool.acquire()
            if attempted is False:
                start = await second.start_recipe_run("SECOND", _VOCABULARY)
                assert start.effective.seed == "SECOND" and not start.reused
                assert (start.effective.rng_mode, start.effective.rng_implementation) == ("exact", "native_v1")
                assert second.warm_start_failure is failure
                assert second.session is workers[1]
            else:
                with pytest.raises(StartFailure) as raised:
                    await second.start_recipe_run("SECOND", _VOCABULARY)
                assert raised.value.outcome_unknown
            assert len(workers) == expected_launches
            assert workers[0].starts == [("FIRST", False), ("SECOND", True)]
            with pytest.raises(EngineError, match="already attempted"):
                await second.start_recipe_run("THIRD", _VOCABULARY)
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
            await first.start_recipe_run("FIRST", _VOCABULARY)
            await first.release(reuse=True)
            second = await pool.acquire()
            await first.release()
            with pytest.raises(EngineError, match="released"):
                await first.start_recipe_run("LATE", _VOCABULARY)
            assert worker.is_running
            start = await second.start_recipe_run("SECOND", _VOCABULARY)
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
                started = await lease.start_recipe_run(f"SEED{idx}", _VOCABULARY)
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
            await first.start_recipe_run("COLD1", _VOCABULARY)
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
            profiles = await session.load_catalog()
            catalog = build_definition_catalog(profiles, CatalogSources.read(_OPTIONS.repository))
            vocabulary = RecipeVocabulary.from_entities(
                EntityVocabulary.from_catalog(catalog.record, GAME_BUILD), catalog.canonical_card_parameters,
            )
            preflight = await session.probe_start("PY314TPROTO")
            cold = await first.start_recipe_run(preflight.seed, vocabulary)
            assert cold.effective.seed == preflight.seed and not cold.reused
            assert (preflight.rng_mode, preflight.rng_implementation) == ("exact", "native_v1")
            assert (cold.effective.rng_mode, cold.effective.rng_implementation) == ("exact", "native_v1")
            assert isinstance(cold.body, RecipeWireReply)
            scene, = cold.body.bind(vocabulary)
            for _ in range(6):
                assert scene.routes is not None
                if any(action.operation == "travel" for action in scene.routes.actions):
                    break
                action = next(route for route in scene.routes.actions if route.choice is None)
                moved = await session.send_recipe_action(scene.revision, action.command_ordinal)
                assert isinstance(moved.body, RecipeWireReply)
                scene, = moved.body.bind(vocabulary, scene)
            assert scene.routes is not None and any(action.operation == "travel" for action in scene.routes.actions)
            await first.release(reuse=True)
            second = await pool.acquire()
            assert second.session is session
            hot = await second.start_recipe_run("PY314TWARM", vocabulary)
            assert hot.reused and second.warm_start_failure is None
            assert hot.effective.seed == "PY314TWARM"
            assert (hot.effective.rng_mode, hot.effective.rng_implementation) == ("exact", "native_v1")
            assert isinstance(hot.body, RecipeWireReply)
            assert await session.close() == {"code": 0, "signal": None}
            await second.release()

    asyncio.run(run())
