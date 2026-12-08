"""Attested native engine launches, starts and reusable process leases."""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import sys
from base64 import b64encode
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self
from uuid import uuid4

from autospire import public_decision_pb as wire
from autospire.config import integer, real, string
from autospire.engine import (
    ACT_POOLS,
    GAME_BUILD,
    LINUX_X86_64_GAME_SHA256,
    NATIVE_PROFILE_ACT_POOL,
    ORIGINAL_GAME_SHA256,
    STANDARD_ACT_POOL,
    RunTarget,
)
from autospire.engine.transport import (
    CommandTrace,
    EngineError,
    EngineReply,
    EngineTransport,
)
from autospire.identity import is_content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import Publication, PublicationError, wire_integer
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode
from autospire.typed_publication import (
    ReplyBody,
    TypedActionAdvance,
    TypedAdvance,
    TypedDecision,
    TypedPublicationError,
)

if TYPE_CHECKING:
    from autospire.mlx_model.recipe_steps import RecipeChoiceToken

_HEADLESS_ASSEMBLY = Path("src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
DEFAULT_MAX_REUSES = 128


@dataclass(frozen=True, slots=True)
class EngineOptions:
    fork: Path
    dotnet: Path
    repository: Path = Path(".")
    character: str = "Ironclad"
    ascension: int | None = None
    act_pool: str = STANDARD_ACT_POOL
    locale: str = "en"
    timeout: float = 120
    rng_mode: str = EXACT_RNG_MODE
    command_timing: bool = False

    def __post_init__(self) -> None:
        require_rng_mode(self.rng_mode)
        if not self.character.strip() or not self.locale.strip() or self.act_pool not in ACT_POOLS:
            raise ValueError("engine character, locale and act pool must be valid")
        if self.ascension is not None and (type(self.ascension) is not int or not 0 <= self.ascension <= 10):
            raise ValueError("engine ascension must be an integer from 0 through 10")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("engine timeout must be positive and finite")

    @classmethod
    def from_config(cls, engine: JSONObject, *, command_timing: bool = False) -> Self:
        return cls(
            fork=Path(string(engine, "fork")), dotnet=Path(string(engine, "dotnet")),
            character=string(engine, "character"), act_pool=string(engine, "actPool", STANDARD_ACT_POOL),
            locale=string(engine, "locale"),
            ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
            timeout=real(engine, "timeoutSeconds"),
            rng_mode=string(engine, "rngMode"),
            command_timing=command_timing,
        )

    def start_command(
        self, seed: str, *, reuse: bool = False, preflight: bool = False, target: RunTarget | None = None,
    ) -> JSONObject:
        if not seed.strip():
            raise ValueError("engine start requires a nonempty seed")
        if reuse and preflight:
            raise ValueError("preflight does not start a reused run")
        character = self.character if target is None else target.character.upper().removeprefix("CHARACTER.")
        ascension = self.ascension if target is None else target.ascension
        frame: JSONObject = {
            "cmd": "autospire_grpo_start" if preflight else "start_run",
            "seed": seed, "character": character,
            "act_pool": self.act_pool, "lang": self.locale, "rng_mode": self.rng_mode,
        }
        if ascension is not None:
            frame["ascension"] = ascension
        if reuse:
            frame["reuse_process"] = True
        return frame


@dataclass(frozen=True, slots=True)
class _NativeFile:
    path: Path
    signature: tuple[int, int, int, int, int]

    @staticmethod
    def _signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
        if not stat.S_ISREG(info.st_mode):
            raise EngineError("expected a regular native input file")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    @classmethod
    def resolve(cls, filename: Path) -> Self:
        try:
            path = filename.resolve(strict=True)
            return cls(path, cls._signature(path.stat()))
        except OSError as error:
            raise EngineError(f"cannot read native input {filename}") from error

    def check(self) -> None:
        try:
            observed = self._signature(self.path.stat())
        except OSError as error:
            raise EngineError(f"native input disappeared: {self.path}") from error
        if observed != self.signature:
            raise EngineError(f"native input changed: {self.path}")

    def digest(self) -> str:
        with self.path.open("rb") as file:
            if self._signature(os.fstat(file.fileno())) != self.signature:
                raise EngineError(f"native input changed: {self.path}")
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        self.check()
        return digest


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    engine_sha256: str
    game_sha256: str
    progress_profile: JSONObject
    frame: JSONObject


@dataclass(frozen=True, slots=True)
class EngineRuntime:
    """The measured assemblies and profile inputs shared by a worker pool."""

    options: EngineOptions
    fork: Path
    host: _NativeFile
    assembly: _NativeFile
    release: _NativeFile
    game: _NativeFile
    progress: _NativeFile | None
    crystal: _NativeFile | None
    engine_sha256: str
    game_sha256: str
    progress_sha256: str | None
    crystal_sha256: str | None
    environment: dict[str, str]

    @classmethod
    def resolve(cls, options: EngineOptions) -> Self:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        host = _NativeFile.resolve(repository / options.dotnet)
        approved_hosts = [
            repository / ".local/runtime/dotnet/dotnet",
            Path.home() / ".dotnet/dotnet",
            *(Path(path) for path in (
                "/usr/bin/dotnet", "/usr/share/dotnet/dotnet", "/usr/local/share/dotnet/dotnet",
                "/opt/homebrew/bin/dotnet", "/usr/local/bin/dotnet",
            )),
        ]
        if host.path not in {path.resolve() for path in approved_hosts} or not os.access(host.path, os.X_OK):
            raise EngineError("dotnet is outside the approved native runtime locations")
        assembly = _NativeFile.resolve(fork / _HEADLESS_ASSEMBLY)
        release = _NativeFile.resolve(repository / "vendor/sts2-cli" / _HEADLESS_ASSEMBLY)
        engine_digest = assembly.digest()
        if assembly != release and release.digest() != engine_digest:
            raise EngineError("running engine differs from the local fork Release assembly")

        environment = dict(os.environ)
        lib = fork / "lib"
        installed = environment.get("STS2_GAME_DIR", "").strip()
        candidates = [lib / "sts2.dll.original"]
        if installed:
            candidates.append(Path(installed) / "sts2.dll")
        candidates.append(lib / "sts2.dll")
        original = next((path for path in candidates if path.is_file()), None)
        if original is None:
            raise EngineError("could not locate the configured native game assembly")
        game = _NativeFile.resolve(original)
        game_digest = game.digest()
        expected_game = LINUX_X86_64_GAME_SHA256 if sys.platform == "linux" else ORIGINAL_GAME_SHA256
        if game_digest != expected_game:
            raise EngineError("native game assembly differs from the original game build")

        def capture_input(name: str) -> _NativeFile | None:
            value = environment.get(name)
            if not value:
                return None
            source = _NativeFile.resolve(Path(value))
            environment[name] = str(source.path)
            return source

        progress = capture_input("AUTOSPIRE_PROGRESS_FILE")
        crystal = capture_input("AUTOSPIRE_CRYSTAL_APPEARANCE")
        environment["STS2_LIB"] = str(lib)
        if options.command_timing:
            environment["AUTOSPIRE_COMMAND_TIMING"] = "1"
        return cls(
            options, fork, host, assembly, release, game, progress, crystal, engine_digest, game_digest,
            progress.digest() if progress else None, crystal.digest() if crystal else None,
            environment,
        )

    @property
    def producer(self) -> JSONObject:
        return {
            "producer": "local_fork_release_v1",
            "game_build": GAME_BUILD,
            "game_sha256": self.game_sha256,
            "engine_sha256": self.engine_sha256,
        }

    def check_files(self) -> None:
        for source in (self.host, self.assembly, self.game, self.progress, self.crystal):
            if source is not None:
                source.check()
        if self.release != self.assembly:
            self.release.check()

    def attest(self, data: JSONValue) -> RuntimeIdentity:
        self.check_files()
        if not isinstance(data, dict):
            raise EngineError("engine did not publish runtime identity")
        for key, native, digest in (
            ("headless", self.assembly, self.engine_sha256),
            ("game", self.game, self.game_sha256),
        ):
            item = data.get(key)
            path = item.get("path") if isinstance(item, dict) else None
            if not isinstance(item, dict) or not isinstance(path, str) or not path or (
                item.get("sha256") != digest or _NativeFile.resolve(Path(path)) != native
            ):
                raise EngineError(f"native channel did not attest the launched {key} assembly")
        profile: JSONObject = {"source": "isolated_default"}
        if self.progress_sha256 is not None:
            profile = {"source": "native_progress_copy", "sha256": self.progress_sha256}
        if data.get("progress_profile") != profile:
            raise EngineError("native channel did not attest the requested progress profile")
        return RuntimeIdentity(self.engine_sha256, self.game_sha256, profile, data)


@dataclass(frozen=True, slots=True)
class EffectiveStart:
    seed: str
    character: str
    ascension: int
    act_pool: str
    rng_mode: str = field(kw_only=True)
    rng_implementation: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class StartedRun(EffectiveStart):
    body: JSONObject | Publication
    trace: CommandTrace
    reused: bool

    @property
    def frame(self) -> JSONObject:
        return self.body.diagnostic() if isinstance(self.body, Publication) else self.body

    @property
    def publication(self) -> Publication:
        if isinstance(self.body, Publication):
            return self.body
        return Publication.from_frame(self.body)

    @property
    def run_start(self) -> JSONValue:
        fields = self.body.frame if isinstance(self.body, Publication) else self.body
        return fields.get("run_start")


@dataclass(frozen=True, slots=True)
class StartedRecipeRun(EngineReply):
    effective: EffectiveStart
    reused: bool


@dataclass(frozen=True, slots=True)
class RecipeChoicePrefix:
    selection: tuple[int, ...]
    legal: tuple[RecipeChoiceToken, ...]


class StartFailure(EngineError):
    """Failure at an original slot's start boundary."""

    def __init__(self, reply: EngineReply, *, warm: bool, detail: str | None = None) -> None:
        frame = reply.body if isinstance(reply.body, dict) else {"type": reply.trace.response_type}
        message = frame.get("message")
        super().__init__(detail or (message if isinstance(message, str) and message else "expected initial native decision"))
        self.frame = frame
        self.trace = reply.trace
        self.may_retry_cold = (
            warm and frame.get("type") == "error"
            and frame.get("error_kind") == "fault"
            and frame.get("error_code") == "reuse_unavailable"
            and frame.get("start_attempted") is False
        )
        self.outcome_unknown = not self.may_retry_cold and not _is_rejection(frame)


def _is_rejection(frame: JSONObject) -> bool:
    return frame.get("type") == "error" and frame.get("error_kind") == "rejection"


def _prefix_coordinates(value: JSONValue) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise EngineError("native prefix did not publish a coordinate list")
    result = []
    for coordinate in value:
        number = wire_integer(coordinate)
        if number is None or number < 0:
            raise EngineError("native prefix published an invalid coordinate")
        result.append(number)
    return tuple(result)


def _invalidated_session(body: ReplyBody) -> bool:
    if isinstance(body, RecipeWireReply):
        return body.failure is not None
    if isinstance(body, TypedActionAdvance):
        return isinstance(body.advance, dict) or body.advance.stop == "interrupted"
    if isinstance(body, TypedAdvance):
        return body.stop == "interrupted"
    if isinstance(body, dict):
        match body.get("type"):
            case "error":
                return not _is_rejection(body)
            case "advance_result":
                return body.get("stop") == "interrupted"
            case "action_advance_result" if isinstance(advance := body.get("advance"), dict):
                return advance.get("type") == "error" or advance.get("stop") == "interrupted"
    return False


def _effective_start(
    options: EngineOptions, requested_seed: str, native: JSONValue, *, target: RunTarget | None = None,
) -> EffectiveStart:
    if not isinstance(native, dict):
        raise EngineError("native engine did not publish its effective start")
    if native.get("rng_mode") != options.rng_mode or native.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION:
        raise EngineError("native engine published a different RNG mode or implementation")
    character = (options.character if target is None else target.character).upper()
    if not character.startswith("CHARACTER."):
        character = "CHARACTER." + character
    seed, ascension = native.get("seed"), native.get("ascension")
    if (
        not isinstance(seed, str) or not seed or native.get("character") != character
        or native.get("act_pool") != options.act_pool
        or isinstance(ascension, bool)
        or not isinstance(ascension, (int, float)) or not 0 <= ascension <= 10
        or int(ascension) != ascension
    ):
        raise EngineError("native engine did not publish its effective start")
    requested_ascension = options.ascension if target is None else target.ascension
    if options.act_pool != NATIVE_PROFILE_ACT_POOL and (seed != requested_seed or ascension != (requested_ascension or 0)):
        raise EngineError("native engine started with a different seed or ascension")
    return EffectiveStart(
        seed, character, int(ascension), options.act_pool,
        rng_mode=options.rng_mode, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
    )


def parse_native_archive_seal(reply: JSONObject) -> JSONObject:
    byte_count, frame_count = (wire_integer(reply.get(key)) for key in ("byte_count", "frame_count"))
    digest, write_ms, revision = (reply.get(key) for key in ("prefix_sha256", "write_ms", "last_revision"))
    if (reply.get("type") != "native_public_archive_sealed" or byte_count is None or frame_count is None
            or not 0 < frame_count <= byte_count <= 2**53 - 1 or not isinstance(digest, str)
            or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
            or not isinstance(write_ms, (int, float)) or isinstance(write_ms, bool) or not isfinite(write_ms)
            or write_ms < 0 or not isinstance(revision, str) or not revision):
        raise EngineError("engine did not seal the native public archive")
    return {**reply, "byte_count": byte_count, "frame_count": frame_count}


class EngineSession:
    def __init__(
        self, options: EngineOptions, runtime: EngineRuntime, transport: EngineTransport
    ) -> None:
        self.options = options
        self.runtime = runtime
        self.transport = transport
        self.worker_id = str(uuid4())
        self._identity: RuntimeIdentity | None = None
        self._confirmed_run = False
        self._started_once = False
        self._reuse_count = 0
        self._public_archive_active = False
        self._startup_traces: list[CommandTrace] = []
        self._recipe_binding: tuple[str, bool] | None = None
        self._critic_move_count = 0
        self._critic_move_vocabulary_id: str | None = None
        self._lock = asyncio.Lock()

    @classmethod
    async def launch(
        cls, options: EngineOptions, *, runtime: EngineRuntime | None = None,
        legacy_diagnostic: tuple[str, ...] | None = None,
    ) -> Self:
        if runtime is None:
            runtime = await asyncio.to_thread(EngineRuntime.resolve, options)
        if runtime.options != options:
            raise ValueError("engine options differ from the resolved runtime")
        runtime.check_files()
        typed = legacy_diagnostic is None
        flags = ("--public-decisions",) if typed else legacy_diagnostic
        arguments = [str(runtime.assembly.path), "--protobuf", *flags]
        transport = await EngineTransport.launch(
            runtime.host.path, arguments, cwd=runtime.fork,
            env=runtime.environment, timeout=options.timeout, public_decisions=typed,
        )
        ready = transport.ready
        if (ready.get("automatic_advance_version") != 2 or ready.get("run_reuse_version") != 2
                or ready.get("run_progress_scope") != "per_run_v1"):
            await transport.retire()
            raise EngineError("engine did not attest automatic advance and per-run isolation for reuse")
        if typed and any(ready.get(flag) is not True for flag in (
            "public_decisions", "card_parameter_columns", "combat_action_ir", "native_public_archive",
        )):
            await transport.retire()
            raise EngineError("engine did not attest the typed decision publication")
        return cls(options, runtime, transport)

    @property
    def ready(self) -> JSONObject:
        return self.transport.ready

    @property
    def is_running(self) -> bool:
        return self.transport.is_running

    @property
    def can_reuse(self) -> bool:
        return self._confirmed_run and self.is_running

    @property
    def is_primed(self) -> bool:
        return not self._started_once and self.is_running

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    @property
    def startup_traces(self) -> tuple[CommandTrace, ...]:
        return tuple(self._startup_traces)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def _send(self, command: Mapping[str, JSONValue]) -> EngineReply:
        result = await self.transport.send_reply(command)
        if _invalidated_session(result.body):
            self._confirmed_run = False
            if not self._public_archive_active or (
                isinstance(result.body, dict) and "native_archive_prefix" in result.body
            ):
                await self.retire()
        if not self._started_once and (result.trace.command, result.trace.response_type) in {
            ("autospire_runtime_identity", "runtime_identity"),
            ("autospire_static_catalog", "static_catalog"),
            ("autospire_grpo_start", "grpo_start"),
        }:
            self._startup_traces.append(result.trace)
        return result

    async def send(self, command: Mapping[str, JSONValue]) -> JSONObject:
        return (await self.send_reply(command)).frame

    async def send_reply(self, command: Mapping[str, JSONValue]) -> EngineReply:
        async with self._lock:
            return await self._send(command)

    async def load_identity(self) -> RuntimeIdentity:
        async with self._lock:
            return await self._load_identity()

    async def _load_identity(self) -> RuntimeIdentity:
        try:
            if self._identity is not None:
                self.runtime.check_files()
                return self._identity
            reply = await self._send({"cmd": "autospire_runtime_identity"})
            if reply.frame.get("type") != "runtime_identity":
                raise EngineError("expected native runtime identity")
            self._identity = self.runtime.attest(reply.frame.get("runtime_identity"))
            return self._identity
        except EngineError:
            await self.retire()
            raise

    async def load_catalog(self) -> tuple[list[JSONValue], RuntimeIdentity]:
        async with self._lock:
            try:
                reply = await self._send({"cmd": "autospire_static_catalog"})
                frame = reply.frame
                if frame.get("type") == "error":
                    raise EngineError(str(frame.get("message", "native static catalog failed")))
                profiles = frame.get("profiles")
                if (
                    frame.get("type") != "static_catalog"
                    or frame.get("schema") != "autospire-native-static-catalog-v1"
                    or frame.get("game_build") != GAME_BUILD
                    or not isinstance(profiles, list)
                ):
                    raise EngineError("expected a current native static catalog")
                identity = self.runtime.attest(frame.get("runtime_identity"))
                if self._identity is not None and self._identity != identity:
                    raise EngineError("static catalog and engine runtime identities differ")
                self._identity = identity
                return profiles, identity
            except EngineError:
                await self.retire()
                raise

    async def probe_start(self, seed: str, *, target: RunTarget | None = None) -> EffectiveStart:
        async with self._lock:
            try:
                reply = await self._send(self.options.start_command(seed, preflight=True, target=target))
                if reply.frame.get("type") != "grpo_start":
                    raise EngineError(str(reply.frame.get("message", "native GRPO start preflight failed")))
                return _effective_start(self.options, seed, reply.frame.get("run_start"), target=target)
            except EngineError:
                await self.retire()
                raise

    async def install_recipe_vocabulary(self, vocabulary: wire.RecipeVocabulary, *, critic_inputs: bool = False) -> None:
        binding = (vocabulary.vocabulary_id, critic_inputs)
        async with self._lock:
            if self._recipe_binding == binding:
                return
            command: JSONObject = {
                "cmd": "autospire_install_recipe_vocabulary",
                "vocabulary": b64encode(vocabulary.to_binary()).decode("ascii"),
            }
            if critic_inputs:
                command["critic_inputs"] = True
            reply = (await self._send(command)).frame
            if (reply.get("type") != "recipe_vocabulary_installed"
                    or reply.get("vocabulary_id") != vocabulary.vocabulary_id):
                raise EngineError("engine did not install the model recipe vocabulary")
            if critic_inputs:
                move_count = wire_integer(reply.get("critic_move_count"))
                move_id = reply.get("critic_move_vocabulary_id")
                if move_count is None or not 0 <= move_count <= 2**32:
                    raise EngineError("engine did not identify the critic move vocabulary size")
                if not isinstance(move_id, str) or not is_content_id(move_id):
                    raise EngineError("engine did not identify the critic move vocabulary")
                self._critic_move_count = move_count
                self._critic_move_vocabulary_id = move_id
            self._recipe_binding = binding

    @property
    def critic_move_count(self) -> int:
        return self._critic_move_count

    @property
    def critic_move_vocabulary_id(self) -> str | None:
        return self._critic_move_vocabulary_id

    async def publish_recipe_prefix(
        self, decision: DecisionRecipes, route: int, picks: tuple[int, ...], target: int | None = None,
    ) -> tuple[RecipeChoicePrefix, CommandTrace]:
        """Read the legal successors after an optional add to the unsettled choice."""
        command: JSONObject = {
            "cmd": "autospire_recipe_prefix", "revision": decision.revision,
            "recipe_route": route, "selection": list(picks),
        }
        if target is not None:
            command["target"] = target
        reply = await self.send_reply(command)
        frame = reply.body
        if not isinstance(frame, dict):
            raise EngineError("expected native recipe prefix publication")
        if frame.get("type") == "error":
            raise EngineError(str(frame.get("message", "native recipe prefix was rejected")))
        if (frame.get("type") != "recipe_prefix" or frame.get("revision") != decision.revision
                or wire_integer(frame.get("recipe_route")) != route):
            raise EngineError("native recipe prefix names a different decision or route")
        published = _prefix_coordinates(frame.get("selection"))
        expected = picks if target is None else (*picks, target)
        if published != expected:
            raise EngineError("native recipe prefix names a different selection")
        routes = decision.routes
        if routes is None or not 0 <= route <= len(routes.actions):
            raise EngineError("native recipe prefix has no decision route")
        choice = routes.actions[route].choice if route < len(routes.actions) else routes.choice
        if choice is None:
            raise EngineError("native recipe prefix names a route without a choice")
        if (any(pick >= len(choice.rows) for pick in published)
                or _prefix_coordinates(frame.get("selected_rows")) != tuple(choice.rows[pick] for pick in published)):
            raise EngineError("native recipe prefix selected rows disagree with the decision layout")
        additions = _prefix_coordinates(frame.get("legal_add_ordinals"))
        if (additions and additions[-1] >= len(choice.rows)) or any(a >= b for a, b in pairwise(additions)):
            raise EngineError("native recipe prefix published invalid add ordinals")
        can_confirm, can_cancel = frame.get("can_confirm"), frame.get("can_cancel")
        if not isinstance(can_confirm, bool) or not isinstance(can_cancel, bool):
            raise EngineError("native recipe prefix published invalid completion flags")
        legal: list[RecipeChoiceToken] = []
        if can_cancel:
            legal.append("cancel")
        if can_confirm:
            legal.append("submit")
        legal.extend(additions)
        if not legal:
            raise EngineError("native recipe prefix published no legal successor")
        return RecipeChoicePrefix(published, tuple(legal)), reply.trace

    async def send_recipe_action(
        self, revision: str, route: int, selection: Sequence[int] | None = None,
        *, max_steps: int | None = None,
    ) -> EngineReply:
        command: JSONObject = {"cmd": "action", "revision": revision, "recipe_route": route}
        if selection is not None:
            command["selection"] = list(selection)
        if max_steps is not None:
            command["advance"] = {"revision": revision, "max_steps": max_steps}
        return await self.send_reply(command)

    async def seal_public_archive(self) -> JSONObject:
        async with self._lock:
            reply = await self._send({"cmd": "autospire_seal_public_archive"})
            proof = parse_native_archive_seal(reply.frame)
            self._public_archive_active = False
            return proof

    async def start_run(
        self, seed: str, *, reuse: bool = False, native_archive: Path | None = None,
    ) -> StartedRun:
        async with self._lock:
            reply = await self._start_reply(seed, reuse, native_archive)
            try:
                body = reply.body
                if reply.trace.response_type != "decision":
                    raise StartFailure(reply, warm=reuse)
                if isinstance(body, TypedDecision):
                    publication = Publication.from_typed(body)
                elif isinstance(body, dict):
                    publication = Publication.from_frame(body)
                else:
                    raise StartFailure(reply, warm=reuse)
                frame = publication.frame
                if publication.is_terminal or any(key in frame for key in ("recovered_from", "disclosures", "execution_progress")):
                    raise StartFailure(reply, warm=reuse)
                try:
                    start = _effective_start(self.options, seed, frame.get("run_start"))
                except EngineError as error:
                    raise StartFailure(reply, warm=reuse, detail=str(error)) from error
            except (PublicationError, TypedPublicationError) as error:
                await self.retire()
                raise StartFailure(reply, warm=reuse, detail=str(error)) from error
            except EngineError:
                await self.retire()
                raise
            self._confirmed_run = True
            if reuse:
                self._reuse_count += 1
            return StartedRun(
                start.seed, start.character, start.ascension, start.act_pool, publication, reply.trace, reuse,
                rng_mode=start.rng_mode, rng_implementation=start.rng_implementation,
            )

    async def start_recipe_run(
        self, seed: str, *, reuse: bool = False, native_archive: Path | None = None, target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async with self._lock:
            reply = await self._start_reply(seed, reuse, native_archive, target=target)
            try:
                body = reply.body
                if not isinstance(body, RecipeWireReply) or body.response_type != "decision":
                    raise StartFailure(reply, warm=reuse)
                successor = body.successors[0]
                if (successor.run_start is None or successor.victory is not None
                        or successor.execution_progress is not None or successor.entity_continuity is not None):
                    raise StartFailure(reply, warm=reuse)
                native = successor.run_start
                effective = _effective_start(self.options, seed, {
                    "seed": native.seed, "character": native.character,
                    "ascension": native.ascension if native.has_field("ascension") else None,
                    "act_pool": native.act_pool, "rng_mode": native.rng_mode,
                    "rng_implementation": native.rng_implementation,
                }, target=target)
            except EngineError:
                await self.retire()
                raise
            self._confirmed_run = True
            if reuse:
                self._reuse_count += 1
            return StartedRecipeRun(reply.body, reply.payload, reply.trace, effective, reuse)

    async def _start_reply(
        self, seed: str, reuse: bool, native_archive: Path | None, *, target: RunTarget | None = None,
    ) -> EngineReply:
        if reuse and not self.can_reuse:
            raise EngineError("reuse requires a confirmed previous run boundary")
        if not reuse and self._started_once:
            raise EngineError("an engine that has run a slot needs an explicit reuse start")
        command = self.options.start_command(seed, reuse=reuse, target=target)
        if native_archive is not None:
            command["native_public_archive"] = str(native_archive.absolute())
        await self._load_identity()
        self._confirmed_run = False
        self._started_once = True
        self._public_archive_active = native_archive is not None
        try:
            return await self._send(command)
        except EngineError:
            await self.retire()
            raise

    async def close(self) -> JSONObject:
        return await self.transport.close()

    async def retire(self) -> JSONObject:
        self._confirmed_run = False
        return await self.transport.retire()


class EnginePool:
    """Bound the lifetime of engines, including startup and retirement."""

    def __init__(
        self, options: EngineOptions, capacity: int, *, runtime: EngineRuntime | None = None,
        max_reuses: int | None = DEFAULT_MAX_REUSES,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("engine pool capacity must be a positive integer")
        if max_reuses is not None and (type(max_reuses) is not int or max_reuses < 0):
            raise ValueError("engine pool max_reuses must be a nonnegative integer or None")
        self.options = options
        self._runtime = runtime
        self._max_reuses = max_reuses
        self._configure = asyncio.Lock()
        self._slots = asyncio.BoundedSemaphore(capacity)
        self._idle: list[EngineSession] = []
        self._leased: set[EngineLease] = set()
        self._closed = False
        self._occupied = 0
        self._drained = asyncio.Event()
        self._drained.set()
        self._close_task: asyncio.Task[None] | None = None

    async def acquire(self) -> EngineLease:
        if self._closed:
            raise EngineError("engine pool is closed")
        await self._slots.acquire()
        self._occupied += 1
        self._drained.clear()
        session: EngineSession | None = None
        try:
            if self._closed:
                raise EngineError("engine pool is closed")
            while self._idle:
                candidate = self._idle.pop()
                if candidate.can_reuse or candidate.is_primed:
                    session = candidate
                    break
                await candidate.retire()
            if session is None:
                session = await self._launch()
            if self._closed:
                raise EngineError("engine pool closed during launch")
            lease = EngineLease(self, session)
            self._leased.add(lease)
            return lease
        except (EngineError, OSError, ValueError, asyncio.CancelledError):
            try:
                if session is not None:
                    await session.retire()
            finally:
                self._free_slot()
            raise

    async def _launch(self) -> EngineSession:
        async with self._configure:
            if self._runtime is None:
                self._runtime = await asyncio.to_thread(EngineRuntime.resolve, self.options)
            runtime = self._runtime
        return await EngineSession.launch(self.options, runtime=runtime)

    def _free_slot(self) -> None:
        self._occupied -= 1
        self._slots.release()
        if self._occupied == 0:
            self._drained.set()

    async def _release(self, lease: EngineLease, *, reuse: bool) -> None:
        if lease not in self._leased:
            return
        self._leased.remove(lease)
        try:
            session = lease._session
            within_reuse_limit = self._max_reuses is None or session.reuse_count < self._max_reuses
            if not self._closed and reuse and (
                (session.can_reuse and within_reuse_limit) or session.is_primed
            ):
                self._idle.append(session)
            else:
                await session.close()
        finally:
            self._free_slot()

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        idle, self._idle = self._idle, []
        async with asyncio.TaskGroup() as tasks:
            for session in idle:
                tasks.create_task(session.close())
            for lease in tuple(self._leased):
                tasks.create_task(lease._retire())
        await self._drained.wait()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()


class EngineLease:
    """A single owner of a checked-out worker, scoped to one original slot."""

    def __init__(self, pool: EnginePool, session: EngineSession) -> None:
        self._pool = pool
        self._session = session
        self._release_task: asyncio.Task[None] | None = None
        self._start_attempted = False
        self._replace_lock = asyncio.Lock()
        self.warm_start_failure: StartFailure | None = None

    @property
    def session(self) -> EngineSession:
        if self._release_task is not None:
            raise EngineError("engine lease was released")
        return self._session

    async def start_run(self, seed: str, *, native_archive: Path | None = None) -> StartedRun:
        async def start(session: EngineSession) -> StartedRun:
            return await session.start_run(seed, reuse=session.can_reuse, native_archive=native_archive)
        return await self._start(start)

    async def start_recipe_run(
        self, seed: str, vocabulary: RecipeVocabulary, *, native_archive: Path | None = None, critic_inputs: bool = False,
        target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async def start(session: EngineSession) -> StartedRecipeRun:
            await session.install_recipe_vocabulary(vocabulary.message, critic_inputs=critic_inputs)
            return await session.start_recipe_run(seed, reuse=session.can_reuse, native_archive=native_archive, target=target)
        return await self._start(start)

    async def _start[T](self, start: Callable[[EngineSession], Awaitable[T]]) -> T:
        session = self.session
        if self._start_attempted:
            raise EngineError("engine lease already attempted its original slot")
        self._start_attempted = True
        try:
            return await start(session)
        except StartFailure as failure:
            if not failure.may_retry_cold:
                raise
            self.warm_start_failure = failure
            async with self._replace_lock:
                _ = self.session
                if self._pool._closed:
                    raise EngineError("engine pool closed before the cold fallback")
                self._session = await self._pool._launch()
            return await start(self.session)

    async def release(self, *, reuse: bool = False) -> None:
        if self._release_task is None:
            self._release_task = asyncio.create_task(self._release(reuse=reuse))
        await asyncio.shield(self._release_task)

    async def _release(self, *, reuse: bool) -> None:
        async with self._replace_lock:
            await self._pool._release(self, reuse=reuse)

    async def _retire(self) -> None:
        async with self._replace_lock:
            if self._release_task is None:
                await self._session.retire()
        await self.release()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.release()
