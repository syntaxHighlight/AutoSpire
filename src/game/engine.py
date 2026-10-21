"""Bounded JSON transport with serialized, revision-checked action submission."""

import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, TextIO

from game import diagnostics
from game.actions import ActionSpace
from game.replay_wire import VERSION as REPLAY_WIRE_VERSION
from game.replay_wire import ReplayWireDecoder
from game.wire import ProtocolError, decision_response


class EngineError(RuntimeError):
    response: dict[str, Any] | None = None


class ActionRejected(EngineError):
    """The native handler explicitly refused a command; transport succeeded."""


RUN_REUSE_VERSION = 1
RUN_REUSE_START_FIELDS = frozenset({
    "cmd", "character", "ascension", "seed", "lang", "first_act", "unlock_profile",
    "reuse_completed_run",
})


class EngineClient:
    # Process-local telemetry only; never used to decide execution or reuse.
    process_launches = 0
    _launch_lock = threading.Lock()

    def __init__(
        self,
        engine: Path,
        *,
        timeout: float = 30,
        allow_debug: bool = False,
        allow_replay_checkpoints: bool = False,
        allow_replay_reconstruction: bool = False,
        allow_run_reuse: bool = False,
        allow_replay_session_reuse: bool = False,
        replay_wire_profile: str = "full",
    ) -> None:
        if type(allow_run_reuse) is not bool:
            raise ValueError("allow_run_reuse must be a boolean")
        if allow_run_reuse and (allow_replay_checkpoints or allow_replay_reconstruction):
            raise ValueError("run reuse cannot share a replay checkpoint client")
        if replay_wire_profile not in {"full", "compact_v1"}:
            raise ValueError("unsupported replay wire profile")
        if replay_wire_profile != "full" and not allow_replay_checkpoints:
            raise ValueError("compact replay wire requires a checkpoint client")
        self.last_search_restore: dict[str, Any] | None = None
        self._replay_wire: ReplayWireDecoder | None = None
        self.timeout = timeout
        self.allow_debug = allow_debug
        self.allow_replay_checkpoints = allow_replay_checkpoints
        self.allow_replay_reconstruction = allow_replay_reconstruction
        self.allow_run_reuse = allow_run_reuse
        if type(allow_replay_session_reuse) is not bool:
            raise ValueError("allow_replay_session_reuse must be a boolean")
        if allow_replay_session_reuse and (not allow_replay_checkpoints or allow_run_reuse):
            raise ValueError("replay session reuse requires an exclusive checkpoint client")
        self.allow_replay_session_reuse = allow_replay_session_reuse
        self._replay_session_id: str | None = None
        self._run_started = False
        self._replay_checkpoints_started = False
        self._replay_reconstruction_started = False
        self.current: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._messages: queue.Queue[str | None] = queue.Queue()
        self.stderr: deque[str] = deque(maxlen=100)
        engine = engine.resolve()
        diagnostics.emit("engine_launch", engine=str(engine), timeout=timeout)
        environment = dict(os.environ, DOTNET_ROLL_FORWARD="LatestPatch",
                           STS2_LIB=str(engine / "lib"))
        environment.pop("STS2_GAME_DIR", None)
        self._process = subprocess.Popen(
            [
                os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                str(engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"),
            ],
            cwd=engine,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        with EngineClient._launch_lock:
            EngineClient.process_launches += 1
        assert self._process.stdout is not None and self._process.stderr is not None
        self._threads = [
            threading.Thread(target=self._drain, args=(self._process.stdout, False), daemon=True),
            threading.Thread(target=self._drain, args=(self._process.stderr, True), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        try:
            ready = self._receive()
            if ready.get("type") != "ready":
                raise EngineError("missing ready handshake")
            self._replay_evidence_profiles = ready.get("replay_evidence_profiles", [])
            self._replay_search_checkpoint_version = ready.get("replay_search_checkpoint_version")
            self._automatic_version = ready.get("automatic_advance_version")
            self._replay_execution_version = ready.get("replay_execution_version")
            if allow_replay_session_reuse:
                version = ready.get("replay_session_reuse_version")
                if type(version) is not int or version != 1:
                    raise EngineError("engine does not support replay session reuse version 1")
            if allow_run_reuse:
                version = ready.get("run_reuse_version")
                if type(version) is not int or version != RUN_REUSE_VERSION:
                    raise EngineError("engine does not support run reuse version 1")
            if replay_wire_profile == "compact_v1":
                if (type(ready.get("replay_wire_version")) is not int
                        or ready.get("replay_wire_version") != REPLAY_WIRE_VERSION):
                    raise ProtocolError("engine does not support compact replay wire")
                assert self._process.stdin is not None
                self._process.stdin.write(json.dumps(dict(
                    cmd="configure_replay_wire", version=REPLAY_WIRE_VERSION)) + "\n")
                self._process.stdin.flush()
                configured = self._receive()
                if (type(configured.get("version")) is not int
                        or configured != dict(type="replay_wire_configured", version=REPLAY_WIRE_VERSION)):
                    raise ProtocolError("invalid replay wire negotiation response")
                self._replay_wire = ReplayWireDecoder()
            diagnostics.emit("engine_ready")
        except BaseException as exc:
            diagnostics.failure(exc, stage="engine_handshake", stderr=list(self.stderr))
            self.close()
            raise

    def _drain(self, pipe: TextIO, stderr: bool) -> None:
        for line in pipe:
            if stderr:
                self.stderr.append(line.rstrip())
            else:
                self._messages.put(line)
        if not stderr:
            self._messages.put(None)

    def _receive(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self._messages.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise EngineError("engine response timed out") from None
            if line is None:
                self._threads[1].join(timeout=1)
                raise EngineError("engine closed stdout\n" + "\n".join(self.stderr))
            if not line.startswith("{"):
                continue
            response: dict[str, Any] = json.loads(line)
            decoder = getattr(self, "_replay_wire", None)
            if decoder is not None:
                response = decoder.decode(response)
            if response.get("type") == "error":
                error = (ActionRejected if response.get("replay_rejection") is True
                         and response.get("error_kind") != "fault"
                         and not response.get("stack_trace") else EngineError)
                message = str(response.get("message"))
                if response.get("stack_trace"):
                    message += "\n" + str(response["stack_trace"])
                failure = error(message)
                failure.response = response
                raise failure
            receipt = response.pop("replay_search_restore", None)
            if receipt is not None:
                if not isinstance(receipt, dict):
                    raise ProtocolError("invalid search restore receipt")
                self.last_search_restore = receipt
            return decision_response(response)

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        token = diagnostics.request_started(command)
        try:
            response = self._request(command)
        except BaseException as exc:
            if token is not None:
                diagnostics.request_finished(token, error=exc,
                                             stderr=list(getattr(self, "stderr", ())))
            raise
        diagnostics.request_finished(token, response=response)
        return response

    def _request(self, command: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            operation = command.get("cmd")
            if operation == "end_replay_session":
                if (not self.allow_replay_session_reuse or self._replay_session_id is None
                        or set(command) != {"cmd"}):
                    raise ProtocolError("no exclusive replay session to end")
            if operation == "advance":
                from game.automatic import AUTOMATIC_POLICY_VERSION, MAX_AUTOMATIC_STEPS

                if (type(self._automatic_version) is not int
                        or self._automatic_version != AUTOMATIC_POLICY_VERSION):
                    raise ProtocolError("engine does not support automatic advance version 1")
                if (command.keys() != {"cmd", "version", "revision", "max_steps"}
                        or type(command.get("version")) is not int
                        or command["version"] != AUTOMATIC_POLICY_VERSION
                        or type(command.get("max_steps")) is not int
                        or not 1 <= command["max_steps"] <= MAX_AUTOMATIC_STEPS):
                    raise ProtocolError("invalid automatic advance request")
                if self.current is None:
                    raise ProtocolError("no current decision for automatic advance")
                if command.get("revision") != ActionSpace.from_response(self.current).revision:
                    raise ProtocolError("stale automatic advance revision")
            if "replay_evidence_profile" in command:
                profile = command["replay_evidence_profile"]
                if (operation != "start_run" or not isinstance(profile, str)
                        or profile not in ("full", "core_v1")
                        or command.get("replay_evidence") is not True
                        or not isinstance(self._replay_evidence_profiles, list)
                        or profile not in self._replay_evidence_profiles):
                    raise ProtocolError("unsupported replay evidence profile")
            checkpoint_start = False
            reconstruction_start = False
            if "reuse_completed_run" in command:
                if operation != "start_run" or type(command["reuse_completed_run"]) is not bool:
                    raise ProtocolError("reuse_completed_run must be a boolean startup flag")
                if command["reuse_completed_run"]:
                    if not self.allow_run_reuse:
                        raise ProtocolError("run reuse is not enabled for this client")
                    if (
                        not self._run_started
                        or self.current is None
                        or self.current.get("decision") != "game_over"
                        or type(self.current.get("victory")) is not bool
                    ):
                        raise ProtocolError("run reuse requires a completed game")
                    if self._replay_checkpoints_started or any(
                        key in command for key in (
                            "replay_checkpoints", "replay_reconstruction", "replay_evidence",
                            "replay_reward_checkpoints", "replay_initialization_diagnostics",
                            "diagnostic_locked_epoch_mask", "diagnostic_locked_card_epoch_mask",
                        )
                    ):
                        raise ProtocolError("run reuse cannot include private replay controls")
                    if command.keys() - RUN_REUSE_START_FIELDS:
                        raise ProtocolError("unsupported run reuse startup arguments")
            if "replay_reconstruction" in command:
                if operation != "start_run" or type(command["replay_reconstruction"]) is not bool:
                    raise ProtocolError("replay_reconstruction must be a boolean startup flag")
                reconstruction_start = command["replay_reconstruction"]
                if reconstruction_start and (
                    not self.allow_replay_reconstruction
                    or command.get("replay_checkpoints") is not True
                ):
                    raise ProtocolError("reconstruction requires private checkpoint permission")
            if operation == "start_run":
                if self._replay_checkpoints_started:
                    raise ProtocolError("replay checkpoint session cannot start another run")
                if "replay_checkpoints" in command:
                    if type(command["replay_checkpoints"]) is not bool:
                        raise ProtocolError("replay_checkpoints must be a boolean")
                    checkpoint_start = command["replay_checkpoints"]
                if checkpoint_start and (
                    not self.allow_replay_checkpoints
                    or self._run_started
                    or command.get("replay_evidence") is not True
                ):
                    raise ProtocolError(
                        "replay checkpoints require explicit first-start enablement"
                    )
            if operation == "replay_colorless_options":
                if (not self.allow_replay_checkpoints or not self._replay_checkpoints_started
                        or set(command) != {"cmd", "potion_index"}
                        or type(command["potion_index"]) is not int or command["potion_index"] < 0):
                    raise ProtocolError("colorless preview requires a private replay session")
            if operation == "replay_crystal_rewards":
                if (not (self.allow_replay_checkpoints and self._replay_checkpoints_started
                         or self.allow_debug and self.current and self.current.get("replay_evidence"))
                        or set(command) != {"cmd", "orders"}):
                    raise ProtocolError("crystal preview requires a private replay session")
            if operation in {"capture_search_checkpoint", "import_search_checkpoint"}:
                required = {"cmd", "source_sha256", "prefix_sha256", "execution_identity"}
                if operation == "import_search_checkpoint":
                    required.add("payload")
                if set(command) != required:
                    raise ProtocolError("unsupported search checkpoint arguments")
                self._search_identity(command["source_sha256"], command["prefix_sha256"],
                                      command["execution_identity"])
                if self._replay_search_checkpoint_version != 1:
                    raise ProtocolError("search checkpoint capability unavailable")
                if operation == "import_search_checkpoint" and (
                        not isinstance(command["payload"], str) or not command["payload"]):
                    raise ProtocolError("invalid search checkpoint payload")
            if operation == "import_reconstruction_reload":
                if not self.allow_replay_reconstruction or not self._replay_reconstruction_started:
                    raise ProtocolError("reconstruction checkpoints are not enabled")
                if (set(command) != {"cmd", "payload"} or not isinstance(command['payload'], str)
                        or not command['payload']):
                    raise ProtocolError("unsupported reconstruction import arguments")
            if operation in {"restore_replay_checkpoint", "restore_reconstruction_checkpoint",
                             "reload_reconstruction_checkpoint"}:
                if not self.allow_replay_checkpoints or not self._replay_checkpoints_started:
                    raise ProtocolError("replay checkpoints are not enabled")
                if operation in {"restore_reconstruction_checkpoint", "reload_reconstruction_checkpoint"}:
                    if not self.allow_replay_reconstruction or not self._replay_reconstruction_started:
                        raise ProtocolError("reconstruction checkpoints are not enabled")
                elif self._replay_reconstruction_started:
                    raise ProtocolError("reconstruction cannot use the recovery restore channel")
                if set(command) != {"cmd", "checkpoint_id", "expected_epoch"}:
                    raise ProtocolError("unsupported replay checkpoint restore arguments")
                if not isinstance(command["checkpoint_id"], str) or not command["checkpoint_id"]:
                    raise ProtocolError("checkpoint_id must be a nonempty string")
                epoch = command["expected_epoch"]
                if type(epoch) is not int or not 1 <= epoch <= 2**31 - 1:
                    raise ProtocolError("expected_epoch must be a positive native integer")
            if (
                operation
                not in {"start_run", "action", "replay_action", "advance", "get_map", "quit", "restore_replay_checkpoint",
                        "restore_reconstruction_checkpoint", "reload_reconstruction_checkpoint",
                        "import_reconstruction_reload", "end_replay_session", "replay_crystal_rewards", "replay_colorless_options",
                        "capture_search_checkpoint", "import_search_checkpoint"}
                and not self.allow_debug
            ):
                raise ProtocolError("debug command is not a policy operation")
            if operation == "replay_action":
                if self._replay_execution_version != 1:
                    raise ProtocolError("unsupported native replay execution version")
                if not self._replay_checkpoints_started:
                    raise ProtocolError("replay action requires a replay session")
                if command.keys() != {"cmd", "action", "args"}:
                    raise ProtocolError("invalid replay action arguments")
            if command.get("cmd") == "action":
                if self.current is None:
                    raise ProtocolError("no current decision")
                legal = ActionSpace.from_response(self.current)
                legal.validate_command(command)
            previous = self.current
            self.current = None
            if operation in {"start_run", "end_replay_session"}:
                self.last_search_restore = None
            assert self._process.stdin is not None
            try:
                decoder = getattr(self, "_replay_wire", None)
                if decoder is not None:
                    decoder.prepare(command)
                wire_command = command
                if self.allow_replay_session_reuse:
                    if operation == "start_run":
                        if not checkpoint_start:
                            raise ProtocolError("replay session reuse requires a checkpoint start")
                        wire_command = dict(cmd="begin_replay_session", version=1, start=command)
                    else:
                        wire_command = dict(cmd="replay_session", session_id=self._replay_session_id,
                                            command=command)
                self._process.stdin.write(json.dumps(wire_command) + "\n")
                self._process.stdin.flush()
                response = self._receive()
                if self.allow_replay_session_reuse:
                    identity = response.get("replay_session_id")
                    if (not isinstance(identity, str) or not identity
                            or (operation != "start_run" and identity != self._replay_session_id)):
                        raise ProtocolError("replay session response identity mismatch")
                    self._replay_session_id = identity
                    if operation == "end_replay_session":
                        if response.get("type") != "replay_session_ended" or response.get("reusable") is not True:
                            raise ProtocolError("replay session did not end cleanly")
                        self._replay_session_id = None
                        self._run_started = False
                        self._replay_checkpoints_started = False
                        self._replay_reconstruction_started = False
                if operation == "start_run":
                    self._run_started = True
                    self._replay_checkpoints_started = checkpoint_start
                    self._replay_reconstruction_started = reconstruction_start
                self.current = (
                    previous if command.get("cmd") in {"get_map", "autospire_catalog", "replay_crystal_rewards", "replay_colorless_options", "capture_search_checkpoint"}
                    or response.get('type') == 'reconstruction_transfer' else response
                )
                return response
            except BaseException:
                self.close()
                raise

    def end_replay_session(self) -> dict[str, Any]:
        """End the private session; native ownership checks alone authorize reuse."""
        return self.request({"cmd": "end_replay_session"})

    @property
    def pid(self) -> int:
        return self._process.pid

    def capture_search_checkpoint(self, *, source_sha256: str, prefix_sha256: str,
                                  execution_identity: str) -> dict[str, Any]:
        identity = self._search_identity(source_sha256, prefix_sha256, execution_identity)
        if getattr(self, "_replay_search_checkpoint_version", None) != 1:
            return dict(type="search_checkpoint", supported=False, reason="capability_unavailable")
        return self.request(dict(cmd="capture_search_checkpoint", **identity))

    def import_search_checkpoint(self, payload: str, *, source_sha256: str,
                                 prefix_sha256: str, execution_identity: str) -> dict[str, Any]:
        identity = self._search_identity(source_sha256, prefix_sha256, execution_identity)
        if getattr(self, "_replay_search_checkpoint_version", None) != 1:
            raise ProtocolError("search checkpoint capability unavailable")
        if not isinstance(payload, str) or not payload:
            raise ProtocolError("invalid search checkpoint payload")
        self.last_search_restore = None
        return self.request(dict(cmd="import_search_checkpoint", payload=payload, **identity))

    def _search_identity(self, source: str, prefix: str, execution: str) -> dict[str, str]:
        if not self.allow_replay_reconstruction or not self._replay_reconstruction_started:
            raise ProtocolError("search checkpoint requires private reconstruction")
        if any(not isinstance(value, str) or not value.strip() or len(value) > 256
               for value in (source, prefix, execution)):
            raise ProtocolError("search identity must be nonempty")
        return dict(source_sha256=source, prefix_sha256=prefix, execution_identity=execution)

    def restore_replay_checkpoint(
        self, checkpoint_id: str, *, expected_epoch: int
    ) -> dict[str, Any]:
        """Restore an engine-owned checkpoint through the private replay control channel."""
        return self.request(
            {
                "cmd": "restore_replay_checkpoint",
                "checkpoint_id": checkpoint_id,
                "expected_epoch": expected_epoch,
            }
        )

    def restore_reconstruction_checkpoint(
        self, checkpoint_id: str, *, expected_epoch: int
    ) -> dict[str, Any]:
        """Reuse an engine-owned room entry within one ordinary reconstruction."""
        return self.request(
            {
                "cmd": "restore_reconstruction_checkpoint",
                "checkpoint_id": checkpoint_id,
                "expected_epoch": expected_epoch,
            }
        )

    def reload_reconstruction_checkpoint(
        self, checkpoint_id: str, *, expected_epoch: int
    ) -> dict[str, Any]:
        """Load an idle session, or return its opaque native handoff for a fresh process."""
        return self.request(dict(cmd='reload_reconstruction_checkpoint',
                                 checkpoint_id=checkpoint_id, expected_epoch=expected_epoch))

    def import_reconstruction_reload(self, payload: str) -> dict[str, Any]:
        """Consume a native handoff after private initialization in a fresh process."""
        return self.request(dict(cmd='import_reconstruction_reload', payload=payload))

    def submit(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]:
        with self._lock:
            if self.current is None:
                raise ProtocolError("no current decision")
            space = ActionSpace.from_response(self.current)
            return self.request(space.command(prefix, revision=revision))

    def close(self) -> None:
        self.current = None
        self.last_search_restore = None
        if self._process.stdin and not self._process.stdin.closed:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=3)
        for thread in self._threads:
            thread.join(timeout=1)
        for pipe in (self._process.stdout, self._process.stderr):
            if pipe:
                pipe.close()

    def __enter__(self) -> "EngineClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
