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

from autospire.game.actions import ActionSpace
from autospire.game.wire import ProtocolError, decision_response


class EngineError(RuntimeError):
    pass


class EngineClient:
    def __init__(
        self,
        engine: Path,
        *,
        timeout: float = 30,
        allow_debug: bool = False,
        allow_replay_checkpoints: bool = False,
    ) -> None:
        self.timeout = timeout
        self.allow_debug = allow_debug
        self.allow_replay_checkpoints = allow_replay_checkpoints
        self._run_started = False
        self._replay_checkpoints_started = False
        self.current: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._messages: queue.Queue[str | None] = queue.Queue()
        self.stderr: deque[str] = deque(maxlen=100)
        engine = engine.resolve()
        self._process = subprocess.Popen(
            [
                os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                str(engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"),
            ],
            cwd=engine,
            env=dict(os.environ, DOTNET_ROLL_FORWARD="LatestPatch"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._process.stdout is not None and self._process.stderr is not None
        self._threads = [
            threading.Thread(target=self._drain, args=(self._process.stdout, False), daemon=True),
            threading.Thread(target=self._drain, args=(self._process.stderr, True), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        try:
            if self._receive().get("type") != "ready":
                raise EngineError("missing ready handshake")
        except BaseException:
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
            if response.get("type") == "error":
                raise EngineError(str(response.get("message")))
            return decision_response(response)

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            operation = command.get("cmd")
            checkpoint_start = False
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
            if operation == "restore_replay_checkpoint":
                if not self.allow_replay_checkpoints or not self._replay_checkpoints_started:
                    raise ProtocolError("replay checkpoints are not enabled")
                if set(command) != {"cmd", "checkpoint_id", "expected_epoch"}:
                    raise ProtocolError("unsupported replay checkpoint restore arguments")
                if not isinstance(command["checkpoint_id"], str) or not command["checkpoint_id"]:
                    raise ProtocolError("checkpoint_id must be a nonempty string")
                epoch = command["expected_epoch"]
                if type(epoch) is not int or not 1 <= epoch <= 2**31 - 1:
                    raise ProtocolError("expected_epoch must be a positive native integer")
            if (
                operation
                not in {"start_run", "action", "get_map", "quit", "restore_replay_checkpoint"}
                and not self.allow_debug
            ):
                raise ProtocolError("debug command is not a policy operation")
            if command.get("cmd") == "action":
                if self.current is None:
                    raise ProtocolError("no current decision")
                legal = ActionSpace.from_response(self.current)
                legal.validate_command(command)
            previous = self.current
            self.current = None
            assert self._process.stdin is not None
            try:
                self._process.stdin.write(json.dumps(command) + "\n")
                self._process.stdin.flush()
                response = self._receive()
                if operation == "start_run":
                    self._run_started = True
                    self._replay_checkpoints_started = checkpoint_start
                self.current = (
                    previous if command.get("cmd") in {"get_map", "autospire_catalog"} else response
                )
                return response
            except BaseException:
                self.close()
                raise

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

    def submit(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]:
        with self._lock:
            if self.current is None:
                raise ProtocolError("no current decision")
            space = ActionSpace.from_response(self.current)
            return self.request(space.command(prefix, revision=revision))

    def close(self) -> None:
        self.current = None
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
