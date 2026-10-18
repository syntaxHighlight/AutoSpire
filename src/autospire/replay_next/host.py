"""Exclusive, bounded native process ownership across independent replay attempts."""

import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autospire.game.engine import EngineClient, EngineError
from autospire.game.wire import BudgetExceeded, ProtocolError


class ReplayEngineHost:
    def __init__(self, engine: Path, *, reuse: bool = False, timeout: float = 30,
                 max_sessions: int = 64, replay_wire_profile: str = "full") -> None:
        if type(reuse) is not bool or type(max_sessions) is not int or max_sessions < 1:
            raise ValueError("invalid replay host configuration")
        self.engine, self.reuse, self.timeout = engine, reuse, timeout
        if replay_wire_profile not in {"full", "compact_v1"}:
            raise ValueError("invalid replay wire profile")
        self.replay_wire_profile = replay_wire_profile
        self.max_sessions = max_sessions
        self._client: EngineClient | None = None
        self._active: ReplaySession | None = None
        self._completed = 0
        self._closed = False
        self.launches = 0
        self.hits = 0
        self.retirements = 0
        self.events: deque[dict[str, Any]] = deque(maxlen=256)

    def session(self, start: dict[str, Any], deadline: float | None = None,
                *, fresh: bool = False) -> "ReplaySession":
        if self._closed or self._active is not None:
            raise ProtocolError("replay host requires exclusive session ownership")
        if fresh and self._client is not None:
            raise ProtocolError("fresh reconstruction requires a retired process")
        remaining = self.timeout if deadline is None else min(self.timeout, deadline-time.monotonic())
        if remaining <= 0:
            raise BudgetExceeded("budget_exhausted: replay session deadline expired")
        launched = self._client is None
        started = time.monotonic()
        if self._client is None:
            self._client = EngineClient(self.engine, timeout=remaining, allow_replay_checkpoints=True,
                                        allow_replay_reconstruction=True,
                                        allow_replay_session_reuse=self.reuse and not fresh,
                                        replay_wire_profile=self.replay_wire_profile)
            self.launches += 1
            self._completed = 0
        client = self._client
        self.events.append(dict(event="launch" if launched else "reuse", pid=client.pid,
                                seconds=time.monotonic()-started))
        session = ReplaySession(self, client, deadline, reusable=self.reuse and not fresh)
        self._active = session
        started = time.monotonic()
        try:
            session.request(start)
        except BaseException:
            session.close()
            raise
        if not launched:
            self.hits += 1
        self.events.append(dict(event="start", pid=client.pid, cold=launched,
                                seconds=time.monotonic()-started))
        return session

    def _release(self, session: "ReplaySession") -> None:
        if self._active is not session:
            return
        client = session._client
        reason = (("reconstruction_fresh" if self.reuse else "fresh") if not session.reusable
                  else (session.retire_reason or "session_fault"))
        reusable = False
        memory: dict[str, Any] = {}
        started = time.monotonic()
        try:
            if session.reusable and not session.failed:
                response = client.end_replay_session()
                reason = response["reason"]
                reusable = True
                memory = {key: response.get(key) for key in ("managed_bytes", "working_set_bytes")}
        except (EngineError, ProtocolError, OSError, ValueError) as exc:
            reason = str(exc).splitlines()[0]
        finally:
            self._active = None
            self._completed += 1
            if self._completed >= self.max_sessions:
                reusable, reason = False, "session_limit"
            if not reusable:
                client.close()
                self._client = None
                self.retirements += 1
            self.events.append(dict(event="end", pid=client.pid, reusable=reusable, reason=reason,
                                    seconds=time.monotonic()-started, **memory))

    def close(self) -> None:
        self._closed = True
        if self._active is not None:
            self._active.failed = True
            self._active.close()
        if self._client is not None:
            self._client.close()
            self._client = None

    def retire_for_probe(self) -> None:
        """Keep the lane within one native process while a separate probe runs."""
        self.retire_idle('initialization_probe')

    def retire_idle(self, reason: str) -> None:
        """Release a reusable process before running a separate native lifetime."""
        if self._active is not None:
            raise ProtocolError('cannot probe while a replay session is active')
        if self._client is not None:
            pid = self._client.pid
            self._client.close()
            self._client = None
            self.retirements += 1
            self.events.append(dict(event='retire', pid=pid, reason=reason))

    def __enter__(self) -> "ReplayEngineHost":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ReplaySession:
    def __init__(self, host: ReplayEngineHost, client: EngineClient, deadline: float | None,
                 *, reusable: bool) -> None:
        self.reusable = reusable
        self._host, self._client, self._deadline = host, client, deadline
        self.failed = False
        self.retire_reason: str | None = None
        self._released = False
        self._current: dict[str, Any] | None = None

    @property
    def current(self) -> dict[str, Any] | None:
        return self._current

    @property
    def pid(self) -> int:
        return self._client.pid

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        return self._call(lambda client: client.request(command))

    def _call(self, operation: Callable[[EngineClient], dict[str, Any]]) -> dict[str, Any]:
        if self._released or self._host._active is not self:
            raise ProtocolError("replay session has been released")
        if self.failed:
            raise ProtocolError("failed replay session cannot continue")
        try:
            remaining = self._host.timeout
            if self._deadline is not None:
                remaining = min(remaining, self._deadline-time.monotonic())
            if remaining <= 0:
                raise BudgetExceeded("budget_exhausted: replay session deadline expired")
            self._client.timeout = remaining
            response = operation(self._client)
            self._current = self._client.current
            return response
        except BaseException:
            self.failed = True
            raise

    @property
    def last_search_restore(self) -> dict[str, Any] | None:
        return self._client.last_search_restore

    def capture_search_checkpoint(self, *, source_sha256: str, prefix_sha256: str,
                                  execution_identity: str) -> dict[str, Any]:
        return self._call(lambda client: client.capture_search_checkpoint(
            source_sha256=source_sha256, prefix_sha256=prefix_sha256,
            execution_identity=execution_identity))

    def import_search_checkpoint(self, payload: str, *, source_sha256: str,
                                 prefix_sha256: str, execution_identity: str) -> dict[str, Any]:
        return self._call(lambda client: client.import_search_checkpoint(
            payload, source_sha256=source_sha256, prefix_sha256=prefix_sha256,
            execution_identity=execution_identity))

    def restore_replay_checkpoint(self, checkpoint_id: str, *, expected_epoch: int) -> dict[str, Any]:
        return self.request(dict(cmd="restore_replay_checkpoint", checkpoint_id=checkpoint_id,
                                 expected_epoch=expected_epoch))

    def reload_reconstruction_checkpoint(self, checkpoint_id: str, *, expected_epoch: int) -> dict[str, Any]:
        return self.request(dict(cmd="reload_reconstruction_checkpoint", checkpoint_id=checkpoint_id,
                                 expected_epoch=expected_epoch))

    def import_reconstruction_reload(self, payload: str) -> dict[str, Any]:
        return self.request(dict(cmd="import_reconstruction_reload", payload=payload))

    def close(self) -> None:
        if not self._released:
            self._released = True
            self._host._release(self)

    def __enter__(self) -> "ReplaySession":
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is not None:
            self.failed = True
        self.close()
