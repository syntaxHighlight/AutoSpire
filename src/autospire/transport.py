"""The engine's exclusive varint32-delimited Protobuf channel."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from os import process_cpu_count
from pathlib import Path
from signal import Signals
from threading import Lock
from time import monotonic
from types import TracebackType
from typing import Self, cast
from weakref import WeakValueDictionary

from protobuf import Oneof
from protobuf.wkt import ListValue, NullValue, Struct, Value

from .json_types import JSONObject, JSONValue
from .model_columns import ModelColumns
from .typed_publication import (
    MapLayouts,
    ReplyBody,
    TypedPublicationError,
    decode_public_reply,
    diagnostic_reply,
    reply_type,
)

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
_DIAGNOSTIC_LINE_BYTES = 64 * 1024
_TIMING_PREFIX = b"[AUTOSPIRE_TIMING] "
_DECODE_WORKERS = min(2, process_cpu_count() or 1)
_decode_limits: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.BoundedSemaphore] = WeakValueDictionary()
_decode_limits_lock = Lock()


class EngineError(RuntimeError):
    """The native channel cannot make the requested transition."""


class EngineTransportError(EngineError):
    def __init__(self, detail: str, *, command: str, sequence: int) -> None:
        super().__init__(detail)
        self.command = command
        self.sequence = sequence
        # A command can have run even when its response never arrived.
        self.outcome_unknown = sequence != 0


class _WireError(ValueError):
    pass


def _write_value(value: JSONValue) -> Value:
    if value is None:
        return Value(kind=Oneof(field="null_value", value=NullValue.NULL_VALUE))
    if isinstance(value, bool):
        return Value(kind=Oneof(field="bool_value", value=value))
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError("engine command requires finite binary64 numbers") from error
        if not isfinite(number) or number != value:
            raise ValueError("engine command requires exactly representable finite binary64 numbers")
        return Value(kind=Oneof(field="number_value", value=number))
    if isinstance(value, str):
        return Value(kind=Oneof(field="string_value", value=value))
    if isinstance(value, list):
        return Value(kind=Oneof(
            field="list_value", value=ListValue(values=[_write_value(item) for item in value])
        ))
    if isinstance(value, dict):
        return Value(kind=Oneof(field="struct_value", value=_write_struct(value)))
    raise ValueError("engine command contains a value outside the JSON domain")


def _write_struct(values: Mapping[str, JSONValue]) -> Struct:
    return Struct(fields={key: _write_value(value) for key, value in values.items()})


def _read_value(value: Value) -> JSONValue:
    kind = value.kind
    if kind is None:
        raise _WireError("engine reply contains an invalid Protobuf Value")
    match kind.field:
        case "null_value" if kind.value == NullValue.NULL_VALUE:
            return None
        case "number_value" if isfinite(kind.value):
            return kind.value
        case "bool_value" | "string_value":
            return kind.value
        case "list_value":
            return [_read_value(item) for item in kind.value.values]
        case "struct_value":
            return _read_struct(kind.value)
        case _:
            raise _WireError("engine reply contains an invalid Protobuf Value")


def _read_struct(message: Struct) -> JSONObject:
    return {key: _read_value(value) for key, value in message.fields.items()}


def encode_frame(fields: Mapping[str, JSONValue]) -> bytes:
    """Encode exactly one length-prefixed Struct frame."""
    payload = _write_struct(fields).to_binary()
    length = len(payload)
    if length > MAX_PAYLOAD_BYTES:
        raise ValueError("engine Protobuf frame exceeds 64 MiB")
    prefix = bytearray()
    while length >= 0x80:
        prefix.append((length & 0x7f) | 0x80)
        length >>= 7
    prefix.append(length)
    return bytes(prefix) + payload


def decode_payload(payload: bytes) -> JSONObject:
    """Decode a Struct payload without a frame prefix."""
    try:
        message = Struct.from_binary(payload)
    except ValueError as error:
        raise _WireError(f"invalid engine Protobuf payload: {error}") from error
    return _read_struct(message)


async def _read_frame(reader: asyncio.StreamReader, first: int) -> tuple[bytes, int]:
    size, shift, byte = 0, 0, first
    while True:
        if shift == 28 and byte > 0x0f:
            raise _WireError("invalid engine Protobuf frame length")
        size |= (byte & 0x7f) << shift
        if size > MAX_PAYLOAD_BYTES:
            raise _WireError("engine Protobuf frame exceeds 64 MiB")
        if byte < 0x80:
            return await reader.readexactly(size), size + shift // 7 + 1
        shift += 7
        byte = (await reader.readexactly(1))[0]


def _decode_limit() -> asyncio.BoundedSemaphore:
    loop = asyncio.get_running_loop()
    with _decode_limits_lock:
        limit = _decode_limits.get(loop)
        if limit is None:
            limit = asyncio.BoundedSemaphore(_DECODE_WORKERS)
            _decode_limits[loop] = limit
        return limit


@dataclass(frozen=True, slots=True)
class CommandTrace:
    command: str
    sequence: int
    response_type: str
    response_bytes: int
    round_trip_ms: float
    response_decode_ms: float
    request_encode_ms: float
    native: JSONObject | None
    response_decode_queue_ms: float = 0.0

    def to_json(self) -> JSONObject:
        fields: JSONObject = {
            "command": self.command,
            "sequence": self.sequence,
            "response_type": self.response_type,
            "response_bytes": self.response_bytes,
            "round_trip_ms": self.round_trip_ms,
            "response_decode_ms": self.response_decode_ms,
            "response_decode_queue_ms": self.response_decode_queue_ms,
            "request_encode_ms": self.request_encode_ms,
        }
        if self.native is not None:
            fields["native"] = self.native
        return fields


@dataclass(frozen=True, slots=True)
class EngineReply:
    body: ReplyBody
    payload: bytes
    trace: CommandTrace

    @property
    def frame(self) -> JSONObject:
        return diagnostic_reply(self.body)


@dataclass(frozen=True, slots=True)
class _DecodedReply:
    body: ReplyBody
    payload: bytes
    response_type: str
    wire_size: int
    received: float
    decode_ms: float
    queue_ms: float


@dataclass(slots=True)
class _PendingReply:
    command: str
    sequence: int
    response: asyncio.Future[_DecodedReply]
    decode: asyncio.Task[None] | None = None


class EngineTransport:
    """A subprocess with one outstanding exchange and independent diagnostics."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        timeout: float,
        launched_at: float,
        public_decisions: bool,
    ) -> None:
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        self._process = process
        self._input = process.stdin
        self._output = process.stdout
        self._diagnostics = process.stderr
        self._timeout = timeout
        self._public_decisions = public_decisions
        self._public_maps = MapLayouts()
        self.model_columns = ModelColumns()
        self._decode_slots = _decode_limit()
        self._lock = asyncio.Lock()
        self._sequence = 0
        self._last_timing_sequence = 0
        self._timings: dict[int, JSONObject] = {}
        self._tail: deque[str] = deque(maxlen=12)
        self._pending: _PendingReply | None = self._make_pending("ready", 0)
        self._failure: EngineTransportError | None = None
        self._closing = False
        self._stop_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[JSONObject] | None = None
        self._launched_at = launched_at
        self._ready: JSONObject = {}
        self.ready_ms: float | None = None
        self._reader = asyncio.create_task(self._consume_stdout())
        self._logger = asyncio.create_task(self._consume_stderr())

    @classmethod
    async def launch(
        cls,
        executable: str | Path,
        arguments: Sequence[str] = (),
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 30,
        public_decisions: bool = False,
    ) -> Self:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("engine timeout must be positive and finite")
        launched_at = monotonic()
        startup = asyncio.create_task(asyncio.create_subprocess_exec(
            str(executable), *arguments, cwd=cwd, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        ))
        try:
            process = await asyncio.shield(startup)
        except asyncio.CancelledError:
            try:
                process = await startup
            except OSError:
                pass
            else:
                transport = cls(process, timeout=timeout, launched_at=launched_at, public_decisions=public_decisions)
                assert transport._pending is not None
                transport._pending.response.cancel()
                await transport.retire()
            raise
        transport = cls(process, timeout=timeout, launched_at=launched_at, public_decisions=public_decisions)
        try:
            await transport._receive_ready()
        except (EngineTransportError, asyncio.CancelledError):
            await transport.retire()
            raise
        return transport

    @property
    def ready(self) -> JSONObject:
        return dict(self._ready)

    @property
    def sequence(self) -> int:
        return self._sequence

    @property
    def is_running(self) -> bool:
        return (
            not self._closing
            and self._failure is None
            and self._process.returncode is None
        )

    @property
    def diagnostic_tail(self) -> tuple[str, ...]:
        return tuple(self._tail)

    def take_native_timings(self) -> dict[int, JSONObject]:
        timings = self._timings
        self._timings = {}
        return timings

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def _make_pending(self, command: str, sequence: int) -> _PendingReply:
        return _PendingReply(command, sequence, asyncio.get_running_loop().create_future())

    async def _receive_ready(self) -> None:
        pending = self._pending
        assert pending is not None
        try:
            async with asyncio.timeout(self._timeout):
                reply = await pending.response
            if self._failure is not None:
                raise self._failure
            if reply.response_type != "ready" or not isinstance(reply.body, dict):
                raise _WireError("expected the engine ready publication")
        except TimeoutError as error:
            failure = self._error("engine ready deadline expired", pending)
            self._abort(failure)
            raise failure from error
        except (_WireError, RecursionError) as error:
            failure = self._error(str(error), pending)
            self._abort(failure)
            raise failure from error
        self._pending = None
        self._ready = reply.body
        self.ready_ms = (reply.received - self._launched_at) * 1000

    async def send(self, command: Mapping[str, JSONValue]) -> JSONObject:
        return (await self.send_reply(command)).frame

    async def send_reply(self, command: Mapping[str, JSONValue]) -> EngineReply:
        name = command.get("cmd")
        if not isinstance(name, str) or not name:
            raise ValueError("engine command requires a nonempty cmd")
        started = monotonic()
        wire = encode_frame(command)
        encode_ms = (monotonic() - started) * 1000
        async with self._lock:
            if not self.is_running:
                raise EngineTransportError(
                    "engine command channel is closed", command=name, sequence=0
                )
            return await self._exchange(name, wire, encode_ms)

    async def _exchange(self, command: str, wire: bytes, encode_ms: float) -> EngineReply:
        self._sequence += 1
        pending = self._make_pending(command, self._sequence)
        self._pending = pending
        started = monotonic()
        try:
            async with asyncio.timeout(self._timeout):
                self._input.write(wire)
                await self._input.drain()
                reply = await pending.response
            if self._failure is not None:
                raise self._failure
        except asyncio.CancelledError:
            pending.response.cancel()
            self._abort(self._error("engine command was cancelled", pending))
            await self._wait_stopped()
            raise
        except (TimeoutError, OSError, _WireError, RecursionError) as error:
            pending.response.cancel()
            detail = "engine command deadline expired" if isinstance(error, TimeoutError) else str(error)
            failure = self._error(detail, pending)
            self._abort(failure)
            await self._wait_stopped()
            raise failure from error
        except EngineTransportError:
            await self._wait_stopped()
            raise
        finally:
            self._pending = None
            if pending.response.done() and not pending.response.cancelled():
                pending.response.exception()
        native = self._timings.pop(pending.sequence, None)
        if native is not None and (
            native.get("command") != command
            or native.get("response_type") != reply.response_type
            or native.get("response_bytes") != reply.wire_size
        ):
            native = None
        return EngineReply(reply.body, reply.payload, CommandTrace(
            command, pending.sequence, reply.response_type, reply.wire_size,
            (reply.received - started) * 1000, reply.decode_ms, encode_ms, native, reply.queue_ms,
        ))

    def _decode_reply(self, payload: bytes, wire_size: int, received: float) -> _DecodedReply:
        started = monotonic()
        try:
            body = (decode_public_reply(payload, _read_struct, self._public_maps, self.model_columns)
                    if self._public_decisions else decode_payload(payload))
            response_type = reply_type(body)
        except TypedPublicationError as error:
            raise _WireError(str(error)) from error
        return _DecodedReply(
            body, payload, response_type, wire_size, received,
            (monotonic() - started) * 1000, (started - received) * 1000,
        )

    async def _decode_pending(
        self, pending: _PendingReply, payload: bytes, count: int, received: float,
    ) -> None:
        slots = self._decode_slots

        def finished(work: asyncio.Future[_DecodedReply]) -> None:
            # Keep the credit until the worker actually exits, including after cancellation.
            slots.release()
            if not work.cancelled():
                work.exception()

        try:
            await slots.acquire()
            try:
                work = asyncio.get_running_loop().run_in_executor(None, self._decode_reply, payload, count, received)
            except RuntimeError:
                slots.release()
                raise
            work.add_done_callback(finished)
            reply = await asyncio.shield(work)
        except Exception as error:
            if not pending.response.done():
                pending.response.set_exception(error)
        else:
            if not pending.response.done():
                pending.response.set_result(reply)

    def _error(self, detail: str, pending: _PendingReply | None) -> EngineTransportError:
        if pending is None:
            return EngineTransportError(detail, command="", sequence=0)
        return EngineTransportError(detail, command=pending.command, sequence=pending.sequence)

    async def _consume_stdout(self) -> None:
        try:
            while first := await self._output.read(1):
                pending = self._pending
                if pending is None or pending.decode is not None:
                    raise _WireError("engine sent data outside an active reply")
                payload, count = await _read_frame(self._output, first[0])
                if pending.response.done():
                    break
                pending.decode = asyncio.create_task(self._decode_pending(pending, payload, count, monotonic()))
                del pending, payload
            else:
                pending = self._pending
                if pending is not None and pending.decode is not None:
                    # Seal future writes while the fully framed reply finishes under its deadline.
                    self._closing = True
                elif pending is not None or not self._closing:
                    raise _WireError("engine closed before sending a complete reply")
        except asyncio.IncompleteReadError:
            self._abort(self._error("engine sent a truncated reply", self._pending))
        except (OSError, _WireError) as error:
            self._abort(self._error(str(error), self._pending))
        # Release any remaining pipe data so asyncio can reap a failed producer.
        if self._failure is not None:
            try:
                while await self._output.read(16_384):
                    pass
            except OSError:
                pass

    async def _consume_stderr(self) -> None:
        buffer = bytearray()
        truncated = False
        try:
            while chunk := await self._diagnostics.read(16_384):
                parts = chunk.split(b"\n")
                for index, part in enumerate(parts):
                    capacity = _DIAGNOSTIC_LINE_BYTES - len(buffer)
                    buffer.extend(part[:capacity])
                    truncated |= len(part) > capacity
                    if index < len(parts) - 1:
                        self._record_diagnostic(bytes(buffer), truncated)
                        buffer.clear()
                        truncated = False
        except OSError as error:
            self._tail.append(f"engine stderr unavailable: {error}")
        if buffer:
            self._record_diagnostic(bytes(buffer), truncated)

    def _record_diagnostic(self, line: bytes, truncated: bool) -> None:
        if truncated:
            self._tail.append(line.decode("utf-8", "replace") + "…")
            return
        if not line.startswith(_TIMING_PREFIX):
            self._tail.append(line.decode("utf-8", "replace"))
            return
        try:
            value: object = json.loads(line[len(_TIMING_PREFIX):])
        except (ValueError, RecursionError):
            self._tail.append("invalid native timing record")
            return
        sequence = value.get("sequence") if isinstance(value, dict) else None
        if type(sequence) is not int or not self._last_timing_sequence < sequence <= self._sequence:
            self._tail.append("invalid native timing sequence")
            return
        self._last_timing_sequence = sequence
        self._timings[sequence] = cast(JSONObject, value)
        if len(self._timings) > 128:
            del self._timings[next(iter(self._timings))]

    def _abort(self, failure: EngineTransportError | None = None) -> None:
        self._closing = True
        if failure is not None and self._failure is None:
            self._failure = failure
            pending = self._pending
            self._pending = None
            if pending is not None and not pending.response.done():
                pending.response.set_exception(failure)
            if pending is not None and pending.decode is not None:
                pending.decode.cancel()
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._stop_process())

    async def _wait_stopped(self) -> None:
        if self._stop_task is not None:
            await asyncio.shield(self._stop_task)

    async def _stop_process(self) -> None:
        self._input.close()
        if self._process.returncode is None:
            try:
                self._process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self._process.wait(), 0.2)
            except TimeoutError:
                try:
                    self._process.kill()
                except ProcessLookupError:
                    pass
        await self._process.wait()
        await asyncio.gather(self._reader, self._logger)

    def _exit(self) -> JSONObject:
        code = self._process.returncode
        if code is None or code >= 0:
            return {"code": code, "signal": None}
        try:
            name = Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        return {"code": None, "signal": name}

    async def retire(self) -> JSONObject:
        self._abort(self._error("engine command channel was retired", self._pending))
        await self._wait_stopped()
        return self._exit()

    async def close(self) -> JSONObject:
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close())
        return await asyncio.shield(self._close_task)

    async def _close(self) -> JSONObject:
        async with self._lock:
            if self._failure is None and self._process.returncode is None and self._ready and not self._reader.done():
                try:
                    reply = await self._exchange("quit", encode_frame({"cmd": "quit"}), 0.0)
                    if reply.frame["type"] == "quit_result":
                        self._input.close()
                        await asyncio.wait_for(self._process.wait(), self._timeout)
                except (EngineTransportError, TimeoutError):
                    pass
            self._abort()
            await self._wait_stopped()
            return self._exit()
