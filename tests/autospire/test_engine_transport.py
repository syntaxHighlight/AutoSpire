from __future__ import annotations

import asyncio
import sys
from math import copysign
from pathlib import Path
from struct import pack
from threading import Event, get_ident

import pytest

from autospire.engine import transport
from autospire.engine.transport import (
    EngineTransport,
    EngineTransportError,
    decode_payload,
    encode_frame,
)
from autospire.json_types import JSONObject

_FAKE_ENGINE = """
import json
from pathlib import Path
import sys
import time
from autospire.engine.transport import decode_payload, encode_frame

def send(frame):
    wire = encode_frame(frame)
    sys.stdout.buffer.write(wire)
    sys.stdout.buffer.flush()
    return len(wire)

def receive(first):
    size = 0
    for shift in range(0, 32, 7):
        byte = first[0]
        size |= (byte & 127) << shift
        if byte < 128:
            return decode_payload(sys.stdin.buffer.read(size))
        first = sys.stdin.buffer.read(1)
    raise RuntimeError("test received invalid command")

if len(sys.argv) == 2:
    time.sleep(10)
send({"type": "ready"})
seq = 0
while first := sys.stdin.buffer.read(1):
    request = receive(first)
    name = request["cmd"]
    seq += 1
    if name == "quit":
        send({"type": "quit_result"})
        break
    if name == "hang":
        Path(request["marker"]).touch()
        time.sleep(10)
    if name == "partial":
        sys.stdout.buffer.write(b"\\x08\\x01")
        sys.stdout.buffer.flush()
        break
    if name == "exit_without_reply":
        sys.exit(23)
    if name == "bad_length":
        sys.stdout.buffer.write(b"\\xff\\xff\\xff\\xff\\xff")
        sys.stdout.buffer.flush()
        break
    if name == "bad_payload":
        sys.stdout.buffer.write(b"\\x02\\x0a\\x07")
        sys.stdout.buffer.flush()
        continue
    if name == "unsolicited":
        sys.stdout.buffer.write(
            encode_frame({"type": "decision", "request": seq}) + encode_frame({"type": "extra"})
        )
        sys.stdout.buffer.flush()
        continue
    frame = {"type": "echo", "request": request, "sequence": seq}
    sys.stderr.write("[AUTOSPIRE_TIMING] " + json.dumps({
        "sequence": seq, "command": name, "response_type": "echo",
        "response_bytes": len(encode_frame(frame)), "handler_including_display_ms": 1.75,
    }) + "\\n")
    sys.stderr.flush()
    send(frame)
    if name == "exit_after_reply":
        sys.exit(23)
"""


def test_struct_preserves_typed_wire_values() -> None:
    wire = encode_frame({"cmd": "x", "zero": 0, "empty": [], "object": {}, "false": False, "nil": None})
    frame = decode_payload(wire[1:])
    assert len(wire) < 128
    assert "absent" not in frame
    assert frame["nil"] is None
    assert frame["empty"] == []
    assert frame["object"] == {}
    assert frame["false"] is False
    assert type(frame["zero"]) is float and frame["zero"] == 0.0
    with pytest.raises(ValueError, match="finite binary64"):
        encode_frame({"cmd": "x", "number": float("inf")})
    with pytest.raises(ValueError, match="exactly representable"):
        encode_frame({"cmd": "x", "number": 2**53 + 1})


@pytest.mark.parametrize("field", [
    b"",
    b"\x08\x01",
    b"\x11" + pack("<d", float("nan")),
    b"\x11" + pack("<d", float("inf")),
])
def test_rejects_invalid_protobuf_value(field: bytes) -> None:
    # Struct.fields["x"] is a map entry whose second field is a Value message.
    entry = b"\x0a\x01x\x12" + bytes([len(field)]) + field
    payload = b"\x0a" + bytes([len(entry)]) + entry
    with pytest.raises(ValueError, match="invalid Protobuf Value"):
        decode_payload(payload)


def test_binary_struct_wire_interop() -> None:
    null = b"\x0a\x07\x0a\x01x\x12\x02\x08\x00"
    boolean = b"\x0a\x07\x0a\x01x\x12\x02\x20\x00"
    negative_zero = b"\x0a\x0e\x0a\x01x\x12\x09\x11" + pack("<d", -0.0)
    assert encode_frame({"x": None}) == b"\x09" + null
    assert encode_frame({"x": False}) == b"\x09" + boolean
    assert encode_frame({"x": -0.0}) == b"\x10" + negative_zero
    assert decode_payload(null) == {"x": None}
    assert decode_payload(boolean + b"\x10\x01") == {"x": False}
    assert decode_payload(null + boolean) == {"x": False}
    number = decode_payload(negative_zero)["x"]
    assert isinstance(number, float) and copysign(1.0, number) == -1.0


def test_rejects_invalid_protobuf_utf8() -> None:
    payload = b"\x0a\x09\x0a\x01x\x12\x04\x1a\x02\xc0\x80"
    with pytest.raises(ValueError, match="invalid engine Protobuf payload"):
        decode_payload(payload)


def test_concurrent_commands_are_serial_and_capture_native_trace() -> None:
    async def run() -> None:
        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            assert channel.ready == {"type": "ready"}
            first, second = await asyncio.gather(
                channel.send_reply({"cmd": "first"}), channel.send_reply({"cmd": "second"})
            )
            assert first.frame["request"] == {"cmd": "first"}
            assert second.frame["request"] == {"cmd": "second"}
            assert first.trace.sequence == 1 and second.trace.sequence == 2
            assert first.trace.round_trip_ms >= 0
            assert first.trace.response_decode_ms >= 0 and first.trace.response_decode_queue_ms >= 0
            native = channel.take_native_timings()
            for reply in (first, second):
                async with asyncio.timeout(1):
                    while reply.trace.native is None and reply.trace.sequence not in native:
                        await asyncio.sleep(0.002)
                        native.update(channel.take_native_timings())
                timing = reply.trace.native or native[reply.trace.sequence]
                assert timing["command"] == reply.trace.command
                assert timing["response_bytes"] == reply.trace.response_bytes
            assert await channel.close() == {"code": 0, "signal": None}

    asyncio.run(run())


@pytest.mark.parametrize(("name", "detail"), [
    ("partial", "truncated"),
    ("exit_without_reply", "closed before sending a complete reply"),
    ("bad_length", "length|64 MiB"),
    ("bad_payload", "invalid engine Protobuf payload"),
])
def test_bad_frame_retires_mutating_channel(name: str, detail: str) -> None:
    async def run() -> None:
        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            with pytest.raises(EngineTransportError, match=detail) as failure:
                await channel.send({"cmd": name})
            assert failure.value.command == name
            assert failure.value.sequence == 1 and failure.value.outcome_unknown
            assert not channel.is_running
            with pytest.raises(EngineTransportError, match="closed") as closed:
                await channel.send({"cmd": "next"})
            assert not closed.value.outcome_unknown

    asyncio.run(run())


def test_unsolicited_reply_cannot_satisfy_the_next_command() -> None:
    async def run() -> None:
        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            with pytest.raises(EngineTransportError, match="outside an active reply") as error:
                await channel.send({"cmd": "unsolicited"})
            assert error.value.outcome_unknown
            with pytest.raises(EngineTransportError, match="closed"):
                await channel.send({"cmd": "next"})

    asyncio.run(run())


def test_cancelled_exchange_retires_the_process(tmp_path: Path) -> None:
    async def run() -> None:
        marker = tmp_path / "mutating-command"
        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            task = asyncio.create_task(channel.send({"cmd": "hang", "marker": str(marker)}))
            async with asyncio.timeout(2):
                while not marker.exists():
                    await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not channel.is_running
            assert (await channel.retire())["signal"] in ("SIGTERM", "SIGKILL")

    asyncio.run(run())


def test_command_deadline_seals_unknown_result(tmp_path: Path) -> None:
    async def run() -> None:
        async with await EngineTransport.launch(
            sys.executable, ("-u", "-c", _FAKE_ENGINE), timeout=0.5
        ) as channel:
            with pytest.raises(EngineTransportError, match="deadline") as failure:
                await channel.send({"cmd": "hang", "marker": str(tmp_path / "seen")})
            assert failure.value.outcome_unknown
            assert not channel.is_running

    asyncio.run(run())


def test_transport_write_error_keeps_command_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    async def short_write(_writer: asyncio.StreamWriter) -> None:
        raise BrokenPipeError("simulated short command write")

    async def run() -> None:
        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            monkeypatch.setattr(asyncio.StreamWriter, "drain", short_write)
            with pytest.raises(EngineTransportError, match="short command write") as failure:
                await channel.send({"cmd": "interrupted_write"})
            assert failure.value.command == "interrupted_write"
            assert failure.value.sequence == 1 and failure.value.outcome_unknown
            assert not channel.is_running

    asyncio.run(run())


def test_complete_reply_survives_process_exit_during_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = Event()

        def blocked_decode(payload: bytes) -> JSONObject:
            if b"exit_after_reply" in payload:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(3), "worker did not receive release"
            return decode_payload(payload)

        async with await EngineTransport.launch(sys.executable, ("-u", "-c", _FAKE_ENGINE)) as channel:
            monkeypatch.setattr(transport, "decode_payload", blocked_decode)
            reply_task = asyncio.create_task(channel.send_reply({"cmd": "exit_after_reply"}))
            try:
                async with asyncio.timeout(2):
                    await started.wait()
                    await asyncio.shield(channel._reader)
                    assert not channel.is_running
                    release.set()
                    reply = await reply_task
                    assert reply.frame["request"] == {"cmd": "exit_after_reply"}
                    assert reply.trace.sequence == 1
                    with pytest.raises(EngineTransportError, match="closed") as closed:
                        await channel.send({"cmd": "next"})
                    assert closed.value.sequence == 0 and not closed.value.outcome_unknown
                    assert await channel.close() == {"code": 23, "signal": None}
                    assert channel.sequence == 1
            finally:
                release.set()

    asyncio.run(run())


@pytest.mark.parametrize("interruption", ["cancel", "deadline", "retire"])
def test_interrupted_decode_retains_worker_credit_and_isolates_next_process(
    monkeypatch: pytest.MonkeyPatch, interruption: str,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(transport, "_DECODE_WORKERS", 1)
        args = ("-u", "-c", _FAKE_ENGINE)
        loop = asyncio.get_running_loop()
        owner = get_ident()
        started = asyncio.Event()
        release = Event()
        calls: list[tuple[bool, int]] = []

        def blocked_decode(payload: bytes) -> JSONObject:
            slow = b"decode_slow" in payload
            calls.append((slow, get_ident()))
            if slow:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(3), "worker did not receive release"
            return decode_payload(payload)

        async with (
            await EngineTransport.launch(sys.executable, args, timeout=0.7) as channel,
            await EngineTransport.launch(sys.executable, args) as neighbor,
        ):
            monkeypatch.setattr(transport, "decode_payload", blocked_decode)
            slow = asyncio.create_task(channel.send({"cmd": "decode_slow"}))
            try:
                async with asyncio.timeout(2):
                    await started.wait()
                    assert len(calls) == 1 and calls[0][0] and calls[0][1] != owner
                    if interruption == "cancel":
                        slow.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await slow
                    else:
                        if interruption == "retire":
                            await channel.retire()
                        with pytest.raises(EngineTransportError, match="expired|retired") as failure:
                            await slow
                        assert (failure.value.command, failure.value.sequence) == ("decode_slow", 1)
                        assert failure.value.outcome_unknown
                    assert not channel.is_running
                    following = asyncio.create_task(neighbor.send_reply({"cmd": "following"}))
                    while 1 not in neighbor.take_native_timings():
                        await asyncio.sleep(0.002)
                    assert not following.done()
                    assert len(calls) == 1
                    release.set()
                    reply = await following
                    assert reply.frame["request"] == {"cmd": "following"}
                    assert reply.trace.sequence == 1 and reply.trace.response_decode_queue_ms > 0
                    assert len(calls) == 2 and not calls[1][0] and calls[1][1] != owner
            finally:
                release.set()

    asyncio.run(run())
