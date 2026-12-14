"""Verify the archived baseline and optionally measure the same native route sequence."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / ".local/batch-009"
SEED = "batch009-1212-fixed"


def summarize() -> list[list[str]]:
    domains = []
    manifest = (SAMPLE / "manifest.json").read_bytes()
    data = json.loads(manifest)
    print(hashlib.sha256(manifest).hexdigest(), data["config"], data["wall_ns"], data["victory"])
    counts = Counter()
    frames = data["frames"]
    for i, record in enumerate(frames):
        raw = (SAMPLE / f"{i:03}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"packet {i} digest mismatch")
        packet = json.loads(raw)
        domains.append([c["verb"] for c in packet["legal"]["candidates"]])
        public = packet.get("public") or {}
        counts[public.get("phase") or packet.get("boundary") or packet["type"]] += 1
        record.update(entities=len(public.get("entities") or ()), size=len(raw))
    print(counts)
    for key in ("entities", "rows", "size", "ffi", "parse", "encode"):
        values = [frame[key] for frame in frames]
        print(key, "reset", values[0], "total", sum(values), "step mean/median", mean(values[1:]), median(values[1:]))
    return domains


async def compare(domains: list[list[str]]) -> None:
    from autospire.engine.rust_session import RustEngineSession
    from autospire.engine.session import EngineOptions
    from autospire.representation.symbols import NATIVE_OPERATIONS, OPERATIONS

    options = EngineOptions(repository=ROOT, fork=Path("vendor/spire-sim"))
    times = []
    actual = []
    async with await RustEngineSession.launch(options) as session:
        await session.install_recipe_vocabulary(await session.load_catalog(), critic_inputs=True)
        for i in range(len(domains)):
            start = perf_counter_ns()
            frame = session._advance(0 if i else ("IRONCLAD", SEED, 0))
            projected = perf_counter_ns()
            session._frame = frame
            rev = str(i)
            # Prefixes only need the legal domain and the acknowledged selection.
            if frame.column(8).size and frame.column(8)[4]:
                frame.actions()
            else:
                decision = frame.decision(rev)
                session._critic(decision)
                if i:
                    frame.continuity(str(i - 1), rev)
            bound = perf_counter_ns()
            actual.append([OPERATIONS[k] for k in frame.column(5)])
            times.append(
                (
                    projected - start,
                    bound - projected,
                    len(frame.column(0)) - 1,
                    frame.nbytes,
                    frame.view.advance_ns,
                    frame.view.encode_ns,
                )
            )
    assert actual == [[NATIVE_OPERATIONS[v] for v in verbs] for verbs in domains]
    for key, values in zip(
        ("ffi_ns", "bind_ns", "rows", "column_bytes", "engine_ns", "encode_ns"), zip(*times, strict=True), strict=True
    ):
        print(key, "reset", values[0], "total", sum(values), "step mean/median", mean(values[1:]), median(values[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    domains = summarize()
    if args.compare:
        asyncio.run(compare(domains))
