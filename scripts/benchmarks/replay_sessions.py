"""Measure frozen replay paths without changing commands or acceptance scope.

Run with PYTHONPATH=src and AUTOSPIRE_DOTNET set to the pinned runtime.
The output is JSONL; nested timings must not be added together.
"""

import argparse
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from game.engine import EngineClient
from replay.package import read_package
from replay.playback import verification


def measure(program, engine, expected_digest, instrument=True, *, cache_adjacent=False, host=None):
    timings = defaultdict(lambda: {"calls": 0, "seconds": 0.0})
    wire = {"bytes": 0, "lines": 0}
    processes = []

    def timed(original, label):
        def call(*args, **kwargs):
            started = time.perf_counter()
            try:
                result = original(*args, **kwargs)
                if label == "ready":
                    processes.append(args[0]._process.pid)
                return result
            finally:
                key = args[1]["cmd"] if label == "request" else label
                timings[key]["calls"] += 1
                timings[key]["seconds"] += time.perf_counter() - started
        return call

    drain = EngineClient._drain

    def counted(client, stream, stderr):
        if stderr:
            return drain(client, stream, stderr)
        for line in stream:
            wire["bytes"] += len(line.encode("utf-8"))
            wire["lines"] += 1
            client._messages.put(line)
        client._messages.put(None)

    started = time.perf_counter()
    with ExitStack() as stack:
        if instrument:
            for owner, name, label in (
                (EngineClient, "__init__", "ready"),
                (EngineClient, "request", "request"),
                (EngineClient, "close", "process_close"),
                (verification, "canonical_state", "canonical_state"),
                (verification.Transcript, "observe", "observe"),
            ):
                stack.enter_context(patch.object(owner, name, timed(getattr(owner, name), label)))
            stack.enter_context(patch.object(EngineClient, "_drain", counted))
        result = verification.verify_program(program, engine, expected_digest=expected_digest,
                                             cache_adjacent=cache_adjacent, host=host)
    return dict(wall_seconds=time.perf_counter() - started, timings=dict(timings), wire=wire,
                pids=processes, actions=result["actions"], digest=result["digest"],
                completed_combats=result["completed_combats"],
                operation_completed=result["operation_completed"],
                native_result=result["native_result"], instrumented=instrument)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cache-adjacent", action="store_true")
    parser.add_argument("--profile", choices=["full", "core_v1"], default="full")
    args = parser.parse_args()
    package = read_package(args.package)
    if args.profile != "full":
        package["program"]["start"]["replay_evidence_profile"] = args.profile
    for iteration in range(args.rounds):
        for instrument in ([False, True] if iteration % 2 == 0 else [True, False]):
            result = measure(package["program"], args.engine,
                             package["verification"]["digest"], instrument, cache_adjacent=args.cache_adjacent)
            print(json.dumps(dict(round=iteration, **result)), flush=True)


if __name__ == "__main__":
    main()
