"""Run one frozen build/verification job with bounded, non-retaining cost counters.

Launch each job in a new Python process with PYTHONPATH pointing to its frozen
sources. Timings are inclusive and must not be added. No wire bodies are saved.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, ParamSpec, TextIO, TypeVar
from unittest.mock import patch
from weakref import WeakKeyDictionary

from game.engine import EngineClient
from replay import snapshot
from replay.jobs import worker
from replay.playback import verification
from replay.playback.execution import Executor
from replay.playback.host import ReplayEngineHost

P = ParamSpec("P")
T = TypeVar("T")


def measure(job_path: Path) -> None:
    job = json.loads(job_path.read_text())
    timings: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "seconds": 0})
    counts: Counter[str] = Counter()
    prefixes: WeakKeyDictionary[Executor, bytes] = WeakKeyDictionary()
    seen: set[bytes] = set()

    def timed(original: Callable[P, T], label: str) -> Callable[P, T]:
        def call(*args: P.args, **kwargs: P.kwargs) -> T:
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                timings[label]["calls"] += 1
                timings[label]["seconds"] += time.perf_counter() - started

        return call

    drain = EngineClient._drain
    request = EngineClient.request
    execute = Executor.execute

    def counted_drain(client: EngineClient, stream: TextIO, stderr: bool) -> None:
        if stderr:
            drain(client, stream, stderr)
            return
        for line in stream:
            counts["response_bytes"] += len(line.encode("utf-8"))
            counts["response_lines"] += 1
            client._messages.put(line)
        client._messages.put(None)

    def counted_request(client: EngineClient, command: dict[str, Any]) -> dict[str, Any]:
        label = "request:" + str(command["cmd"])
        return timed(request, label)(client, command)

    def counted_execute(executor: Executor, instruction: dict[str, Any]) -> None:
        # A matching rolling prefix means the same initialization and every prior
        # deterministic instruction match. Repeated commands alone do not qualify.
        previous = prefixes.get(executor)
        if previous is None:
            previous = hashlib.sha256(json.dumps(executor.start, sort_keys=True).encode()).digest()
        logical = {k: v for k, v in instruction.items() if k != "metadata"}
        current = hashlib.sha256(previous + json.dumps(logical, sort_keys=True).encode()).digest()
        before = len(executor.records)
        try:
            execute(executor, instruction)
        finally:
            if len(executor.records) > before:
                prefixes[executor] = current
                counts["executed:" + instruction["op"]] += 1
                if instruction["op"] == "action":
                    counts["same_initialization_repeated_prefix_actions"] += int(current in seen)
                    seen.add(current)

    started = time.perf_counter()
    with ExitStack() as stack:
        for owner, name, label in (
            (EngineClient, "__init__", "launch_and_ready"),
            (EngineClient, "close", "process_close"),
            (worker, "identities", "identity_scan"),
            (verification, "canonical_state", "canonical_state"),
            (verification.Transcript, "observe", "transcript_observe"),
        ):
            stack.enter_context(patch.object(owner, name, timed(getattr(owner, name), label)))
        stack.enter_context(patch.object(EngineClient, "_drain", counted_drain))
        stack.enter_context(patch.object(EngineClient, "request", counted_request))
        stack.enter_context(patch.object(Executor, "execute", counted_execute))
        host = None
        if job.get("operation") != "verify":
            host = ReplayEngineHost(Path(job["engine"]), reuse=True, timeout=30)
            stack.callback(host.close)
        worker.execute_job(job_path, host)
    metrics: dict[str, Any] = dict(
        wall_seconds=time.perf_counter() - started,
        timings=dict(timings),
        counters=dict(counts),
        instrumentation=True,
        inclusive_timings=True,
    )
    package_path = job_path.parent / "package.json"
    if package_path.exists():
        package = json.loads(package_path.read_text())
        trace = package["compilation"].get("search_trace", [])
        metrics["attempt_kinds"] = dict(
            Counter(row.get("recommendation", {}).get("reason", "unknown") for row in trace)
        )
        metrics["attempt_seconds_by_kind"] = {
            kind: sum(
                row["seconds"]
                for row in trace
                if row.get("recommendation", {}).get("reason", "unknown") == kind
            )
            for kind in metrics["attempt_kinds"]
        }
        metrics["logical_reloads"] = package["compilation"].get("reload_attempts")
        metrics["digest"] = package["verification"]["digest"]
        metrics["ir_sha256"] = package["ir_sha256"]
    snapshot.atomic_json(job_path.parent / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    measure(parser.parse_args().job)


if __name__ == "__main__":
    main()
