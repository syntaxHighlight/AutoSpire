"""Small interleaved ablation; identical A/B/A commands and acceptance positions."""

import json
import resource
import time
from copy import deepcopy
from pathlib import Path

from replay.playback.execution import Executor
from replay.playback.host import ReplayEngineHost
from replay.playback.verification import Transcript

engine = Path("vendor/sts2-cli")
base = Path(".scratch/replay-performance/evidence/baseline")
programs = [
    json.loads((base / (name + "-actual-failure.json")).read_text())
    for name in ("54850ea03e29d405", "56eb049997c0e633")
]
expected = {}
variants = [
    ("fresh", False, False, "full"),
    ("hot", True, False, "full"),
    ("hot-cache", True, True, "full"),
    ("combined", True, True, "core_v1"),
]
for iteration in range(3):
    for name, reuse, cache, profile in variants if iteration % 2 == 0 else variants[::-1]:
        started = time.monotonic()
        traces = []
        with ReplayEngineHost(engine, reuse=reuse) as host:
            for index in (0, 1, 0):
                program = deepcopy(programs[index])
                if profile != "full":
                    program["start"]["replay_evidence_profile"] = profile
                transcript = Transcript(cache_adjacent=cache)
                executor = Executor(
                    engine,
                    program["start"],
                    host=host,
                    observer=transcript.observe,
                    retain_observations=False,
                )
                try:
                    for instruction in program["instructions"]:
                        executor.execute(instruction)
                finally:
                    executor.close()
                expected.setdefault(index, transcript.positions)
                assert expected[index] == transcript.positions
                traces.append(transcript.digest)
            print(
                json.dumps(
                    dict(
                        round=iteration,
                        variant=name,
                        wall_seconds=time.monotonic() - started,
                        traces=traces,
                        launches=host.launches,
                        hits=host.hits,
                        events=list(host.events),
                        python_highwater_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                ),
                flush=True,
            )
