"""Three interleaved cold/warm comparisons, followed by a bounded memory sequence."""

import json
import time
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


def run(host, index):
    program = programs[index]
    transcript = Transcript()
    executor = Executor(
        engine, program["start"], host=host, observer=transcript.observe, retain_observations=False
    )
    try:
        for instruction in program["instructions"]:
            executor.execute(instruction)
        expected.setdefault(index, transcript.digest)
        assert transcript.digest == expected[index]
    finally:
        executor.close()


for iteration in range(3):
    for reuse in [False, True] if iteration % 2 == 0 else [True, False]:
        started = time.monotonic()
        with ReplayEngineHost(engine, reuse=reuse) as host:
            for index in (0, 1, 0):
                run(host, index)
            print(
                json.dumps(
                    dict(
                        round=iteration,
                        reuse=reuse,
                        wall_seconds=time.monotonic() - started,
                        launches=host.launches,
                        hits=host.hits,
                        events=list(host.events),
                    )
                ),
                flush=True,
            )
with ReplayEngineHost(engine, reuse=True) as host:
    for index in range(30):
        run(host, index % 2)
        print(json.dumps(dict(memory_iteration=index, events=list(host.events)[-3:])), flush=True)
    assert host.launches == 1 and host.hits == 29
