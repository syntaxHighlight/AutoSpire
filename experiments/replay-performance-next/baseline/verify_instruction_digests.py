"""Bounded per-instruction baseline sidecars; independent from timing rounds."""

import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(".local/replay-performance-next/baseline").resolve()
evidence = Path(".scratch/replay-performance-next/evidence/baseline").resolve()
freeze = json.loads((evidence / "freeze.json").read_text())
env = dict(
    os.environ,
    PYTHONPATH=freeze["snapshot"] + "/snapshot/src",
    AUTOSPIRE_DOTNET=freeze["runtime"],
    DOTNET_PROCESSOR_COUNT="1",
)
for job in json.loads((root / "requests.json").read_text())[:4]:
    key = job["source"]["run_hash"]
    work = root / "verify-instruction-digests" / key
    work.mkdir(parents=True, exist_ok=True)
    package = root / "build" / key / "package.json"
    job = dict(job, operation="verify", candidate=str(package))
    (work / "job.json").write_text(json.dumps(job))
    with (work / "measurement.log").open("w") as stream:
        subprocess.run(
            [sys.executable, "scripts/benchmarks/replay_build.py", str(work / "job.json")],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=True,
        )
    positions = json.loads((work / "instruction-digests.json").read_text())
    value = json.loads(package.read_text())
    assert len(positions) == len(value["program"]["instructions"])
    assert positions[-1] == value["verification"]["digest"]
    assert json.loads((work / "result.json").read_text())["verification_status"] == "passed"
    (evidence / "verify" / key / "instruction-digests.json").write_text(
        json.dumps(positions) + "\n"
    )
    print(key, len(positions), "passed", flush=True)
