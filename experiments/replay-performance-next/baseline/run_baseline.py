"""Serial frozen-source build then fresh isolated verification, no package reuse."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MEASURE = ROOT / "scripts/benchmarks/replay_build.py"

root = Path(".local/replay-performance-next/baseline").resolve()
freeze = json.loads(
    Path(".scratch/replay-performance-next/evidence/baseline/freeze.json").read_text()
)
env = dict(
    os.environ,
    PYTHONPATH=freeze["snapshot"] + "/snapshot/src",
    AUTOSPIRE_DOTNET=freeze["runtime"],
    DOTNET_PROCESSOR_COUNT="1",
)
requests = json.loads((root / "requests.json").read_text())
for job in requests:
    key = job["source"]["run_hash"]
    work = root / "build" / key
    print("build", key, flush=True)
    with (work / "measurement.log").open("w") as stream:
        subprocess.run(
            [sys.executable, str(MEASURE), str(work / "job.json")],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=True,
        )
    package = work / "package.json"
    if not package.exists():
        print("no package", (work / "result.json").read_text(), flush=True)
        continue
    verify = root / "verify" / key
    verify.mkdir(parents=True, exist_ok=True)
    check = dict(job, operation="verify", candidate=str(package))
    (verify / "job.json").write_text(json.dumps(check))
    print("verify", key, flush=True)
    with (verify / "measurement.log").open("w") as stream:
        subprocess.run(
            [sys.executable, str(MEASURE), str(verify / "job.json")],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=True,
        )
    print((verify / "result.json").read_text(), flush=True)
