"""Cross-character replay sessions against the frozen independent acceptance digest."""

import argparse
import json
import time
from pathlib import Path

from replay.playback.host import ReplayEngineHost
from replay.playback.verification import verify_program

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--engine", type=Path, required=True)
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--fresh", action="store_true")
args = parser.parse_args()
selected = {}
for path in sorted((args.baseline / "packages").rglob("*.json")):
    package = json.loads(path.read_text())
    if package["verification"]["native_result"] != "victory":
        continue
    character = package["program"]["start"]["character"]
    restores = sum(i["op"] == "restore" for i in package["program"]["instructions"])
    if character not in selected or restores < selected[character][0]:
        selected[character] = (restores, path, package)
assert len(selected) == 5
paths = list(selected.values()) + list(selected.values())[:1]
with ReplayEngineHost(args.engine, reuse=not args.fresh) as host:
    for iteration in range(args.rounds):
        for restores, path, package in paths:
            started = time.monotonic()
            result = verify_program(
                package["program"],
                args.engine,
                host=host,
                expected_digest=package["verification"]["digest"],
            )
            print(
                json.dumps(
                    dict(
                        round=iteration,
                        package=str(path),
                        restores=restores,
                        character=package["program"]["start"]["character"],
                        seconds=time.monotonic() - started,
                        actions=result["actions"],
                        digest=result["digest"],
                        host_events=list(host.events)[-3:],
                    )
                ),
                flush=True,
            )
    print(
        json.dumps(dict(launches=host.launches, hits=host.hits, retirements=host.retirements)),
        flush=True,
    )
