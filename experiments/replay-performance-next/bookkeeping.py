"""Interleaved isolated-source comparison; retain digests, never wire frames."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".scratch/replay-performance-next/evidence/baseline"
FREEZE = json.loads((BASE / "freeze.json").read_text())
SNAPSHOT = Path(FREEZE["snapshot"])
VARIANT = ROOT / ".local/replay-performance-next/bookkeeping-src"
CHILD = """
import json, sys, time
from pathlib import Path
from replay.playback.execution import replay_program
from replay.playback.verification import Transcript
package = json.loads(Path(sys.argv[1]).read_text())
reference = json.loads(Path(sys.argv[2]).read_text())
trace = Transcript(cache_adjacent=True)
started = time.perf_counter()
result = replay_program(package['program'], Path(sys.argv[3]),
                        retain_observations=False, observer=trace.observe)
elapsed = time.perf_counter() - started
assert trace.positions == reference
assert trace.digest == package['verification']['digest']
for key in ('actions','external_actions','automatic_actions','completed_combats','native_result'):
    assert result[key] == package['verification'][key], key
print(json.dumps(dict(seconds=elapsed, actions=result['actions'],
                     digest=trace.digest, instruction_digests_equal=True)))
"""


def main() -> None:
    rows = []
    normal = "ab86d673b028db0f"
    cases = [
        (normal, mode)
        for round in range(3)
        for mode in (("baseline", "optimized") if round % 2 == 0 else ("optimized", "baseline"))
    ]
    cases += [
        (source, "optimized")
        for source in ("4e53b3cc8d60a0b7", "3ed70e4fdeb4b10e", "6c56122fd052325e")
    ]
    for source, mode in cases:
        src = SNAPSHOT / "snapshot/src" if mode == "baseline" else VARIANT
        environment = dict(
            os.environ,
            PYTHONPATH=str(src),
            AUTOSPIRE_DOTNET=FREEZE["runtime"],
            DOTNET_PROCESSOR_COUNT="1",
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                CHILD,
                str(BASE / "build" / source / "package.json"),
                str(BASE / "verify" / source / "instruction-digests.json"),
                str(SNAPSHOT / "engine"),
            ],
            env=environment,
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        row = dict(source=source, mode=mode, **json.loads(completed.stdout))
        rows.append(row)
        print(json.dumps(row), flush=True)
    (BASE.parent / "03-bookkeeping.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
