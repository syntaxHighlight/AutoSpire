import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
base = root / ".scratch/replay-performance-next/evidence/baseline"
freeze = json.loads((base / "freeze.json").read_text())
variant = root / ".local/replay-performance-next/issue06"
shutil.copytree(Path(freeze["snapshot"]) / "snapshot/src", variant / "src", dirs_exist_ok=True)
shutil.copyfile(
    root / "src/replay/compilation/preparation.py",
    variant / "src/replay/compilation/preparation.py",
)
env = dict(
    os.environ,
    PYTHONPATH=str(variant / "src"),
    AUTOSPIRE_DOTNET=freeze["runtime"],
    DOTNET_PROCESSOR_COUNT="1",
)
child = """
import json,sys
from pathlib import Path
from replay.compilation.compiler import compile_replay
job=json.loads(Path(sys.argv[1]).read_text())
old=json.loads(Path(sys.argv[2]).read_text())
result=compile_replay(job['source'],Path(job['engine']),**job['options'])
Path(sys.argv[3]).write_text(json.dumps(result))
assert result['program']['instructions']==old['program']['instructions']
assert result['program']['start']==old['program']['start']
print('build program equal')
"""
args = [
    str(base / "build/ab86d673b028db0f/job.json"),
    str(base / "build/ab86d673b028db0f/package.json"),
    str(variant / "result.json"),
]
subprocess.run([sys.executable, "-c", child, *args], env=env, check=True, timeout=90)
child = """
import json,sys
from pathlib import Path
from replay.playback.execution import replay_program
from replay.playback.verification import Transcript
result=json.loads(Path(sys.argv[1]).read_text())
expected=json.loads(Path(sys.argv[2]).read_text())
t=Transcript(cache_adjacent=True)
out=replay_program(result['program'],Path(sys.argv[3]),retain_observations=False,observer=t.observe)
assert t.positions==expected
Path(sys.argv[4]).write_text(json.dumps(dict(digest=t.digest,positions=len(t.positions),actions=out['actions'],completed_combats=out['completed_combats'],equal=True)))
print('fresh replay positions equal')
"""
subprocess.run(
    [
        sys.executable,
        "-c",
        child,
        str(variant / "result.json"),
        str(base / "verify/ab86d673b028db0f/instruction-digests.json"),
        str(Path(freeze["snapshot"]) / "engine"),
        str(variant / "verification.json"),
    ],
    env=env,
    check=True,
    timeout=90,
)
