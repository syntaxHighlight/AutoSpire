"""Cold/warm inference with unchanged candidates and logical probe count."""

import gzip
import json
import tempfile
import time
from pathlib import Path

from replay.compilation.initialization import infer_initialization
from replay.compilation.probe_cache import ProbeCache
from replay.playback.verification import digest
from replay.runtime import identities

engine = Path("vendor/sts2-cli")
source = Path(
    ".local/data/replay/process-reuse-baseline-2026-10-16/sources/54850ea03e29d405.jsonl.gz"
)
logs = [json.loads(line) for line in gzip.decompress(source.read_bytes()).splitlines()]
start = dict(
    character=logs[0]["character"].title(),
    seed=logs[0]["seed"],
    ascension=logs[0]["ascension"],
    first_act=next(e["name"] for e in logs if e["t"] == "act"),
)
with tempfile.TemporaryDirectory() as directory:
    cache = ProbeCache(Path(directory), identities(engine))
    expected = None
    for state in ["cold", "warm", "warm"]:
        started = time.monotonic()
        result = infer_initialization(logs, start, engine, timeout=30, probe_cache=cache)
        if expected is None:
            expected = result
        assert result == expected
        print(
            json.dumps(
                dict(
                    cache=state,
                    seconds=time.monotonic() - started,
                    digest=digest(result),
                    result=result,
                )
            ),
            flush=True,
        )
