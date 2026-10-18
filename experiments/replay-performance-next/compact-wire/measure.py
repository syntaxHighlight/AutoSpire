"""Serial full/compact same-program comparisons; raw wire is counted, not retained."""

import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from game.engine import EngineClient
from game.replay_wire import ReplayWireDecoder
from replay.playback.verification import verify_program

root = Path.cwd()
engine = root / "vendor/sts2-cli"
out = root / ".scratch/replay-performance-next/evidence/compact-wire"
os.environ.update(
    AUTOSPIRE_DOTNET=str(root / ".local/runtime/dotnet/dotnet"), DOTNET_PROCESSOR_COUNT="1"
)
init, drain, decode, loads = (
    EngineClient.__init__,
    EngineClient._drain,
    ReplayWireDecoder.decode,
    json.loads,
)
rows = []
for key, rounds in [("ab86d673b028db0f", 3), ("6c56122fd052325e", 1)]:
    package = loads(
        (root / ".local/replay-performance-next/baseline/build" / key / "package.json").read_text()
    )
    for iteration in range(rounds):
        for profile in ["full", "compact_v1"] if iteration % 2 == 0 else ["compact_v1", "full"]:
            stats = dict(
                wire_bytes=0,
                frames=0,
                decoder_seconds=0.0,
                native_projection_encoding_seconds=0.0,
                json_loads_seconds=0.0,
                peak_cache_bytes=0,
                peak_cache_entries=0,
                native_launches=0,
                content_publications=0,
                reference_descriptors=0,
            )

            def initialize(self, *args, **kwargs):
                kwargs["replay_wire_profile"] = profile
                stats["native_launches"] += 1
                return init(self, *args, **kwargs)

            def receive(self, stream, stderr):
                if stderr:
                    return drain(self, stream, stderr)
                for line in stream:
                    stats["wire_bytes"] += len(line.encode("utf-8"))
                    stats["frames"] += 1
                    self._messages.put(line)
                self._messages.put(None)

            def expand(self, response):
                started = time.perf_counter()
                try:
                    header = response["replay_wire"]
                    stats["native_projection_encoding_seconds"] += header["encoding_seconds"]
                    stats["content_publications"] += len(header["content"])
                    stats["reference_descriptors"] += sum(
                        isinstance(v, dict) and "saved_projection_ref" in v
                        for v in response.get("replay_evidence", {}).values()
                    )
                    return decode(self, response)
                finally:
                    stats["decoder_seconds"] += time.perf_counter() - started
                    stats["peak_cache_bytes"] = max(stats["peak_cache_bytes"], self.cached_bytes)
                    stats["peak_cache_entries"] = max(
                        stats["peak_cache_entries"], self.cached_entries
                    )

            def parsed(*args, **kwargs):
                started = time.perf_counter()
                try:
                    return loads(*args, **kwargs)
                finally:
                    stats["json_loads_seconds"] += time.perf_counter() - started

            started = time.perf_counter()
            with ExitStack() as stack:
                for owner, name, replacement in [
                    (EngineClient, "__init__", initialize),
                    (EngineClient, "_drain", receive),
                    (ReplayWireDecoder, "decode", expand),
                    (json, "loads", parsed),
                ]:
                    stack.enter_context(patch.object(owner, name, replacement))
                result = verify_program(
                    package["program"],
                    engine,
                    expected_digest=package["verification"]["digest"],
                    cache_adjacent=True,
                )
            row = dict(
                source=key,
                round=iteration,
                profile=profile,
                wall_seconds=time.perf_counter() - started,
                digest=result["digest"],
                actions=result["actions"],
                operation_completed=result["operation_completed"],
                **stats,
            )
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(json.dumps(row), flush=True)
identity = {
    "dll_sha256": hashlib.sha256(
        (engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll").read_bytes()
    ).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "single_native_cpu": True,
    "wire_retained": False,
    "cache_bytes_definition": "UTF-8 content bytes, not total Python object RSS",
    "timings": "Decoder includes content JSON parsing; native projection encoding excludes final JSON serialization.",
}
(out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
