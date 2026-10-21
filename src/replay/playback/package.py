"""Execute determined IR; independent acceptance is an explicit audit."""

import time
from pathlib import Path
from typing import Any

from replay.package import read_package
from replay.playback.execution import replay_program
from replay.playback.verification import verify_program
from replay.runtime import identities, verification_identity


def replay_package(path: Path, engine: Path, *, timeout: float = 30,
                   retain_observations: bool = False) -> dict[str, Any]:
    package = read_package(path)
    started = time.monotonic()
    result = replay_program(package["program"], engine, timeout=timeout,
                            retain_observations=retain_observations)
    return result | {"replay_status": "completed", "verification_status": "not_run",
                     "replay_seconds": time.monotonic() - started}


def audit_package(path: Path, engine: Path, *, timeout: float = 30,
                  retain_observations: bool = False) -> dict[str, Any]:
    package = read_package(path)
    versions = identities(engine)
    if package["verification"]["identity"] != verification_identity(versions):
        raise ValueError("IR verification cache is stale for this engine/executor/policy")
    started = time.monotonic()
    result = verify_program(package["program"], engine, timeout=timeout,
                            retain_observations=retain_observations)
    if result["digest"] != package["verification"]["digest"]:
        raise ValueError("independent playback digest mismatch")
    return result | {"replay_status": "passed", "verification_status": "passed",
                     "replay_seconds": time.monotonic() - started}
