"""Create and validate packages containing natively executed IR."""

from pathlib import Path
from typing import Any

from jsonschema import ValidationError  # type: ignore[import-untyped]

from replay.artifacts import read_json
from replay.ir import validate_program
from replay.playback.verification import digest
from replay.runtime import verification_identity, verification_key

PACKAGE_FORMAT = "autospire-executed-ir-v3"


def make_package(result: dict[str, Any], versions: dict[str, str], key: str) -> dict[str, Any]:
    if result.get("validation") not in (
            dict(structure=True, native_actions=True, independent_replay=True),
            dict(structure=True, native_actions=True, independent_replay=False)):
        raise ValueError("only natively executed IR can be packaged")
    if result.get("operation_completed") is not True:
        raise ValueError("cannot package an incomplete native operation")
    program = result["program"]
    validate_program(program)
    return dict(format=PACKAGE_FORMAT, program=program, ir_sha256=digest(program), compile_key=key,
                compilation={k: result[k] for k in ("status", "error", "failure_at", "search_attempts", "timings",
                                                    "discarded_attempts", "preparation", "search_backtracks", "failure_kind",
                                                    "search_failures", "search_trace", "reload_attempts",
                                                    "search_reuse") if k in result},
                verification=dict(key=verification_key(program, versions),
                                  identity=verification_identity(versions),
                                  digest=result["digest"], guarantees=result["validation"],
                                  completed_combats=result["completed_combats"],
                                  actions=result["actions"], native_result=result["native_result"],
                                  external_actions=result["external_actions"],
                                  automatic_actions=result["automatic_actions"]))


def read_package(path: Path) -> dict[str, Any]:
    package: dict[str, Any] = read_json(path)
    if package.get("format") != PACKAGE_FORMAT:
        raise ValueError("unsupported IR package")
    if digest(package["program"]) != package.get("ir_sha256"):
        raise ValueError("IR content hash mismatch")
    try:
        validate_program(package["program"])
    except ValidationError as exc:
        raise ValueError("IR structure invalid: " + exc.message) from exc
    verification = package["verification"]
    if verification["key"] != verification_key(package["program"], verification["identity"]):
        raise ValueError("verification identity mismatch")
    guarantees = verification.get("guarantees")
    if guarantees not in (dict(structure=True, native_actions=True, independent_replay=True),
                          dict(structure=True, native_actions=True, independent_replay=False)):
        raise ValueError("package has no native execution evidence")
    return package
