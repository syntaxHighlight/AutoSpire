"""Validate source-bound replay unlock assignments."""

from typing import Any


def replay_profile(row: dict[str, Any]) -> dict[str, Any]:
    profile = row.get("replay_profile", {"unlock_profile": "all", "origin": "default"})
    if not isinstance(profile, dict):
        raise ValueError("Replay profile must be a mapping")
    if profile.get("unlock_profile") not in {
        "all",
        "ironclad3_locked",
        "ironclad6_locked",
        "regent3_locked",
        "regent6_locked",
    }:
        raise ValueError("Unsupported unlock profile")
    if profile["unlock_profile"] != "all":
        if profile.get("origin") != "inferred" or profile.get("source_sha256") != row["sha256"]:
            raise ValueError("Inferred profile must be bound to the source hash")
    return profile
