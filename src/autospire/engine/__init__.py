"""Native engine sessions, transport, and definition data."""

from dataclasses import dataclass

GAME_BUILD = "24724944"
ORIGINAL_GAME_SHA256 = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
LINUX_X86_64_GAME_SHA256 = "2b40d2df538db1ceb5fa48d958c80ab730ada1e07db88a870aff01a661768b9f"
STANDARD_ACT_POOL = "standard_unlocked"
NATIVE_PROFILE_ACT_POOL = "native_profile"
ACT_POOLS = (STANDARD_ACT_POOL, NATIVE_PROFILE_ACT_POOL)


@dataclass(frozen=True, slots=True)
class RunTarget:
    """Per-run character and ascension request (None asks for the native default)."""

    character: str
    ascension: int | None
