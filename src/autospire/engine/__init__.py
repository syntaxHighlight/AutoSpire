"""Native engine sessions, transport, and definition data."""

from dataclasses import dataclass

GAME_BUILD = "24724944"
STANDARD_ACT_POOL = "standard_unlocked"


@dataclass(frozen=True, slots=True)
class RunTarget:
    """Per-run character and ascension request (None asks for the native default)."""

    character: str
    ascension: int | None
