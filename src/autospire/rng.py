"""Identity of the original game's gameplay random streams."""

from typing import Literal

EXACT_RNG_MODE = "exact"
NATIVE_RNG_IMPLEMENTATION = "native_v1"


def require_rng_mode(mode: object) -> Literal["exact"]:
    if mode != EXACT_RNG_MODE:
        raise ValueError(f"Unsupported RNG mode: {mode!r}")
    return EXACT_RNG_MODE
