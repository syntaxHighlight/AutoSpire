"""Native engine options, start probing, and stateless catalog helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from autospire.config import EngineConfig
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import RecipeVocabulary


@dataclass(frozen=True, slots=True)
class RunTarget:
    """Per-run character, ascension, and exploration style request (None asks for native default)."""

    character: str
    ascension: int | None
    exploration_style: int = 0


class EngineError(RuntimeError):
    """The native channel cannot make the requested transition."""


@dataclass(frozen=True, slots=True)
class EngineOptions:
    fork: Path
    repository: Path = Path(".")
    character: str = "Ironclad"
    ascension: int | None = None
    timeout: float = 120

    def __post_init__(self) -> None:
        if not self.character.strip():
            raise ValueError("engine character must be valid")
        if self.ascension is not None and (type(self.ascension) is not int or not 0 <= self.ascension <= 10):
            raise ValueError("engine ascension must be an integer from 0 through 10")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("engine timeout must be positive and finite")

    @classmethod
    def from_config(cls, engine: EngineConfig) -> Self:
        from autospire.config import EngineConfig

        if not isinstance(engine, EngineConfig):
            raise TypeError(f"Expected EngineConfig, got {type(engine).__name__}")
        return cls(
            fork=Path(engine.fork),
            character=engine.character,
            ascension=engine.ascension,
            timeout=engine.timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class EffectiveStart:
    seed: str
    character: str
    ascension: int


def probe_start(options: EngineOptions, seed: str, target: RunTarget | None = None) -> EffectiveStart:
    """Resolve the effective native opening parameters without launching a simulator."""
    character = (options.character if target is None else target.character).upper()
    if not character.startswith("CHARACTER."):
        character = "CHARACTER." + character
    ascension = (options.ascension if target is None else target.ascension) or 0
    return EffectiveStart(seed, character, int(ascension))


def critic_move_vocabulary(vocabulary: RecipeVocabulary | InstalledVocabulary) -> tuple[str, int]:
    """Identify the native critic move vocabulary deterministically without a session."""
    installed: Any = getattr(vocabulary, "message", vocabulary)
    moves = installed.plan.moves
    return hashlib.sha256("\0".join(moves).encode()).hexdigest(), len(moves)


def load_catalog(
    fork: Path,
    repository: Path = Path("."),
    *,
    overrides: dict[str, Any] | None = None,
) -> InstalledVocabulary:
    """Load the native definition catalog and install the vocabulary without a pool."""
    from autospire.engine.native import load_native_extension
    from autospire.engine.training_vocabulary import InstalledVocabulary

    resolved_repo = repository.resolve(strict=True)
    resolved_fork = fork if fork.is_absolute() else (resolved_repo / fork)
    resolved_fork = resolved_fork.resolve(strict=True)
    try:
        ext = load_native_extension(resolved_fork)
    except FileNotFoundError as exc:
        raise EngineError(
            f"Rust native extension not found under {resolved_fork}; build with `python3 vendor/spire-sim/tools/build_campaign.py`"
        ) from exc
    return InstalledVocabulary.load(ext, resolved_repo, resolved_fork, overrides=overrides)
