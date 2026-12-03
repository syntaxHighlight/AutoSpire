"""Native run identity, outcomes, and scoring shared by collection and replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from autospire.identity import canonical_json, content_id, digest_bytes, is_content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import NativeMilestones
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION

GAME_BUILD = "24724944"
ORIGINAL_GAME_SHA256 = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
CATALOG_FILENAME = "catalog.json"
FRESH_PROCESS = "new_process_os_cache_uncontrolled"
REUSED_PROCESS = "reused_process"
OBSERVATION_WIRE = "autospire-observation-v5"
MAX_SAFE_COUNT = 2**53 - 1


class LiveArchiveError(ValueError):
    """An archive or trajectory violates the current evidence contract."""


class ArchiveScoreTarget(StrEnum):
    REMAINING_PROGRESS = "remaining-progress-v1"
    VICTORY_BINARY = "victory-binary-v1"


def _string(value: JSONValue, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise LiveArchiveError(f"{name} must be a nonempty string")
    return value


def _count(value: JSONValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    if not 0 <= value <= MAX_SAFE_COUNT or int(value) != value:
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    return int(value)


def _id(value: JSONValue, name: str) -> str:
    result = _string(value, name)
    if not is_content_id(result):
        raise LiveArchiveError(f"{name} must be a lowercase SHA-256 digest")
    return result


@dataclass(frozen=True, slots=True)
class LiveArchiveIdentity:
    run_id: str
    engine_sha256: str
    game_sha256: str
    seed: str
    character: str
    ascension: int
    act_pool: str
    locale: str
    progress_profile: JSONObject
    startup: str = FRESH_PROCESS
    crystal_cache_sha256: str | None = None
    policy_id: str | None = None
    rng_mode: str = field(default=EXACT_RNG_MODE, kw_only=True)
    rng_implementation: str = field(default=NATIVE_RNG_IMPLEMENTATION, kw_only=True)
    start_id: str = field(init=False)

    def __post_init__(self) -> None:
        for field_name in ("run_id", "seed", "character", "locale", "rng_mode", "rng_implementation"):
            _string(getattr(self, field_name), field_name)
        _id(self.engine_sha256, "engine SHA-256")
        _id(self.game_sha256, "game SHA-256")
        if not 0 <= _count(self.ascension, "ascension") <= 10:
            raise LiveArchiveError("ascension exceeds the native range")
        if self.act_pool not in ("legacy_default", "standard_unlocked", "native_profile"):
            raise LiveArchiveError("unknown native act pool")
        if self.startup not in (FRESH_PROCESS, REUSED_PROCESS):
            raise LiveArchiveError("unknown native startup mode")
        profile = self.progress_profile
        if profile.get("source") == "native_progress_copy" and profile.keys() == {"source", "sha256"}:
            _id(profile["sha256"], "progress profile SHA-256")
        elif profile != {"source": "isolated_default"}:
            raise LiveArchiveError("invalid starting progress profile")
        if self.crystal_cache_sha256 is not None:
            _id(self.crystal_cache_sha256, "crystal cache SHA-256")
        if self.policy_id is not None:
            _string(self.policy_id, "policy ID")
        object.__setattr__(self, "start_id", content_id("cli_start", self.start_fields()))

    def start_fields(self) -> JSONObject:
        return {
            "game": self.game_sha256, "engine": self.engine_sha256, "seed": self.seed,
            "character": self.character, "ascension": self.ascension, "act_pool": self.act_pool,
            "locale": self.locale, "progress_profile": self.progress_profile,
            "rng_mode": self.rng_mode, "rng_implementation": self.rng_implementation,
        }

    def publication_id(self, catalog_id: str) -> str:
        _id(catalog_id, "catalog ID")
        return digest_bytes(canonical_json([
            self.engine_sha256, self.game_sha256, OBSERVATION_WIRE,
            self.locale, self.act_pool, catalog_id, self.crystal_cache_sha256,
        ]))


@dataclass(frozen=True, slots=True)
class ArchiveOutcome:
    result: str
    source: str

    @property
    def victory_score(self) -> int:
        return int(self.result == "victory")

    def to_json(self) -> JSONObject:
        return {"result": self.result, "outcome_source": self.source}


def native_score(
    target: ArchiveScoreTarget | str, outcome: ArchiveOutcome, progress: NativeMilestones | None, ascension: int,
) -> float | None:
    if ArchiveScoreTarget(target) == ArchiveScoreTarget.VICTORY_BINARY:
        return float(outcome.victory_score)
    if progress is None:
        return None
    if any(count > limit for count, limit in zip(
        progress.bosses_by_act, (1, 1, 2 if ascension == 10 else 1), strict=True,
    )):
        raise LiveArchiveError("progress exceeds the available native boss victories")
    return native_progress_score(progress)


def native_progress_score(progress: NativeMilestones) -> float:
    points = sum(
        act * (floors + 10 * bosses)
        for act, (floors, bosses) in enumerate(zip(progress.floors_by_act, progress.bosses_by_act, strict=True), 1)
    )
    return points / 191
