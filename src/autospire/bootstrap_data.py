"""Architecture-agnostic offline soft-label bootstrap dataset (autospire-bootstrap-v2)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, normalize_character_name
from autospire.engine.rollout import NativeRollout
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, json_object, load_json, write_json
from autospire.recipes import RecipeVocabulary
from autospire.rollouts.native_steps import RecipeEpisode, materialize_completed_slot
from autospire.storage import S3Backend

BOOTSTRAP_FORMAT = "autospire-bootstrap-v2"
BOOTSTRAP_SIM_VERSION = "v0.115.0"
BOOTSTRAP_RNG_MODE = "exact"

_OUTCOME_CODES: dict[str, int] = {"victory": 1, "defeat": 2}
_CODE_TO_OUTCOME: dict[int, str] = {v: k for k, v in _OUTCOME_CODES.items()}


class BootstrapError(RuntimeError):
    """Raised when an offline bootstrap dataset is malformed or incompatible."""


class BootstrapReplayError(BootstrapError):
    """Raised when deterministic Rust replay diverges from a bootstrap shard."""


@dataclass(frozen=True, slots=True)
class BootstrapShard:
    """Compact, architecture-independent soft-label trajectories for one shard."""

    seeds: tuple[str, ...]
    characters: tuple[str, ...]
    ascensions: NDArray[np.int16]
    outcomes: tuple[str, ...]
    cleared_act3_first_boss: NDArray[np.bool_]
    step_starts: NDArray[np.int64]
    chosen_ordinal: NDArray[np.uint16]
    action_counts: NDArray[np.uint16]
    log_probs: NDArray[np.float16]
    logp_starts: NDArray[np.int64] = field(init=False)

    def __post_init__(self) -> None:
        n_ep = len(self.seeds)
        if len(self.characters) != n_ep or len(self.outcomes) != n_ep:
            raise BootstrapError("Episode metadata lengths must match seeds")
        if self.ascensions.shape != (n_ep,) or self.cleared_act3_first_boss.shape != (n_ep,):
            raise BootstrapError("Episode array shapes must match seeds")
        if self.step_starts.shape != (n_ep + 1,) or int(self.step_starts[0]) != 0:
            raise BootstrapError("step_starts must have length E+1 starting at 0")
        if n_ep and bool(np.any(np.diff(self.step_starts) < 0)):
            raise BootstrapError("step_starts must be monotonically non-decreasing")
        n_steps = int(self.step_starts[-1])
        if self.chosen_ordinal.shape != (n_steps,) or self.action_counts.shape != (n_steps,):
            raise BootstrapError("Step array shapes must match total step count")
        if n_steps:
            if bool(np.any(self.action_counts == 0)):
                raise BootstrapError("action_counts must be strictly positive")
            if bool(np.any(self.chosen_ordinal >= self.action_counts)):
                raise BootstrapError("chosen_ordinal must be strictly less than action_counts")
        logp_starts = np.empty(n_steps + 1, dtype=np.int64)
        logp_starts[0] = 0
        np.cumsum(self.action_counts, dtype=np.int64, out=logp_starts[1:])
        object.__setattr__(self, "logp_starts", logp_starts)
        total_actions = int(logp_starts[-1])
        if self.log_probs.shape != (total_actions,):
            raise BootstrapError("log_probs length must match logp_starts[-1]")
        if total_actions and not bool(np.isfinite(self.log_probs).all()):
            raise BootstrapError("log_probs must be finite")
        for outcome in self.outcomes:
            if outcome not in _OUTCOME_CODES:
                raise BootstrapError(f"Unsupported bootstrap episode outcome: {outcome!r}")

    @property
    def episode_count(self) -> int:
        return len(self.seeds)

    @property
    def decision_count(self) -> int:
        return int(self.step_starts[-1])


def _json_int(value: JSONValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BootstrapError(f"Expected integer for {label}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class BootstrapShardMeta:
    file: str
    episodes: int
    decisions: int
    sha256: str
    bytes: int

    def to_json(self) -> JSONObject:
        return {
            "file": self.file,
            "episodes": self.episodes,
            "decisions": self.decisions,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }

    @classmethod
    def from_json(cls, raw: JSONObject) -> BootstrapShardMeta:
        return cls(
            file=str(raw["file"]),
            episodes=_json_int(raw["episodes"], "shard.episodes"),
            decisions=_json_int(raw["decisions"], "shard.decisions"),
            sha256=str(raw["sha256"]),
            bytes=_json_int(raw["bytes"], "shard.bytes"),
        )


@dataclass(frozen=True, slots=True)
class BootstrapManifest:
    format: str
    sim_version: str
    rng_mode: str
    teacher_source: str
    teacher_round: int
    greedy: bool
    characters: tuple[str, ...]
    ascensions: tuple[int, ...]
    episodes: int
    decisions: int
    shards: tuple[BootstrapShardMeta, ...]

    def __post_init__(self) -> None:
        if self.format != BOOTSTRAP_FORMAT:
            raise BootstrapError(f"Unsupported bootstrap format {self.format!r} (expected {BOOTSTRAP_FORMAT!r})")
        if self.rng_mode != BOOTSTRAP_RNG_MODE:
            raise BootstrapError(f"Unsupported bootstrap rng_mode {self.rng_mode!r} (expected {BOOTSTRAP_RNG_MODE!r})")
        if not self.teacher_source.strip() or self.teacher_round < 0:
            raise BootstrapError("Bootstrap manifest must identify the teacher source")

    def to_json(self) -> JSONObject:
        return {
            "format": self.format,
            "sim_version": self.sim_version,
            "rng_mode": self.rng_mode,
            "teacher_source": self.teacher_source,
            "teacher_round": self.teacher_round,
            "greedy": self.greedy,
            "characters": list(self.characters),
            "ascensions": list(self.ascensions),
            "episodes": self.episodes,
            "decisions": self.decisions,
            "shards": [shard.to_json() for shard in self.shards],
        }

    @classmethod
    def from_json(cls, raw: JSONObject) -> BootstrapManifest:
        shards_raw = raw.get("shards")
        if not isinstance(shards_raw, list):
            raise BootstrapError("Bootstrap manifest shards must be a list")
        chars_raw = raw.get("characters")
        ascs_raw = raw.get("ascensions")
        if not isinstance(chars_raw, list) or not isinstance(ascs_raw, list):
            raise BootstrapError("Bootstrap manifest characters/ascensions must be lists")
        teacher_source = raw.get("teacher_source")
        if not isinstance(teacher_source, str):
            raise BootstrapError("Bootstrap manifest must identify the teacher source")
        return cls(
            format=str(raw.get("format", "")),
            sim_version=str(raw.get("sim_version", "")),
            rng_mode=str(raw.get("rng_mode", "")),
            teacher_source=teacher_source,
            teacher_round=_json_int(raw["teacher_round"], "teacher_round"),
            greedy=bool(raw.get("greedy", False)),
            characters=tuple(normalize_character_name(str(c)) for c in chars_raw),
            ascensions=tuple(_json_int(a, "ascension") for a in ascs_raw),
            episodes=_json_int(raw["episodes"], "episodes"),
            decisions=_json_int(raw["decisions"], "decisions"),
            shards=tuple(BootstrapShardMeta.from_json(json_object(s, "shard")) for s in shards_raw),
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bootstrap_shard(path: Path, shard: BootstrapShard) -> BootstrapShardMeta:
    """Atomically write a compressed `.npz` bootstrap shard and return its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    outcome_codes = np.asarray([_OUTCOME_CODES[o] for o in shard.outcomes], dtype=np.uint8)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.npz", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            format=np.asarray(BOOTSTRAP_FORMAT),
            seeds=np.asarray(shard.seeds, dtype=str),
            characters=np.asarray(shard.characters, dtype=str),
            ascensions=shard.ascensions.astype(np.int16, copy=False),
            outcomes=outcome_codes,
            cleared_act3_first_boss=shard.cleared_act3_first_boss.astype(np.bool_, copy=False),
            step_starts=shard.step_starts.astype(np.int64, copy=False),
            chosen_ordinal=shard.chosen_ordinal.astype(np.uint16, copy=False),
            action_counts=shard.action_counts.astype(np.uint16, copy=False),
            log_probs=shard.log_probs.astype(np.float16, copy=False),
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return BootstrapShardMeta(
        file=path.name,
        episodes=shard.episode_count,
        decisions=shard.decision_count,
        sha256=_sha256_file(path),
        bytes=path.stat().st_size,
    )


def read_bootstrap_shard(path: Path, *, expected_sha256: str | None = None) -> BootstrapShard:
    """Load and validate a `.npz` bootstrap shard, verifying sha256 if provided."""
    if not path.is_file():
        raise BootstrapError(f"Bootstrap shard not found: {path}")
    if expected_sha256 is not None:
        actual = _sha256_file(path)
        if actual != expected_sha256:
            raise BootstrapError(f"Bootstrap shard checksum mismatch for {path.name}: {actual} != {expected_sha256}")
    with np.load(path, allow_pickle=False) as z:
        fmt = str(z["format"].item())
        if fmt != BOOTSTRAP_FORMAT:
            raise BootstrapError(f"Unsupported shard format {fmt!r} in {path.name}")
        outcomes_raw = z["outcomes"].astype(np.uint8, copy=False)
        try:
            outcomes = tuple(_CODE_TO_OUTCOME[int(c)] for c in outcomes_raw.tolist())
        except KeyError as exc:
            raise BootstrapError(f"Unknown outcome code {exc.args[0]} in {path.name}") from exc
        return BootstrapShard(
            seeds=tuple(str(s) for s in z["seeds"].tolist()),
            characters=tuple(normalize_character_name(str(c)) for c in z["characters"].tolist()),
            ascensions=np.asarray(z["ascensions"], dtype=np.int16),
            outcomes=outcomes,
            cleared_act3_first_boss=np.asarray(z["cleared_act3_first_boss"], dtype=np.bool_),
            step_starts=np.asarray(z["step_starts"], dtype=np.int64),
            chosen_ordinal=np.asarray(z["chosen_ordinal"], dtype=np.uint16),
            action_counts=np.asarray(z["action_counts"], dtype=np.uint16),
            log_probs=np.asarray(z["log_probs"], dtype=np.float16),
        )


def write_bootstrap_manifest(directory: Path, manifest: BootstrapManifest) -> Path:
    path = directory / "manifest.json"
    write_json(path, manifest.to_json())
    return path


def read_bootstrap_manifest(directory: Path, *, expected_sim_version: str | None = BOOTSTRAP_SIM_VERSION) -> BootstrapManifest:
    path = directory / "manifest.json"
    if not path.is_file():
        raise BootstrapError(f"Bootstrap manifest not found: {path}")
    manifest = BootstrapManifest.from_json(json_object(load_json(path.read_text(encoding="utf-8")), "bootstrap manifest"))
    if expected_sim_version is not None and manifest.sim_version != expected_sim_version:
        raise BootstrapError(
            f"Bootstrap sim_version mismatch: dataset has {manifest.sim_version!r}, expected {expected_sim_version!r}"
        )
    return manifest


def bootstrap_s3_prefix(name: str) -> str:
    cleaned = name.strip().strip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise BootstrapError(f"Invalid bootstrap dataset name: {name!r}")
    return f"bootstrap/{cleaned}"


def download_bootstrap_dataset(
    store: S3Backend, name: str, local_dir: Path, *, expected_sim_version: str | None = BOOTSTRAP_SIM_VERSION,
) -> BootstrapManifest:
    """Download manifest and missing/mismatched shards from S3 into local_dir."""
    prefix = bootstrap_s3_prefix(name)
    local_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = store.read_bytes(f"{prefix}/manifest.json")
    manifest = BootstrapManifest.from_json(json_object(json.loads(manifest_bytes), "bootstrap manifest"))
    if expected_sim_version is not None and manifest.sim_version != expected_sim_version:
        raise BootstrapError(
            f"Bootstrap sim_version mismatch: dataset has {manifest.sim_version!r}, expected {expected_sim_version!r}"
        )
    to_download: list[tuple[str, Path]] = []
    for meta in manifest.shards:
        dest = local_dir / meta.file
        if dest.is_file() and _sha256_file(dest) == meta.sha256:
            continue
        to_download.append((f"{prefix}/{meta.file}", dest))
    if to_download:
        store.download_files(to_download)
    write_bootstrap_manifest(local_dir, manifest)
    return manifest


def replay_bootstrap_shard(
    shard: BootstrapShard,
    vocabulary: RecipeVocabulary,
    *,
    scene_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    record_steps: bool = False,
    privileged: bool = False,
    timeout_seconds: float = 120.0,
    max_steps: int = 1500,
    workers: int | None = None,
    concurrency: int | None = None,
) -> list[RecipeEpisode | None]:
    """Deterministically replay a bootstrap shard in Rust and Fail-Fast verify every step."""
    n_ep = shard.episode_count
    if n_ep == 0:
        return []
    eff_workers = host_workers().rust if workers is None else max(1, workers)
    eff_capacity = min(n_ep, max(1, concurrency if concurrency is not None else min(64, n_ep)))
    run_ids = [f"BS-{i:05d}-{uuid.uuid4().hex[:8].upper()}" for i in range(n_ep)]
    run_id_to_idx = {rid: i for i, rid in enumerate(run_ids)}
    starts = [
        (
            shard.characters[i],
            shard.seeds[i],
            int(shard.ascensions[i]),
            run_ids[i],
            0,
            i + 1,
            record_steps,
            False,
        )
        for i in range(n_ep)
    ]
    engine = NativeRollout.new_batched(
        vocabulary.message,
        starts,
        workers=eff_workers,
        privileged=privileged,
        timeout_ms=max(1, int(timeout_seconds * 1000)),
        max_steps=max_steps,
        retries=0,
        capacity=eff_capacity,
        scene_depth=scene_depth,
    )
    cursors: dict[int, int] = {}
    results: list[RecipeEpisode | None] = [None] * n_ep
    completed_count = 0

    def _handle_ended(ended: Sequence[Any]) -> None:
        nonlocal completed_count
        for slot in ended:
            ep_idx = run_id_to_idx[slot.run_id]
            expected_steps = int(shard.step_starts[ep_idx + 1] - shard.step_starts[ep_idx])
            replayed_steps = cursors.pop(ep_idx, 0)
            if slot.failure is not None:
                raise BootstrapReplayError(
                    f"Episode {ep_idx} ({shard.characters[ep_idx]} {shard.seeds[ep_idx]} A{int(shard.ascensions[ep_idx])}) "
                    f"failed during replay: {slot.failure}"
                )
            if replayed_steps != expected_steps:
                raise BootstrapReplayError(
                    f"Episode {ep_idx} step count mismatch: replayed {replayed_steps}, expected {expected_steps}"
                )
            if slot.victory is None:
                raise BootstrapReplayError(f"Episode {ep_idx} ended without terminal victory flag")
            actual_outcome = "victory" if bool(slot.victory) else "defeat"
            expected_outcome = shard.outcomes[ep_idx]
            if actual_outcome != expected_outcome:
                raise BootstrapReplayError(
                    f"Episode {ep_idx} outcome mismatch: replayed {actual_outcome!r}, expected {expected_outcome!r}"
                )
            actual_boss3 = bool(slot.cleared_act3_first_boss)
            expected_boss3 = bool(shard.cleared_act3_first_boss[ep_idx])
            if actual_boss3 != expected_boss3:
                raise BootstrapReplayError(
                    f"Episode {ep_idx} cleared_act3_first_boss mismatch: replayed {actual_boss3}, expected {expected_boss3}"
                )
            if record_steps:
                attempt = materialize_completed_slot(
                    slot,
                    engine=engine,
                    policy_id="bootstrap-replay",
                    privileged=privileged,
                    audit=False,
                    diagnostic=False,
                    scene_depth=scene_depth,
                )
                results[ep_idx] = attempt.run
            completed_count += 1

    try:
        while True:
            batch, ended, done = engine.take_batch(eff_capacity, 1, 1 << 30, 0)
            if ended:
                _handle_ended(ended)
            if batch is None:
                if done:
                    break
                continue
            slots = batch.slots
            run_id_batch = batch.run_ids
            counts = batch.action_counts
            ordinals: list[int] = []
            logps: list[float] | None = [] if record_steps else None
            for rid, count in zip(run_id_batch, counts, strict=True):
                ep_idx = run_id_to_idx[rid]
                pos = cursors.get(ep_idx, 0)
                start = int(shard.step_starts[ep_idx])
                stop = int(shard.step_starts[ep_idx + 1])
                if start + pos >= stop:
                    raise BootstrapReplayError(
                        f"Episode {ep_idx} exceeded recorded step count {stop - start} during replay"
                    )
                global_idx = start + pos
                expected_k = int(shard.action_counts[global_idx])
                if int(count) != expected_k:
                    raise BootstrapReplayError(
                        f"Episode {ep_idx} step {pos} legal action count mismatch: "
                        f"replayed {int(count)}, expected {expected_k}"
                    )
                chosen = int(shard.chosen_ordinal[global_idx])
                if chosen >= int(count):
                    raise BootstrapReplayError(
                        f"Episode {ep_idx} step {pos} chosen_ordinal {chosen} >= legal count {int(count)}"
                    )
                ordinals.append(chosen)
                if logps is not None:
                    lp_off = int(shard.logp_starts[global_idx]) + chosen
                    logps.append(float(shard.log_probs[lp_off]))
                cursors[ep_idx] = pos + 1
            engine.submit_batch(slots, ordinals, logps, None)
    finally:
        engine.close()

    if completed_count != n_ep:
        raise BootstrapReplayError(f"Replay ended prematurely: completed {completed_count}/{n_ep} episodes")
    return results
