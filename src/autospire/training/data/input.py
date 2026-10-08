"""Prepared replay input owns the split and all passes over accepted source records."""

import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol, Self

from autospire.encoding.tensors import Vocabulary
from autospire.training.data import cache
from autospire.training.data.preflight import Sample, read_records, read_samples
from autospire.training.data.streams import GlobalShuffle, IndexedSamples, ResumableShuffle


class InputUI(Protocol):
    def stage(self, label: str, total: float | None = None, completed: float = 0) -> None: ...
    def log(self, message: str) -> None: ...
    def update(self, completed: float | None = None, *, advance: float | None = None) -> None: ...
    def track[T](self, source: Iterable[T], label: str,
                 total: float | None = None) -> Iterator[T]: ...

@dataclass(frozen=True)
class InputOptions:
    dataset: Path
    split_seed: int = 42
    validation_fraction: float = 0.2
    allow_vocabulary_exclusions: bool = False
    cache_directory: str = ""
    preflight_cache: bool = True
    rebuild_cache: bool = False
    cache_workers: int = 0
    shuffle_mode: str = "buffered"
    shuffle_buffer: int = 256
    seed: int = 42
    catalog: Path = Path("data/catalog-24724944.json")

    def __post_init__(self) -> None:
        if self.shuffle_mode not in ("buffered", "global"):
            raise ValueError("shuffle_mode must be buffered or global")
        if self.shuffle_buffer < 1:
            raise ValueError("shuffle buffer must be positive")
        if self.cache_workers < 0:
            raise ValueError("cache_workers must be nonnegative")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")

    @classmethod
    def from_args(cls, args: Any) -> Self:
        return cls(**{name: getattr(args, name) for name in cls.__dataclass_fields__
                      if name != "catalog"})


def split_runs(rows: list[dict[str, Any]], seed: int = 42,
               validation_fraction: float = 0.2) -> tuple[set[str], int]:
    """Connected components prevent shared player OR seed crossing the split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    groups: list[tuple[set[tuple[str, str]], list[str]]] = []
    for row in rows:
        keys = {("player", row["player_group"]), ("seed", row["seed_hash"])}
        members = [row["run_hash"]]
        separate = []
        for group_keys, group_members in groups:
            if keys & group_keys:
                keys |= group_keys
                members += group_members
            else:
                separate.append((group_keys, group_members))
        # Existing components are disjoint, so one pass suffices.
        groups = separate + [(keys, members)]
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Need at least two independent player/seed groups")
    count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation = {run for _, members in groups[:count] for run in members}
    return validation, len(groups)


def eligible_rows(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r for r in summaries if r["samples"] and not r.get("excluded")]
    if any(r.get("replay_eligibility_version") != 1 for r in rows):
        raise ValueError("Reconvert dataset: whole-run console/missing-start screening required")
    return rows

@dataclass
class TrainingInput:
    """A single prepared input owns every subsequent pass over replay records."""

    options: InputOptions
    rows: list[dict[str, Any]]
    partitions: dict[str, list[dict[str, Any]]]
    fingerprint: str
    group_count: int
    vocabulary: Vocabulary
    prepared: dict[str, Any]
    cache_status: str
    indexed: IndexedSamples | None

    @classmethod
    def prepare(cls, options: InputOptions, ui: InputUI, sample_file: BinaryIO,
                checkpoint_fingerprint: str | None = None) -> Self:
        ui.stage("读取元数据与核对数据哈希")
        rows = eligible_rows(json.loads((options.dataset / "conversion-summary.json").read_text()))
        fingerprint = cache.data_fingerprint(options, rows)
        if checkpoint_fingerprint is not None and checkpoint_fingerprint != fingerprint:
            raise ValueError("Dataset or catalog changed since checkpoint")
        validation, group_count = split_runs(rows, options.split_seed, options.validation_fraction)
        partitions = {
            name: [row for row in rows if (row["run_hash"] in validation) == (name == "validation")]
            for name in ("train", "validation")
        }
        vocabulary, prepared, cache_status = cache.preflight(options, partitions, fingerprint, ui)
        indexed = None
        if options.shuffle_mode == "global":
            indexed = IndexedSamples(sample_file, ui.track(
                read_records(options.dataset, partitions["train"], prepared["excluded_indices"]),
                "建立全局乱序索引", prepared["sample_counts"]["train"],
            ))
            if len(indexed) != prepared["sample_counts"]["train"]:
                raise ValueError("Indexed training sample count mismatch")
            ui.log(f"全局乱序就绪：{len(indexed)} 个样本，每轮独立排列。")
        return cls(options, rows, partitions, fingerprint, group_count,
                   vocabulary, prepared, cache_status, indexed)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.prepared["sample_counts"])

    def report_metadata(self) -> dict[str, Any]:
        return {
            "usable_runs": len(self.rows), "independent_groups": self.group_count,
            "split_runs": self.prepared["split"], "samples": self.counts,
            "preflight_cache": self.cache_status, "excluded": self.prepared["exclusions"],
            "excluded_samples": self.prepared["excluded_samples"],
        }

    def records(self, name: str) -> Iterator[tuple[int, bytes]]:
        return read_records(self.options.dataset, self.partitions[name],
                            self.prepared["excluded_indices"])

    def samples(self, name: str, epoch: int | None = None,
                state: dict[str, Any] | None = None) -> Iterator[Sample]:
        if epoch is None:
            if state is not None:
                raise ValueError("Shuffle checkpoint requires a training epoch")
            return read_samples(self.options.dataset, self.partitions[name],
                                self.prepared["excluded_indices"])
        if name != "train":
            raise ValueError("Only the training partition can be shuffled")
        rng = random.Random(self.options.seed + epoch)
        if self.indexed is not None:
            return GlobalShuffle(self.indexed, rng, state)
        rows = list(self.partitions[name])
        rng.shuffle(rows)
        stream = read_samples(self.options.dataset, rows, self.prepared["excluded_indices"])
        return ResumableShuffle(stream, self.options.shuffle_buffer, rng, state)
