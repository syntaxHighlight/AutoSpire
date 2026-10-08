"""Streaming sample decoding and per-source preflight work for spawned workers."""

import collections
import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from autospire.encoding.tensors import Vocabulary, collate
from autospire.game.actions import ActionSpace
from autospire.game.observation import Observation, ObservationAdapter

Sample = tuple[Observation, ActionSpace, tuple[str, ...]]


def read_records(
    dataset: Path, rows: list[dict[str, Any]],
    excluded: dict[str, list[int]] | None = None,
) -> Iterator[tuple[int, bytes]]:
    """Yield raw records with their source ascension, preserving exclusion indices."""
    for row in rows:
        path = dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz")
        with gzip.open(path, "rb") as source:
            count = 0
            skipped = set((excluded or {}).get(row["run_hash"], ()))
            for line in source:
                index = count
                count += 1
                if index in skipped:
                    continue
                yield row["ascension"], line
            if count != row["samples"]:
                raise ValueError(f"Sample count mismatch for {row['run_hash']}")


def decode_record(ascension: int, line: bytes) -> Sample:
    sample = json.loads(line)
    adapter = ObservationAdapter(game_build="24724944", ascension=ascension)
    observation = adapter.encode(sample["observation"])
    space = ActionSpace.from_response(sample["observation"])
    action = tuple(sample["action"])
    space.command(action, revision=space.revision)
    return observation, space, action


def read_samples(
    dataset: Path, rows: list[dict[str, Any]],
    excluded: dict[str, list[int]] | None = None,
) -> Iterator[Sample]:
    """Reopen compressed sources per pass; retain only the current decoded sample."""
    for ascension, line in read_records(dataset, rows, excluded):
        yield decode_record(ascension, line)


def iter_covered_samples(
    samples: Iterable[Sample], vocabulary: Vocabulary, *, allow_exclusions: bool = False,
    stats: dict[str, Any] | None = None,
) -> Iterator[Sample]:
    """Stream strict coverage checks, optionally accumulating preflight statistics."""
    for index, sample in enumerate(samples):
        missing = vocabulary.missing_categories(sample[0])
        if missing:
            errors = collections.Counter(
                f"unknown category: {field}:{value}" for field, value in missing
            )
            if not allow_exclusions:
                raise ValueError(
                    "Frozen vocabulary does not cover the dataset; fix the catalogue or "
                    "explicitly use --allow-vocabulary-exclusions: "
                    + json.dumps(dict(errors), sort_keys=True)
                )
            if stats is not None:
                stats["excluded"] += 1
                stats.setdefault("excluded_indices", []).append(index)
                stats["errors"].update(errors)
        else:
            # Also reject malformed numeric fields and unknown relations.
            collate([sample[0]], vocabulary)
            if stats is not None:
                stats["accepted"] += 1
            yield sample


def initialize_worker() -> None:
    # Parallelism is across sources; avoid a Torch thread pool in every worker.
    torch.set_num_threads(1)


def source_vocabulary(task: tuple[Path, dict[str, Any]]) -> Vocabulary:
    dataset, row = task
    return Vocabulary.from_observations(sample[0] for sample in read_samples(dataset, [row]))


def check_source(task: tuple[Path, dict[str, Any], Vocabulary, bool]) -> dict[str, Any]:
    dataset, row, vocabulary, allow_exclusions = task
    stats: dict[str, Any] = {"accepted": 0, "excluded": 0, "errors": collections.Counter()}
    for _ in iter_covered_samples(
        read_samples(dataset, [row]), vocabulary,
        allow_exclusions=allow_exclusions, stats=stats,
    ):
        pass
    return stats
