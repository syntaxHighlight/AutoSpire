"""Freeze replay vocabulary and exclusions once; verify reusable preflight results."""

from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autospire.encoding.tensors import Vocabulary
from autospire.training.data.preflight import check_source, initialize_worker, source_vocabulary

if TYPE_CHECKING:
    from autospire.training.data.input import InputOptions, InputUI


def data_fingerprint(args: InputOptions, rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(rows, sort_keys=True).encode())
    for row in rows:
        path = args.dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    digest.update(args.catalog.read_bytes())
    return digest.hexdigest()


def preflight_key(args: InputOptions, fingerprint: str) -> str:
    payload = {
        "version": 1, "data": fingerprint,
        "split_seed": args.split_seed, "validation_fraction": args.validation_fraction,
        "allow_exclusions": args.allow_vocabulary_exclusions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def restore_vocabulary(raw: dict[str, Any]) -> Vocabulary:
    return Vocabulary(
        categories={key: tuple(values) for key, values in raw["categories"].items()},
        relations=tuple(raw["relations"]), protocol=raw["protocol"],
        game_build=raw["game_build"], catalog_fingerprint=raw["catalog_fingerprint"],
    )


def preflight(args: InputOptions, partitions: dict[str, list[dict[str, Any]]],
              fingerprint: str, ui: InputUI) -> tuple[Vocabulary, dict[str, Any], str]:
    """Cache only deterministic preflight results; never cache decoded samples."""
    key = preflight_key(args, fingerprint)
    directory = Path(args.cache_directory) if args.cache_directory else args.dataset / ".cache/preflight"
    path = directory / f"{key}.json"
    split = {name: [row["run_hash"] for row in rows] for name, rows in partitions.items()}
    if args.preflight_cache and not args.rebuild_cache and path.exists():
        try:
            envelope = json.loads(path.read_text())
            result = envelope["result"]
            digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
            if envelope["key"] != key or envelope["sha256"] != digest or result["split"] != split:
                raise ValueError("cache fingerprint mismatch")
            vocabulary = restore_vocabulary(result["vocabulary"])
            if vocabulary.fingerprint() != result["vocabulary_fingerprint"]:
                raise ValueError("vocabulary fingerprint mismatch")
            # Validate counts and exclusion positions before using them to skip records.
            for name, rows in partitions.items():
                excluded_count = 0
                for row in rows:
                    indices = result["excluded_indices"][row["run_hash"]]
                    if (len(set(indices)) != len(indices)
                            or any(type(i) is not int or not 0 <= i < row["samples"] for i in indices)):
                        raise ValueError("invalid excluded sample positions")
                    excluded_count += len(indices)
                if (result["excluded_samples"][name] != excluded_count
                        or result["sample_counts"][name] != sum(r["samples"] for r in rows) - excluded_count
                        or result["sample_counts"][name] <= 0):
                    raise ValueError("invalid cached sample counts")
            if result["excluded_samples"] and not args.allow_vocabulary_exclusions:
                if any(result["excluded_samples"].values()):
                    raise ValueError("unexpected exclusions")
            ui.log("预检查缓存命中：跳过词表构建与逐样本预检查。")
            return vocabulary, result, "hit"
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            ui.log("预检查缓存损坏或不匹配，将重新构建。")

    workers = min(
        args.cache_workers or min(8, os.cpu_count() or 1),
        max(len(rows) for rows in partitions.values()),
    )
    ui.log(f"预检查使用 {workers} 个进程。")
    context = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
        ) if workers > 1 else nullcontext(None)
    )
    with context as pool:
        vocabulary, result = build_preflight(args, partitions, split, ui, pool)
    if args.preflight_cache:
        directory.mkdir(parents=True, exist_ok=True)
        envelope = {
            "key": key, "result": result,
            "sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp",
                                             delete=False) as target:
                temporary = Path(target.name)
                json.dump(envelope, target)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        ui.log("词表与预检查缓存已保存。")
    return vocabulary, result, "rebuilt" if args.preflight_cache else "disabled"


def build_preflight(args: InputOptions, partitions: dict[str, list[dict[str, Any]]],
                    split: dict[str, list[str]], ui: InputUI,
                    pool: ProcessPoolExecutor | None) -> tuple[Vocabulary, dict[str, Any]]:
    # Only compact vocabularies/statistics cross process boundaries, never samples.
    def ordered_map[T, U](function: Callable[[T], U], tasks: Iterable[T]) -> Iterable[U]:
        return pool.map(function, tasks) if pool is not None else map(function, tasks)

    categories: collections.defaultdict[str, set[str]] = collections.defaultdict(set)
    relations: set[str] = set()
    rows = partitions["train"]
    ui.stage("构建训练词表", sum(row["samples"] for row in rows))
    for row, partial in zip(rows, ordered_map(
        source_vocabulary, ((args.dataset, row) for row in rows),
    ), strict=True):
        for field, values in partial.categories.items():
            categories[field].update(values)
        relations.update(partial.relations)
        ui.update(advance=row["samples"])
    vocabulary = Vocabulary(
        {field: tuple(sorted(values)) for field, values in categories.items()},
        tuple(sorted(relations)),
    ).with_catalog(json.loads(args.catalog.read_text()))
    result: dict[str, Any] = {
        "split": split, "vocabulary": asdict(vocabulary),
        "vocabulary_fingerprint": vocabulary.fingerprint(),
        "sample_counts": {}, "excluded_samples": {}, "exclusions": {}, "excluded_indices": {},
    }
    errors: collections.Counter[str] = collections.Counter()
    for name, rows in partitions.items():
        accepted = excluded = 0
        ui.stage(f"校验 {name}", sum(row["samples"] for row in rows))
        tasks = ((args.dataset, row, vocabulary, args.allow_vocabulary_exclusions) for row in rows)
        for row, stats in zip(rows, ordered_map(check_source, tasks), strict=True):
            ui.update(advance=stats["accepted"] + stats["excluded"])
            accepted += stats["accepted"]
            excluded += stats["excluded"]
            errors.update({name + ": " + error: n for error, n in stats["errors"].items()})
            result["excluded_indices"][row["run_hash"]] = stats.get("excluded_indices", [])
        result["sample_counts"][name] = accepted
        result["excluded_samples"][name] = excluded
    result["exclusions"] = dict(errors)
    if any(count == 0 for count in result["sample_counts"].values()):
        raise ValueError(f"Empty partition after frozen-vocabulary filtering: {errors}")
    return vocabulary, result
