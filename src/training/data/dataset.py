"""Ordered, content-bound native execution records for history training."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.trace_input import PolicyStep, TraceStep, scene_reference_table
from training.data.cache import (
    CachedTrajectories,
    CacheEntry,
    _certify_step,
    identity,
    merged_vocabulary,
    preprocessing_version,
    read_index,
    verify_entry,
    write_index,
    write_trajectory,
)
from training.data.splitting import partition_manifest, partition_runs


class NoDecisionTrajectory(ValueError):
    """A valid retained trajectory contains no policy decision actions."""


@dataclass(frozen=True)
class TraceDataset:
    trajectories: Sequence[tuple[PolicyStep, ...]]
    train: tuple[int, ...]
    validation: tuple[int, ...]
    vocabulary: Vocabulary
    fingerprint: str
    trace_lengths: tuple[int, ...] | None = None
    partition: dict[str, Any] | None = None

    @classmethod
    def prepare(cls, directory: Path, *, boundary: Callable[[dict[str, Any], int], str],
                admission: Callable[[dict[str, Any], list[dict[str, Any]]], bytes] | None = None,
                measurement_only: bool = False, cache_directory: Path | None = None,
                validation_version: str | None = None, validation_fraction: float = 0.0,
                split_seed: int = 42,
                on_progress: Callable[[int, int], None] | None = None) -> 'TraceDataset':
        if admission is None and not measurement_only:
            raise ValueError('source screening validator required for training')
        manifest_bytes = (directory / 'trace-manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get('format') != 'autospire-traces-v1':
            raise ValueError('ordered native execution trace manifest required')
        if manifest.get('training_eligible') is False and not measurement_only:
            raise ValueError('dataset is not eligible for training')
        rows = manifest['runs']
        if len({r['run_hash'] for r in rows}) != len(rows):
            raise ValueError('duplicate trace source')
        if any(not isinstance(r.get(key), str) or not r[key]
               for r in rows for key in ('run_hash', 'seed_hash')):
            raise ValueError('trace source/seed identity is required')
        if any(r.get('player_group') is not None and
               (not isinstance(r['player_group'], str) or not r['player_group']) for r in rows):
            raise ValueError('invalid trace player identity')
        digest = hashlib.sha256(manifest_bytes)
        cache_directory = cache_directory if cache_directory is not None else directory / '.trace-cache'
        cache_directory.mkdir(parents=True, exist_ok=True)
        cached = read_index(cache_directory)
        versions = preprocessing_version()
        entries: list[CacheEntry] = []
        def prepare_entry(row: dict[str, Any]) -> CacheEntry:
            try:
                content = (directory / row['records']).read_bytes()
                if hashlib.sha256(content).hexdigest() != row['sha256']:
                    raise ValueError('trace records content hash mismatch')
                records = json.loads(content)
                if not isinstance(records, list) or any(not isinstance(record, dict)
                                                         for record in records):
                    raise ValueError('native records must be a JSON array of objects')
                evidence = b'' if admission is None else admission(row, records)
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f'trajectory {row["run_hash"]}: {error}') from error
            digest.update(content)
            digest.update(evidence)
            key = identity(row, evidence, versions, measurement_only=measurement_only,
                           validation_version=validation_version)
            entry = cached.get(key)
            if entry is not None and validation_version is not None:
                verify_entry(cache_directory, entry)
                return entry
            steps, orders = _validated_steps(row, records, boundary)
            if entry is None:
                entry = write_trajectory(cache_directory, key, row['run_hash'], steps, orders)
            else:
                verify_entry(cache_directory, entry)
            return entry

        if on_progress is not None:
            on_progress(0, len(rows))
        for completed, row in enumerate(rows, start=1):
            entries.append(prepare_entry(row))
            if on_progress is not None:
                on_progress(completed, len(rows))
        write_index(cache_directory, entries)
        vocabulary = merged_vocabulary(entries)
        train, validation = partition_runs(rows, validation_fraction=validation_fraction, seed=split_seed)
        partition = partition_manifest(rows, train, validation,
                                       validation_fraction=validation_fraction, seed=split_seed)
        return cls(CachedTrajectories(cache_directory, tuple(entries)),
                   train, validation, vocabulary, digest.hexdigest(), partition=partition)


def _validated_steps(row: dict[str, Any], records: list[dict[str, Any]],
                     boundary: Callable[[dict[str, Any], int], str]) -> tuple[list[TraceStep], list[int]]:
    builder = _TraceStepBuilder(row, boundary)
    for order, record in enumerate(records):
        builder.feed(record, order)
    return builder.finish(len(records))


class _TraceStepBuilder:
    """Validate and encode retained records, holding only the preceding raw boundary."""

    def __init__(self, row: dict[str, Any],
                 boundary: Callable[[dict[str, Any], int], str] | None) -> None:
        self.row = row
        self.boundary = boundary
        self.adapter = ObservationAdapter(game_build='24724944', ascension=row['ascension'])
        self.steps: list[TraceStep] = []
        self.orders: list[int] = []
        self.previous: dict[str, Any] | None = None

    def feed(self, record: dict[str, Any], order: int) -> None:
        try:
            if record.get('order') != order:
                raise ValueError('native record order is incomplete')
            if record['kind'] in ('capture', 'restore'):
                return  # Automatic controls do not clear model history.
            if record['kind'] != 'action' or record.get('executed') is not True:
                raise ValueError('unexecuted native record')
            if record.get('abandoned'):
                raise ValueError('export the effective retained path before history training')
            before, after = record['observation'], record['after']
            if self.boundary is not None and self.previous is not None and self.boundary(
                self.previous, self.row['ascension']
            ) != self.boundary(
                before, self.row['ascension']
            ):
                raise ValueError('non-continuous retained trajectory')
            observation = self.adapter.encode(before)
            scene = SceneInputAdapter().encode(observation)
            space = ActionSpace.from_response(before)
            command = {**record['command'], 'cmd': 'action'}
            action = space.tokens(command, revision=space.revision)
            # Execution controls and automatic advances are not policy labels.
            # Their observations still participate in requested continuity validation.
            if record.get('metadata', {}).get('origin') != 'automatic':
                structure = space.structure
                references = scene_reference_table(scene)
                available = set(references)
                if any(ref not in available for ref in structure.references):
                    raise ValueError('action reference is missing from observation')
                self.steps.append(_certify_step(TraceStep(
                    observation, space, action, structure,
                    structure.align_demonstration(action), references, scene)))
                self.orders.append(order)
            self.previous = after
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f'trajectory {self.row["run_hash"]}, record {order}: {error}') from error

    def finish(self, terminal_order: int) -> tuple[list[TraceStep], list[int]]:
        if not self.steps:
            raise NoDecisionTrajectory(
                f'trajectory {self.row["run_hash"]}: trace contains no decision actions')
        if self.previous is not None and self.previous.get('decision') == 'game_over':
            observation = self.adapter.encode(self.previous)
            space = ActionSpace.from_response(self.previous)
            scene = SceneInputAdapter().encode(observation)
            self.steps.append(_certify_step(TraceStep(
                observation, space, structure=space.structure,
                reference_table=scene_reference_table(scene), scene=scene,
                terminal_outcome=float(self.previous['victory']))))
            self.orders.append(terminal_order)
        self.previous = None
        return self.steps, self.orders
