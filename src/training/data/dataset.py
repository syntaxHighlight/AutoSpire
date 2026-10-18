"""Ordered, content-bound native execution records for history training."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import TraceStep, scene_reference_table
from training.data.cache import (
    CachedTrajectories,
    CacheEntry,
    identity,
    merged_vocabulary,
    preprocessing_version,
    read_index,
    verify_entry,
    write_index,
    write_trajectory,
)
from training.data.splitting import split_runs


@dataclass(frozen=True)
class TraceDataset:
    trajectories: Sequence[tuple[TraceStep, ...]]
    train: tuple[int, ...]
    validation: tuple[int, ...]
    vocabulary: Vocabulary
    fingerprint: str

    @classmethod
    def prepare(cls, directory: Path, *, boundary: Callable[[dict[str, Any], int], str],
                split_seed: int = 42, validation_fraction: float = 0.2,
                admission: Callable[[dict[str, Any], list[dict[str, Any]]], bytes] | None = None,
                measurement_only: bool = False, cache_directory: Path | None = None,
                validation_version: str | None = None) -> 'TraceDataset':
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
               for r in rows for key in ('run_hash', 'player_group', 'seed_hash')):
            raise ValueError('trace source/player/seed grouping is required')
        validation, _ = split_runs(rows, split_seed, validation_fraction)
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

        for row in rows:
            entries.append(prepare_entry(row))
        write_index(cache_directory, entries)
        vocabulary = merged_vocabulary(entries)
        return cls(CachedTrajectories(cache_directory, tuple(entries)),
                   tuple(i for i, r in enumerate(rows) if r['run_hash'] not in validation),
                   tuple(i for i, r in enumerate(rows) if r['run_hash'] in validation),
                   vocabulary, digest.hexdigest())


def _validated_steps(row: dict[str, Any], records: list[dict[str, Any]],
                     boundary: Callable[[dict[str, Any], int], str]) -> tuple[list[TraceStep], list[int]]:
    adapter = ObservationAdapter(game_build='24724944', ascension=row['ascension'])
    steps = []
    orders = []
    previous = None
    for order, record in enumerate(records):
        try:
            if record.get('order') != order:
                raise ValueError('native record order is incomplete')
            if record['kind'] in ('capture', 'restore'):
                continue  # Automatic controls do not clear model history.
            if record['kind'] != 'action' or record.get('executed') is not True:
                raise ValueError('unexecuted native record')
            if record.get('abandoned'):
                raise ValueError('export the effective retained path before history training')
            before, after = record['observation'], record['after']
            if previous is not None and boundary(previous, row['ascension']) != boundary(
                before, row['ascension']
            ):
                raise ValueError('non-continuous retained trajectory')
            observation = adapter.encode(before)
            scene = SceneInputAdapter().encode(observation)
            space = ActionSpace.from_response(before)
            command = {**record['command'], 'cmd': 'action'}
            action = space.tokens(command, revision=space.revision)
            # Execution controls and automatic advances are not policy labels.
            # Their observations still participate in continuity validation.
            if record.get('metadata', {}).get('origin') != 'automatic':
                structure = space.structure
                references = scene_reference_table(scene)
                if any(ref not in references for ref in structure.references):
                    raise ValueError('action reference is missing from observation')
                steps.append(TraceStep(observation, space, action, structure,
                                       structure.align_demonstration(action), references))
                orders.append(order)
            previous = after
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'trajectory {row["run_hash"]}, record {order}: {error}') from error
    if not steps:
        raise ValueError(f'trajectory {row["run_hash"]}: trace contains no decision actions')
    if previous is not None and previous.get('decision') == 'game_over':
        observation = adapter.encode(previous)
        space = ActionSpace.from_response(previous)
        scene = SceneInputAdapter().encode(observation)
        steps.append(TraceStep(observation, space, structure=space.structure,
                               reference_table=scene_reference_table(scene)))
        orders.append(len(records))
    return steps, orders
