"""Load finalized SQL indices without source journals, IR files or native replay."""

import hashlib
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from encoding.vocabulary import Vocabulary
from training.batching import TRACE_LAYOUT, training_positions, trajectory_length
from training.data.binary_cache import read_binary_trace_length
from training.data.cache import CachedTrajectories, CacheEntry, _json, _publish, read_trajectory
from training.data.dataset import TraceDataset
from training.data.splitting import partition_manifest, partition_runs
from training.preprocessing import store


def index_fingerprint(items: list[dict[str, Any]]) -> str:
    # Reuse is operational metadata, not part of the training input identity.
    return hashlib.sha256(store.encode([{key: value for key, value in item.items() if key != 'reused'}
                                        for item in sorted(items, key=lambda item: item['run_hash'])]
                                       ).encode()).hexdigest()


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(character in '0123456789abcdef' for character in value))


def _compatible_versions(saved: object, current: dict[str, Any]) -> bool:
    return store.compatible_versions(saved, current)


_CONVERSION_INDEX = 'interleaved-training-index.json'
_CONVERSION_SCHEMA = 'autospire-interleaved-training-index-v1'
_TRACE_LAYOUT = TRACE_LAYOUT


def _converted_lengths(directory: Path, meta: dict[str, Any],
                       count: int) -> tuple[int, ...] | None:
    path = directory / _CONVERSION_INDEX
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError('conversion index must be an object')
        checksum = payload.pop('sha256')
        if checksum != hashlib.sha256(_json(payload)).hexdigest():
            raise ValueError('conversion index content hash mismatch')
        if payload['format'] != _CONVERSION_SCHEMA or payload['trace_layout'] != _TRACE_LAYOUT:
            raise ValueError('conversion input format changed')
        if (payload['source_index'] != meta['index_fingerprint'] or
                payload['vocabulary'] != meta['vocabulary_fingerprint']):
            if 'source_validation' not in meta['versions']:
                raise ValueError('legacy source binding changed after input conversion')
            return None  # A freshly validated preprocessing snapshot supersedes the sidecar.
        if (payload['source_validation'] != store.source_validation_version()
                and not _is_sha256(payload['source_validation'])):
            raise ValueError('invalid conversion source fingerprint')
        values = payload['lengths']
        if (not isinstance(values, list) or len(values) != count or
                any(type(value) is not int or value < 1 or value % 2 != 1 for value in values)):
            raise ValueError('invalid converted Trace lengths')
        return tuple(values)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'invalid interleaved-training conversion index: {error}') from error


def _current_lengths(directory: Path, entries: tuple[CacheEntry, ...], meta: dict[str, Any], *,
                     on_progress: Callable[[int, int], None] | None = None) -> tuple[int, ...]:
    if on_progress is not None:
        on_progress(0, len(entries))
    converted = _converted_lengths(directory, meta, len(entries))
    if converted is not None:
        if on_progress is not None:
            on_progress(len(entries), len(entries))
        return converted
    lengths = []
    for completed, entry in enumerate(entries, start=1):
        if entry.trace_layout == _TRACE_LAYOUT and entry.trace_tokens is not None:
            lengths.append(entry.trace_tokens)
        elif entry.trace_layout == 'fused-decision-v1' and entry.trace_tokens is not None:
            lengths.append(training_positions(entry.trace_tokens))
        elif entry.trace_layout == 'scene-action-v1' and entry.trace_tokens is not None:
            # Only resource metadata changes; retain the reusable array payloads.
            if entry.trace_tokens % 2:
                raise ValueError('invalid alternating Trace length')
            lengths.append(training_positions(entry.trace_tokens // 2))
        elif entry.payload_format == 'arrays-v1':
            lengths.append(read_binary_trace_length(directory, entry))
        else:
            # Legacy JSON scenes retain terminal evidence and demonstrations;
            # this is a deterministic input conversion, never native replay.
            lengths.append(trajectory_length(read_trajectory(directory, entry)))
        if on_progress is not None:
            on_progress(completed, len(entries))
    if ('source_validation' not in meta['versions'] or
            any(entry.trace_layout != _TRACE_LAYOUT for entry in entries)):
        # Record the implementation used for the one-time legacy conversion.
        # Preserve this provenance and the lengths on subsequent source-free loads.
        payload = dict(format=_CONVERSION_SCHEMA, source_index=meta['index_fingerprint'],
                       vocabulary=meta['vocabulary_fingerprint'],
                       source_validation=store.source_validation_version(),
                       trace_layout=_TRACE_LAYOUT, lengths=lengths)
        checksum = hashlib.sha256(_json(payload)).hexdigest()
        _publish(directory / _CONVERSION_INDEX, _json(dict(payload, sha256=checksum)))
    return tuple(lengths)


def _read(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with store.connect(directory) as connection:
        connection.execute('BEGIN')
        meta, items = store.metadata(connection), store.records(connection)
    if meta.get('format') != store.FORMAT:
        raise ValueError('invalid prepared training format; rebuild the dataset')
    if not meta.get('complete') or not meta.get('finalized'):
        raise ValueError('preprocessing batch is incomplete or not finalized; resume preprocessing')
    current_versions = store.versions()
    if not _compatible_versions(meta.get('versions'), current_versions):
        raise ValueError('preprocessing validation/input versions changed; rebuild the dataset')
    if meta.get('index_fingerprint') != index_fingerprint(items):
        raise ValueError('prepared SQL index content changed; rebuild the dataset')
    if any(item['state'] not in ('succeeded', 'failed', 'excluded', 'unpublished') for item in items):
        raise ValueError('preprocessing index contains unfinished trajectories')
    _converted_lengths(directory, meta, sum(item['state'] == 'succeeded' for item in items))
    return meta, items


def read_manifest(directory: Path) -> dict[str, Any]:
    """Expose admitted source grouping and failure counts to autonomous evaluation."""
    meta, items = _read(directory)
    report = store.report(meta, items)
    return dict(format=store.FORMAT, training_eligible=True,
                runs=[item['row'] for item in items if item['state'] == 'succeeded'],
                summary=report['summary'], fingerprint=meta['identity'])


def _vocabulary(data: dict[str, Any]) -> Vocabulary:
    categories = data.get('categories')
    relations = data.get('relations')
    if (not isinstance(categories, dict) or not isinstance(relations, list)
            or any(not isinstance(key, str) or not isinstance(values, list)
                   or any(not isinstance(value, str) for value in values)
                   for key, values in categories.items())
            or any(not isinstance(value, str) for value in relations)):
        raise ValueError('invalid prepared vocabulary; rebuild the dataset')
    return Vocabulary({key: tuple(values) for key, values in categories.items()}, tuple(relations),
                      protocol=data['protocol'], game_build=data['game_build'],
                      catalog_fingerprint=data.get('catalog_fingerprint'))


@dataclass(frozen=True)
class PreparedMetadata:
    """Validated source/index identities without decoding trajectory arrays.

    SQL metadata and rows retain the storage module's JSON boundary types.
    """

    metadata: dict[str, Any]
    rows: list[dict[str, Any]]
    entries: tuple[CacheEntry, ...]
    vocabulary: Vocabulary
    fingerprint: str


def load_dataset_metadata(directory: Path) -> PreparedMetadata:
    """Share finalized-source and vocabulary validation with metadata-only callers."""
    meta, items = _read(directory)
    successes = [item for item in items if item['state'] == 'succeeded']
    failures = sum(item['state'] == 'failed' for item in items)
    if not successes:
        raise ValueError(f'prepared dataset has no successful trajectories ({failures} failed)')
    if failures:
        warnings.warn(f'prepared dataset excludes {failures} failed trajectories; '
                      'inspect preprocessing status for errors', RuntimeWarning, stacklevel=2)
    rows = [item['row'] for item in successes]
    if any(not isinstance(row.get(key), str) or not row[key]
           for row in rows for key in ('run_hash', 'seed_hash')):
        raise ValueError('prepared source/seed identity is required')
    if any(row.get('player_group') is not None and
           (not isinstance(row['player_group'], str) or not row['player_group']) for row in rows):
        raise ValueError('invalid prepared player identity')
    entries = tuple(store.entry_from_item(item) for item in successes)
    vocabulary = _vocabulary(meta['vocabulary'])
    if vocabulary.fingerprint() != meta.get('vocabulary_fingerprint'):
        raise ValueError('prepared vocabulary fingerprint mismatch; rebuild the dataset')
    if any(entry.vocabulary_fingerprint != vocabulary.fingerprint() for entry in entries):
        raise ValueError('trajectory model inputs use a different vocabulary; rebuild the dataset')
    fingerprint = hashlib.sha256(store.encode(dict(identity=meta['identity'],
        entries=[entry.to_dict() for entry in entries], vocabulary=meta['vocabulary'])).encode()).hexdigest()
    return PreparedMetadata(meta, rows, entries, vocabulary, fingerprint)


def load_dataset(directory: Path, *, validation_fraction: float = 0.0,
                 split_seed: int = 42,
                 on_progress: Callable[[int, int], None] | None = None) -> TraceDataset:
    prepared = load_dataset_metadata(directory)
    lengths = _current_lengths(directory, prepared.entries, prepared.metadata,
                              on_progress=on_progress)
    train, validation = partition_runs(prepared.rows, validation_fraction=validation_fraction,
                                       seed=split_seed)
    partition = partition_manifest(prepared.rows, train, validation,
                                   validation_fraction=validation_fraction, seed=split_seed)
    return TraceDataset(CachedTrajectories(directory, prepared.entries), train, validation,
                        prepared.vocabulary, prepared.fingerprint, lengths, partition)
