"""Versioned, independently compressed JSON trajectories; never learned tensors."""

import gzip
import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

from encoding.scene_input import SCENE_INPUT_SCHEMA, SceneInput, SceneInputAdapter
from encoding.tensors import Vocabulary
from game.action_structure import ACTION_STRUCTURE_SCHEMA, ActionStructure
from game.actions import ActionSpace
from game.observation import Observation
from policy.scene_trace import TraceStep, scene_reference_table

CACHE_SCHEMA = 'autospire-preprocessed-trajectories-v1'
PREPROCESSING_VERSION = 'continuous-retained-actions-automatic-origin-v1'


def code_version(paths: Sequence[str]) -> str:
    """Pin validation implementations as well as their declared schema versions."""
    root = Path(__file__).parents[2]
    digest = hashlib.sha256()
    for name in paths:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def preprocessing_version() -> dict[str, str]:
    return dict(format=CACHE_SCHEMA, actions=ACTION_STRUCTURE_SCHEMA, scene=SCENE_INPUT_SCHEMA,
                reference_layout=hashlib.sha256(
                    inspect.getsource(scene_reference_table).encode()).hexdigest(),
                semantics=PREPROCESSING_VERSION, implementation=code_version((
                    'game/action_structure.py', 'game/actions.py', 'game/observation.py',
                    'game/wire.py', 'encoding/scene_input.py', 'encoding/tensors.py',
                    'training/data/dataset.py', 'training/data/cache.py')))


def identity(row: dict[str, Any], evidence: bytes, versions: dict[str, str], *,
             measurement_only: bool, validation_version: str | None) -> str:
    payload = dict(source=row, evidence=evidence.hex(), versions=versions,
                   measurement_only=measurement_only, validation_version=validation_version)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def _file_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _publish(path: Path, content: bytes) -> None:
    descriptor, name = tempfile.mkstemp(prefix='.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class CacheEntry:
    identity: str
    run_hash: str
    sha256: str
    compressed_bytes: int
    uncompressed_bytes: int
    steps: int
    categories: dict[str, tuple[str, ...]]
    relations: tuple[str, ...]

    @property
    def filename(self) -> str:
        return self.identity + '.jsonl.gz'

    def to_dict(self) -> dict[str, Any]:
        return dict(identity=self.identity, run_hash=self.run_hash, sha256=self.sha256,
                    compressed_bytes=self.compressed_bytes, uncompressed_bytes=self.uncompressed_bytes,
                    steps=self.steps, categories=self.categories, relations=self.relations)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'CacheEntry':
        for key in ('identity', 'sha256'):
            if (not isinstance(data[key], str) or len(data[key]) != 64 or
                    any(c not in '0123456789abcdef' for c in data[key])):
                raise ValueError('invalid cache content identity')
        if not isinstance(data['run_hash'], str) or not data['run_hash']:
            raise ValueError('invalid cached source identity')
        if any(type(data[key]) is not int or data[key] <= 0
               for key in ('compressed_bytes', 'uncompressed_bytes', 'steps')):
            raise ValueError('invalid cache record size')
        categories = data['categories']
        if not isinstance(categories, dict) or any(
            not isinstance(key, str) or not isinstance(values, list) or
            any(not isinstance(value, str) for value in values)
            for key, values in categories.items()
        ) or not isinstance(data['relations'], list) or any(
            not isinstance(value, str) for value in data['relations']
        ):
            raise ValueError('invalid cached vocabulary')
        return cls(data['identity'], data['run_hash'], data['sha256'], data['compressed_bytes'],
                   data['uncompressed_bytes'], data['steps'],
                   {key: tuple(values) for key, values in categories.items()}, tuple(data['relations']))


def read_index(directory: Path) -> dict[str, CacheEntry]:
    path = directory / 'index.json'
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_bytes())
        if data['format'] != CACHE_SCHEMA:
            return {}  # An explicitly different format is rebuilt from admitted sources.
        if hashlib.sha256(_json(data['trajectories'])).hexdigest() != data['sha256']:
            raise ValueError('index content hash mismatch')
        entries = [CacheEntry.from_dict(entry) for entry in data['trajectories']]
        if len({entry.identity for entry in entries}) != len(entries):
            raise ValueError('duplicate cached source')
        return {entry.identity: entry for entry in entries}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'invalid preprocessing cache index: {error}') from error


def write_index(directory: Path, entries: Sequence[CacheEntry]) -> None:
    trajectories = [entry.to_dict() for entry in entries]
    _publish(directory / 'index.json', _json(dict(
        format=CACHE_SCHEMA, trajectories=trajectories,
        sha256=hashlib.sha256(_json(trajectories)).hexdigest())))


def verify_entry(directory: Path, entry: CacheEntry) -> None:
    try:
        digest, size = _file_digest(directory / entry.filename)
        if digest != entry.sha256 or size != entry.compressed_bytes:
            raise ValueError('content hash or length mismatch')
    except (OSError, ValueError) as error:
        raise ValueError(f'trajectory {entry.run_hash}: invalid preprocessing cache: {error}') from error


def write_trajectory(directory: Path, key: str, run_hash: str,
                     steps: Sequence[TraceStep], orders: Sequence[int]) -> CacheEntry:
    descriptor, name = tempfile.mkstemp(prefix='.', suffix='.tmp', dir=directory)
    temporary = Path(name)
    size = 0
    try:
        with os.fdopen(descriptor, 'wb') as target:
            with gzip.GzipFile(fileobj=target, mode='wb', compresslevel=6, mtime=0) as stream:
                def line(value: object) -> None:
                    nonlocal size
                    content = _json(value)
                    size += len(content)
                    stream.write(content)

                line(dict(format=CACHE_SCHEMA, identity=key, run_hash=run_hash))
                for step, order in zip(steps, orders, strict=True):
                    scene = SceneInputAdapter().encode(step.observation)
                    structure = step.structure or step.space.structure
                    path = step.demonstration
                    line(dict(record=order, scene=scene.to_dict(),
                              entity_order=[entity.ref for entity in step.observation.entities],
                              structure=structure.to_dict(),
                              references=step.reference_table,
                              action=step.action,
                              branching=None if path is None else path.branching_positions))
                line(dict(complete=len(steps)))
            target.flush()
            os.fsync(target.fileno())
        digest, compressed = _file_digest(temporary)
        temporary.replace(directory / (key + '.jsonl.gz'))
    finally:
        temporary.unlink(missing_ok=True)
    vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    base = Vocabulary.from_observations(())
    # Store only corpus additions, rather than repeat the protocol vocabulary per run.
    categories = {key: tuple(value for value in values if value not in base.categories.get(key, ()))
                  for key, values in vocabulary.categories.items()}
    return CacheEntry(key, run_hash, digest, compressed, size, len(steps),
                      {key: values for key, values in categories.items() if values},
                      tuple(value for value in vocabulary.relations if value not in base.relations))


def read_trajectory(directory: Path, entry: CacheEntry) -> tuple[TraceStep, ...]:
    verify_entry(directory, entry)
    consumed = 0
    order: int | str = 'header'
    try:
        with gzip.open(directory / entry.filename, 'rb') as stream:
            def line() -> dict[str, Any]:
                nonlocal consumed
                raw = stream.readline(entry.uncompressed_bytes - consumed + 1)
                consumed += len(raw)
                if consumed > entry.uncompressed_bytes or not raw.endswith(b'\n'):
                    raise ValueError('truncated or oversized trajectory record')
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError('trajectory record is not an object')
                return data

            if line() != dict(format=CACHE_SCHEMA, identity=entry.identity, run_hash=entry.run_hash):
                raise ValueError('trajectory cache identity mismatch')
            steps = []
            for _ in range(entry.steps):
                data = line()
                order = data['record']
                if type(order) is not int or order < 0:
                    raise ValueError('invalid original record position')
                scene = SceneInput.from_dict(data['scene'])
                entities = {entity.ref: entity for entity in scene.all_entities}
                refs = data['entity_order']
                if (not isinstance(refs, list) or len(refs) != len(entities) or
                        set(refs) != set(entities)):
                    raise ValueError('cached observation entity order mismatch')
                observation = Observation(scene.game_build, scene.protocol,
                                          tuple(entities[ref] for ref in refs), scene.relations)
                structure = ActionStructure.from_dict(data['structure'])
                references = scene_reference_table(scene)
                if data['references'] != list(references) or any(
                    ref not in references for ref in structure.references
                ):
                    raise ValueError('cached scene references mismatch')
                action_data = data['action']
                if action_data is not None and (not isinstance(action_data, list) or
                        any(not isinstance(token, str) for token in action_data)):
                    raise ValueError('invalid demonstrated action')
                action = None if action_data is None else tuple(action_data)
                path = None if action is None else structure.align_demonstration(action)
                if ((action is None) != structure.terminal or data['branching'] != (
                        None if path is None else list(path.branching_positions))):
                    raise ValueError('cached demonstration path mismatch')
                steps.append(TraceStep(observation, ActionSpace.from_structure(structure), action,
                                       structure, path, references))
            if line() != dict(complete=entry.steps) or stream.read(1) or (
                consumed != entry.uncompressed_bytes
            ):
                raise ValueError('incomplete or oversized trajectory cache')
        return tuple(steps)
    except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'trajectory {entry.run_hash}, record {order}: '
                         f'invalid preprocessing cache: {error}') from error


def merged_vocabulary(entries: Sequence[CacheEntry]) -> Vocabulary:
    base = Vocabulary.from_observations(())
    categories = {key: set(values) for key, values in base.categories.items()}
    relations = set(base.relations)
    for entry in entries:
        for key, values in entry.categories.items():
            categories.setdefault(key, set()).update(values)
        relations.update(entry.relations)
    return Vocabulary({key: tuple(sorted(values)) for key, values in sorted(categories.items())},
                      tuple(sorted(relations)))


@dataclass(frozen=True)
class CachedTrajectories(Sequence[tuple[TraceStep, ...]]):
    """Only the small index is retained; decoded trajectories belong to callers."""

    directory: Path
    entries: tuple[CacheEntry, ...]

    def __len__(self) -> int:
        return len(self.entries)

    @overload
    def __getitem__(self, index: int) -> tuple[TraceStep, ...]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[TraceStep, ...], ...]: ...

    def __getitem__(self, index: int | slice) -> tuple[TraceStep, ...] | tuple[tuple[TraceStep, ...], ...]:
        if isinstance(index, slice):
            return tuple(read_trajectory(self.directory, entry) for entry in self.entries[index])
        return read_trajectory(self.directory, self.entries[index])

    def __iter__(self) -> Iterator[tuple[TraceStep, ...]]:
        for entry in self.entries:
            yield read_trajectory(self.directory, entry)
