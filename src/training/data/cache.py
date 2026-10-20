"""Versioned, independently compressed JSON trajectories; never learned tensors."""

import gzip
import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, overload

from encoding.prepared import PREPARED_INPUT_SCHEMA, PreparedSceneInput
from encoding.scene_input import SCENE_INPUT_SCHEMA, SceneInput, SceneInputAdapter
from encoding.tensors import Vocabulary
from game.action_structure import ACTION_STRUCTURE_SCHEMA, ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import Number, Observation
from policy.scene_trace import PolicyStep, TraceStep, scene_reference_table

CACHE_SCHEMA = 'autospire-preprocessed-trajectories-v2'
PREPROCESSING_VERSION = 'continuous-retained-actions-automatic-origin-v1'


@dataclass(frozen=True)
class _ValidatedTraceStep(TraceStep):
    # replace() deliberately drops this certificate. Entity dictionaries remain
    # mutable despite frozen dataclasses, so keep an independent content snapshot.
    _entity_fields: tuple[tuple[dict[str, str], dict[str, Number]], ...] | None = field(
        init=False, default=None, repr=False, compare=False)


def _certify_step(step: TraceStep) -> TraceStep:
    """Bind work from native validation or a fully validated cache read only."""
    result = _ValidatedTraceStep(step.observation, step.space, step.action, step.structure,
                                step.demonstration, step.reference_table, step.scene, step.prepared,
                                terminal_outcome=step.terminal_outcome)
    snapshot = tuple((dict(entity.categories), dict(entity.numbers))
                     for entity in step.observation.entities)
    object.__setattr__(result, '_entity_fields', snapshot)
    return result


def _step_inputs(step: TraceStep
                 ) -> tuple[SceneInput, ActionStructure, DemonstrationPath | None, tuple[str, ...]]:
    if isinstance(step, _ValidatedTraceStep) and step._entity_fields is not None:
        if any(entity.categories != categories or entity.numbers != numbers
               for entity, (categories, numbers) in zip(
                   step.observation.entities, step._entity_fields, strict=True)):
            raise ValueError('validated observation was mutated')
        if step.scene is None or step.structure is None or step.reference_table is None:
            raise ValueError('incomplete validated step')
        return step.scene, step.structure, step.demonstration, step.reference_table

    # External TraceSteps and dataclasses.replace results have no certificate.
    # Validate their supplied fields against the authoritative observation/space.
    scene = SceneInputAdapter().encode(step.observation)
    if step.scene is not None and step.scene != scene:
        raise ValueError('preprocessed scene does not match observation')
    structure = step.space.structure
    if step.structure is not None and step.structure != structure:
        raise ValueError('preprocessed action structure does not match observation')
    references = scene_reference_table(scene)
    if step.reference_table is not None and step.reference_table != references:
        raise ValueError('preprocessed reference table does not match scene layout')
    available = set(references)
    if any(ref not in available for ref in structure.references):
        raise ValueError('action reference is missing from observation')
    if (step.action is None) != structure.terminal:
        raise ValueError('demonstrated action does not match terminal state')
    path = step.demonstration
    if step.action is not None:
        if path is None or path.structure is not structure or path.tokens != step.action:
            path = structure.align_demonstration(step.action)
    else:
        path = None
    if step.demonstration is not None and step.demonstration != path:
        raise ValueError('preprocessed demonstration does not match action')
    return scene, structure, path, references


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
                prepared=PREPARED_INPUT_SCHEMA,
                reference_layout=hashlib.sha256(
                    inspect.getsource(scene_reference_table).encode()).hexdigest(),
                semantics=PREPROCESSING_VERSION, implementation=code_version((
                    'game/action_structure.py', 'game/actions.py', 'game/observation.py',
                    'game/wire.py', 'game/numbers.py', 'encoding/scene_input.py',
                    'encoding/tensors.py', 'encoding/prepared.py', 'encoding/arrays.py',
                    'training/data/dataset.py', 'training/data/cache.py',
                    'training/data/sql_cache.py', 'training/data/binary_cache.py',
                    'training/batching.py')))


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
    vocabulary_fingerprint: str | None = None
    storage: str = 'gzip'
    payload_format: str = 'jsonl'
    trace_tokens: int | None = None
    trace_layout: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.storage, str) or self.storage not in ('gzip', 'sqlite'):
            raise ValueError('invalid cached trajectory storage')

    @property
    def filename(self) -> str:
        return self.identity + ('.sqlite' if self.storage == 'sqlite' else '.jsonl.gz')

    def to_dict(self) -> dict[str, Any]:
        return dict(identity=self.identity, run_hash=self.run_hash, sha256=self.sha256,
                    compressed_bytes=self.compressed_bytes, uncompressed_bytes=self.uncompressed_bytes,
                    steps=self.steps, categories=self.categories, relations=self.relations,
                    vocabulary_fingerprint=self.vocabulary_fingerprint, storage=self.storage,
                    payload_format=self.payload_format, trace_tokens=self.trace_tokens,
                    trace_layout=self.trace_layout)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'CacheEntry':
        storage = data.get('storage', 'gzip')
        if not isinstance(storage, str) or storage not in ('gzip', 'sqlite'):
            raise ValueError('invalid cached trajectory storage')
        fingerprint = data.get('vocabulary_fingerprint')
        payload_format = data.get('payload_format', 'jsonl')
        trace_tokens = data.get('trace_tokens')
        trace_layout = data.get('trace_layout')
        if trace_layout not in (None, 'scene-action-v1'):
            raise ValueError('invalid cached Trace layout')
        if payload_format not in ('jsonl', 'arrays-v1'):
            raise ValueError('unsupported trajectory payload format')
        if trace_tokens is not None and (type(trace_tokens) is not int or trace_tokens < 1):
            raise ValueError('invalid cached Trace token length')
        if fingerprint is not None and (not isinstance(fingerprint, str) or
                len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint)):
            raise ValueError('invalid cached vocabulary fingerprint')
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
                   {key: tuple(values) for key, values in categories.items()}, tuple(data['relations']),
                   fingerprint, storage, payload_format, trace_tokens, trace_layout)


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
    if entry.storage == 'sqlite':
        from training.data.sql_cache import verify_sql_entry

        verify_sql_entry(directory, entry)
        return
    try:
        digest, size = _file_digest(directory / entry.filename)
        if digest != entry.sha256 or size != entry.compressed_bytes:
            raise ValueError('content hash or length mismatch')
    except (OSError, ValueError) as error:
        raise ValueError(f'trajectory {entry.run_hash}: invalid preprocessing cache: {error}') from error


def write_trajectory(directory: Path, key: str, run_hash: str,
                     steps: Sequence[TraceStep], orders: Sequence[int], *,
                     vocabulary: Vocabulary | None = None) -> CacheEntry:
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

                line(dict(format=CACHE_SCHEMA, identity=key, run_hash=run_hash,
                          vocabulary_fingerprint=None if vocabulary is None else
                          vocabulary.fingerprint()))
                for step, order in zip(steps, orders, strict=True):
                    scene, structure, path, references = _step_inputs(step)
                    packed = None
                    if vocabulary is not None:
                        packed = step.prepared
                        if packed is not None:
                            if packed.vocabulary_fingerprint != vocabulary.fingerprint():
                                raise ValueError('prepared vocabulary fingerprint mismatch')
                            packed.validate_scene(scene)
                        else:
                            packed = PreparedSceneInput.from_scene(scene, vocabulary)
                    line(dict(record=order, scene=scene.to_dict(),
                              prepared=None if packed is None else packed.to_dict(),
                              entity_order=[entity.ref for entity in step.observation.entities],
                              structure=structure.to_dict(),
                              references=references,
                              action=step.action, terminal_outcome=step.terminal_outcome,
                              branching=None if path is None else path.branching_positions))
                line(dict(complete=len(steps)))
            target.flush()
            os.fsync(target.fileno())
        digest, compressed = _file_digest(temporary)
        temporary.replace(directory / (key + '.jsonl.gz'))
    finally:
        temporary.unlink(missing_ok=True)
    corpus_vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    base = Vocabulary.from_observations(())
    # Store only corpus additions, rather than repeat the protocol vocabulary per run.
    categories = {key: tuple(value for value in values if value not in base.categories.get(key, ()))
                  for key, values in corpus_vocabulary.categories.items()}
    return CacheEntry(key, run_hash, digest, compressed, size, len(steps),
                      {key: values for key, values in categories.items() if values},
                      tuple(value for value in corpus_vocabulary.relations
                            if value not in base.relations),
                      None if vocabulary is None else vocabulary.fingerprint())


def read_trajectory(directory: Path, entry: CacheEntry) -> tuple[PolicyStep, ...]:
    if entry.payload_format == 'arrays-v1':
        from training.data.binary_cache import read_binary_trajectory

        return read_binary_trajectory(directory, entry)
    return _read_trajectory(directory, entry)[0]


def _decode_step(data: dict[str, Any], entry: CacheEntry) -> TraceStep:
    """Apply identical scene, prepared and action validation to every storage backend."""
    scene = SceneInput.from_dict(data['scene'])
    value = data['prepared']
    packed: PreparedSceneInput | None
    if entry.storage == 'sqlite' and isinstance(value, PreparedSceneInput):
        # The SQL backend has already validated the external local payload and
        # remapped only its IDs. Bind the same validated source memo as from_dict.
        value.validate_scene(scene)
        packed = replace(value, _scene=scene)
    else:
        packed = None if value is None else PreparedSceneInput.from_dict(value, scene=scene)
    if (None if packed is None else packed.vocabulary_fingerprint) != (
        entry.vocabulary_fingerprint
    ):
        raise ValueError('prepared vocabulary fingerprint mismatch')
    entities = {entity.ref: entity for entity in scene.all_entities}
    refs = data['entity_order']
    if (not isinstance(refs, list) or len(refs) != len(entities) or
            set(refs) != set(entities)):
        raise ValueError('cached observation entity order mismatch')
    observation = Observation(scene.game_build, scene.protocol,
                              tuple(entities[ref] for ref in refs), scene.relations)
    structure = ActionStructure.from_dict(data['structure'])
    references = scene_reference_table(scene)
    available = set(references)
    if data['references'] != list(references) or any(
        ref not in available for ref in structure.references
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
    outcome = data.get('terminal_outcome')
    if outcome is not None and (type(outcome) not in (int, float) or outcome not in (0, 1)):
        raise ValueError('invalid terminal outcome')
    if outcome is not None and not structure.terminal:
        raise ValueError('nonterminal record contains terminal outcome')
    if structure.terminal and outcome is None:
        evidence = [entity.categories.get('kind') for entity in observation.entities
                    if entity.entity_type == 'terminal']
        if evidence == ['victory']:
            outcome = 1.0
        elif evidence == ['defeat']:
            outcome = 0.0
    return TraceStep(observation, ActionSpace.from_structure(structure), action,
                     structure, path, references, scene, packed,
                     terminal_outcome=None if outcome is None else float(outcome))


def _decode_records(records: Iterator[dict[str, object]], entry: CacheEntry, *,
                    certify: bool = False) -> tuple[tuple[TraceStep, ...], tuple[int, ...]]:
    order: int | str = 'header'
    steps = []
    orders = []
    try:
        for data in records:
            position = data['record']
            if type(position) is not int or position < 0:
                raise ValueError('invalid original record position')
            order = position
            step = _decode_step(data, entry)
            steps.append(_certify_step(step) if certify else step)
            orders.append(position)
        if len(steps) != entry.steps:
            raise ValueError('incomplete trajectory cache')
        return tuple(steps), tuple(orders)
    except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'trajectory {entry.run_hash}, record {order}: '
                         f'invalid preprocessing cache: {error}') from error


def _read_trajectory(directory: Path, entry: CacheEntry, *, certify: bool = False
                     ) -> tuple[tuple[TraceStep, ...], tuple[int, ...]]:
    """Always validate disk inputs; retain certificates only for an immediate rewrite."""
    if entry.storage == 'sqlite':
        from training.data.sql_cache import read_sql_records

        return _decode_records(read_sql_records(directory, entry), entry, certify=certify)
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

            if line() != dict(format=CACHE_SCHEMA, identity=entry.identity, run_hash=entry.run_hash,
                              vocabulary_fingerprint=entry.vocabulary_fingerprint):
                raise ValueError('trajectory cache identity mismatch')
            steps = []
            orders = []
            for _ in range(entry.steps):
                data = line()
                order = data['record']
                if type(order) is not int or order < 0:
                    raise ValueError('invalid original record position')
                step = _decode_step(data, entry)
                steps.append(_certify_step(step) if certify else step)
                orders.append(order)
            if line() != dict(complete=entry.steps) or stream.read(1) or (
                consumed != entry.uncompressed_bytes
            ):
                raise ValueError('incomplete or oversized trajectory cache')
        return tuple(steps), tuple(orders)
    except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'trajectory {entry.run_hash}, record {order}: '
                         f'invalid preprocessing cache: {error}') from error


def prepare_model_inputs(directory: Path, entry: CacheEntry, vocabulary: Vocabulary) -> CacheEntry:
    """Publish a separate vocabulary-bound slice; retain the original trajectory.

    Explicit rebuilds discard stale vocabulary-bound fields and tokenize the stored
    scene again. Direct write_trajectory calls still reject mismatched fields.
    Index ownership stays with the caller, as with write_trajectory.
    """
    steps, orders = _read_trajectory(directory, entry, certify=True)
    fingerprint = vocabulary.fingerprint()
    steps = tuple(_certify_step(replace(step, prepared=None))
                  if step.prepared is not None and (
                      step.prepared.vocabulary_fingerprint != fingerprint) else step
                  for step in steps)
    key = hashlib.sha256(_json(dict(source=entry.identity, sha256=entry.sha256,
        vocabulary_fingerprint=fingerprint, versions=preprocessing_version()))).hexdigest()
    return write_trajectory(directory, key, entry.run_hash, steps, orders, vocabulary=vocabulary)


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
class CachedTrajectories(Sequence[tuple[PolicyStep, ...]]):
    """Only the small index is retained; decoded trajectories belong to callers."""

    directory: Path
    entries: tuple[CacheEntry, ...]

    def __len__(self) -> int:
        return len(self.entries)

    @overload
    def __getitem__(self, index: int) -> tuple[PolicyStep, ...]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[PolicyStep, ...], ...]: ...

    def __getitem__(self, index: int | slice) -> tuple[PolicyStep, ...] | tuple[tuple[PolicyStep, ...], ...]:
        if isinstance(index, slice):
            return tuple(read_trajectory(self.directory, entry) for entry in self.entries[index])
        return read_trajectory(self.directory, self.entries[index])

    def __iter__(self) -> Iterator[tuple[PolicyStep, ...]]:
        for entry in self.entries:
            yield read_trajectory(self.directory, entry)
