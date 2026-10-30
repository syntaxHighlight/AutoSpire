"""Vocabulary-bound, pickle-free inputs with batched NumPy view reconstruction.

Authoritative arrays remain immutable. Only preprocessing builds these per-source
artifacts; training reads one on demand, without action validation or map pruning.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput
from encoding.map_input import CachedMapInput, MapNode, MapVersion
from encoding.vocabulary import LAYOUTS, Vocabulary
from game.action_ir import ActionParameter
from game.action_structure import ActionStructure, DemonstrationPath, _Node
from game.actions import ActionSpace, CardSelection
from game.selection_order import SELECTION_ORDER_SCHEMA, selection_order
from policy.trace_input import ArrayTraceStep

if TYPE_CHECKING:
    from training.data.cache import CacheEntry

# Bump the format version when the archive representation changes. Bump the
# algorithm version when deterministic input semantics change (ID remapping,
# demonstrations, map versions or retained layouts). Model execution and cache
# I/O refactors do not change these inputs and require no version bump.
DERIVED_SCHEMA = 'autospire-training-derived-v4'
DERIVED_ALGORITHM_VERSION = 'autospire-training-inputs-v3-action-ir'


def algorithm_fingerprint() -> str:
    """Return the explicitly maintained preprocessing semantics version."""
    return DERIVED_ALGORITHM_VERSION


def _binding(entry: CacheEntry) -> dict[str, object]:
    if entry.vocabulary_fingerprint is None:
        raise ValueError('SQL trajectory is not finalized: missing global vocabulary binding')
    return dict(schema=DERIVED_SCHEMA, source=entry.identity, sha256=entry.sha256,
                steps=entry.steps, vocabulary=entry.vocabulary_fingerprint,
                algorithm=algorithm_fingerprint())


def derived_path(directory: Path, entry: CacheEntry) -> Path:
    from training.data.cache import _json

    identity = hashlib.sha256(_json(_binding(entry))).hexdigest()
    return directory / 'derived' / f'{identity}.npz'


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError('invalid derived sequence')
    return value


def _int(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError('invalid derived index')
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise ValueError('invalid derived integer')
    return value


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError('invalid derived string')
    return value


def _strings(value: object) -> tuple[str, ...]:
    return tuple(_string(item) for item in _list(value))


def _dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid derived object')
    return value


class _ArrayPools:
    def __init__(self) -> None:
        self.tensors: list[NDArray[np.generic]] = []
        self.ids: dict[int, int] = {}

    def add(self, tensor: NDArray[np.generic]) -> int:
        identity = id(tensor)
        if identity not in self.ids:
            if not isinstance(tensor, np.ndarray) or tensor.dtype not in (
                np.dtype('int64'), np.dtype('int32'), np.dtype('uint8'),
            ):
                raise ValueError('derived inputs require exact CPU array dtypes')
            self.ids[identity] = len(self.tensors)
            self.tensors.append(tensor)
        return self.ids[identity]

    def arrays(self) -> tuple[list[object], dict[str, NDArray[np.generic]]]:
        buckets: dict[tuple[str, tuple[int, ...]], list[tuple[int, NDArray[np.generic]]]] = {}
        for index, tensor in enumerate(self.tensors):
            key = (tensor.dtype.name, tuple(tensor.shape))
            buckets.setdefault(key, []).append((index, tensor))
        descriptors: list[object] = []
        arrays: dict[str, NDArray[np.generic]] = {}
        for index, ((dtype, shape), items) in enumerate(buckets.items()):
            name = f'pool_{index}'
            arrays[name] = np.stack([tensor for _, tensor in items])
            descriptors.append([name, dtype, list(shape), [index for index, _ in items]])
        return descriptors, arrays


class _Scenes:
    def __init__(self, pools: _ArrayPools) -> None:
        self.pools = pools
        self.records: list[object] = []
        self.ids: dict[int, int] = {}
        self.groups: list[object] = []
        self.group_ids: dict[int, int] = {}

    def add(self, scene: ArraySceneInput) -> int:
        identity = id(scene)
        if identity not in self.ids:
            self.ids[identity] = len(self.records)
            groups: dict[str, int] = {}
            add = self.pools.add
            for kind, group in scene.groups.items():
                group_identity = id(group)
                if group_identity not in self.group_ids:
                    self.group_ids[group_identity] = len(self.groups)
                    tensors = [add(group.locations), add(group.categories)]
                    for field in LAYOUTS[kind].numbers:
                        number = group.numbers[field]
                        if isinstance(number, ArrayNumber):
                            tensors.extend((add(number.values), add(number.status)))
                        else:
                            tensors.extend((add(number.coefficient), add(number.sign),
                                            add(number.scale), add(number.status)))
                    self.groups.append([kind, tensors])
                groups[kind] = self.group_ids[group_identity]
            self.records.append([list(scene.references), groups,
                                 [add(getattr(scene, name)) for name in (
                                     'relations', 'block_states', 'block_ids', 'record_indices',
                                     'map_indices', 'attachment_indices')], scene.scene_type])
        return self.ids[identity]


def _structure_record(structure: ActionStructure) -> list[object]:
    return [structure.revision, [[node.edges, node.command] for node in structure.nodes],
            structure.commands, structure.terminal, structure.candidates,
            structure.minimum, structure.maximum, structure.cancelable, structure.selection_order,
            [[parameter.to_dict() for parameter in parameters]
             for parameters in structure.parameters]]


def encode_derived_trajectory(steps: Sequence[ArrayTraceStep], entry: CacheEntry) -> bytes:
    if len(steps) != entry.steps:
        raise ValueError('derived step count mismatch')
    pools = _ArrayPools()
    scenes = _Scenes(pools)
    versions: dict[MapVersion, int] = {}
    records: list[object] = []
    for step in steps:
        cached = step.cached_map
        version = None if cached is None else cached.version
        version_id = None if version is None else versions.setdefault(version, len(versions))
        records.append([scenes.add(step.array_scene), _structure_record(step.structure),
                        [[tokens, command] for tokens, command in step.space.commands.items()],
                        step.action, None if step.demonstration is None else
                        step.demonstration.branching_positions, step.reference_table,
                        step.map_version, step.terminal_outcome,
                        None if cached is None else [version_id, scenes.add(cached.repeated_scene),
                                                     cached.required_refs]])
    buckets, arrays = pools.arrays()
    metadata = dict(binding=_binding(entry), steps=records, scenes=scenes.records,
                    groups=scenes.groups,
                    versions=[[version.act, version.nodes, version.edges] for version in versions],
                    tensors=len(pools.tensors), buckets=buckets)
    raw = json.dumps(metadata, separators=(',', ':'), allow_nan=False).encode()
    arrays['metadata'] = np.frombuffer(raw, dtype=np.uint8)
    with BytesIO() as stream:
        with ZipFile(stream, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for name, array in arrays.items():
                with archive.open(f'{name}.npy', 'w') as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
        return stream.getvalue()


def _read_group(value: object, tensors: list[NDArray[np.generic] | None]) -> ArrayGroup:
    raw_kind, raw = _list(value)
    name = _string(raw_kind)
    columns = []
    for index in _list(raw):
        tensor = tensors[_int(index)]
        if tensor is None:
            raise ValueError('missing derived tensor')
        columns.append(tensor)
    expected = 2 + sum(4 if field == 'amount' else 2 for field in LAYOUTS[name].numbers)
    if len(columns) != expected:
        raise ValueError('invalid derived field layout')
    numbers: dict[str, ArrayNumber | ArrayDecimal] = {}
    values = iter(columns[2:])
    for field in LAYOUTS[name].numbers:
        numbers[field] = (ArrayDecimal(next(values), next(values), next(values), next(values))
                          if field == 'amount' else ArrayNumber(next(values), next(values)))
    return ArrayGroup(columns[0], columns[1], numbers)


def _read_scene(value: object, tensors: list[NDArray[np.generic] | None], groups: list[ArrayGroup],
                fingerprint: str) -> ArraySceneInput:
    refs, raw_groups, raw_columns, kind = _list(value)
    selected_groups = {name: groups[_int(index)] for name, index in _dict(raw_groups).items()}
    output = []
    for index in _list(raw_columns):
        tensor = tensors[_int(index)]
        if tensor is None:
            raise ValueError('missing derived tensor')
        output.append(tensor)
    if len(output) != 6:
        raise ValueError('invalid derived scene columns')
    return ArraySceneInput(fingerprint, _strings(refs), selected_groups,
                           output[0], output[1], output[2], output[3], output[4], output[5],
                           _string(kind))


def _read_structure(value: object) -> ActionStructure:
    (revision, raw_nodes, raw_commands, terminal, candidates, minimum, maximum,
     cancelable, order, raw_parameters) = _list(value)
    if type(terminal) is not bool or type(cancelable) is not bool:
        raise ValueError('invalid derived action flags')
    nodes = []
    for raw_node in _list(raw_nodes):
        edges, command = _list(raw_node)
        nodes.append(_Node(tuple((_string(token), _int(target)) for token, target in (
            _list(edge) for edge in _list(edges))), None if command is None else _int(command)))
    commands = tuple((_strings(tokens), _string(command)) for tokens, command in (
        _list(item) for item in _list(raw_commands)))
    selection = None if candidates is None else tuple((_string(ref), _int(index))
        for ref, index in (_list(item) for item in _list(candidates)))
    return ActionStructure(_string(revision), tuple(nodes), commands, terminal,
                           selection, _int(minimum), _int(maximum), cancelable,
                           selection_order({'selection_order_schema': SELECTION_ORDER_SCHEMA,
                                            'selection_order': order}),
                           tuple(tuple(ActionParameter.from_dict(item) for item in _list(parameters))
                                 for parameters in _list(raw_parameters)))


def _read_version(value: object) -> MapVersion:
    def node(value: object) -> MapNode:
        kind, categories, numbers = _list(value)
        return (_string(kind), tuple(_integer(item) for item in _list(categories)),
                tuple((_string(field), tuple(_integer(item) for item in _list(values)))
                      for field, values in (_list(pair) for pair in _list(numbers))))

    act, nodes, edges = _list(value)
    status, number = _list(act)
    # Map numeric columns include signed exact values; they are not tensor IDs.
    return MapVersion((_integer(status), _integer(number)), tuple(node(item) for item in _list(nodes)),
                      tuple((node(source), _string(kind), node(target))
                            for source, kind, target in (_list(edge) for edge in _list(edges))))


def decode_derived_trajectory(raw: bytes, entry: CacheEntry) -> tuple[ArrayTraceStep, ...]:
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            encoded = archive['metadata']
            if encoded.dtype != np.uint8 or encoded.ndim != 1:
                raise ValueError('invalid derived metadata')
            metadata = _dict(json.loads(encoded.tobytes()))
            if metadata['binding'] != _binding(entry):
                raise ValueError('derived source, vocabulary or algorithm binding mismatch')
            tensors: list[NDArray[np.generic] | None] = [None] * _int(metadata['tensors'])
            for descriptor in _list(metadata['buckets']):
                name, dtype, shape, indices = _list(descriptor)
                if not isinstance(name, str) or dtype not in ('int64', 'int32', 'uint8'):
                    raise ValueError('invalid derived tensor pool')
                dimensions = tuple(_int(item) for item in _list(shape))
                ids = [_int(item) for item in _list(indices)]
                array = archive[name]
                if array.dtype.name != dtype or array.shape != (len(ids), *dimensions):
                    raise ValueError('invalid derived tensor pool shape or dtype')
                views = tuple(array[index] for index in range(len(ids)))
                for index, view in zip(ids, views, strict=True):
                    if index >= len(tensors) or tensors[index] is not None:
                        raise ValueError('invalid duplicate derived tensor index')
                    tensors[index] = view
            if any(tensor is None for tensor in tensors):
                raise ValueError('incomplete derived tensors')
        fingerprint = entry.vocabulary_fingerprint
        assert fingerprint is not None
        groups = [_read_group(record, tensors) for record in _list(metadata['groups'])]
        scenes = [_read_scene(record, tensors, groups, fingerprint)
                  for record in _list(metadata['scenes'])]
        versions = [_read_version(record) for record in _list(metadata['versions'])]
        steps = []
        for record in _list(metadata['steps']):
            scene_id, raw_structure, raw_commands, action, branching, refs, version, outcome, cached = (
                _list(record))
            scene = scenes[_int(scene_id)]
            structure = _read_structure(raw_structure)
            selection = None if structure.candidates is None else CardSelection(
                dict(structure.candidates), structure.minimum, structure.maximum, structure.cancelable,
                structure.selection_order)
            commands = {_strings(tokens): _dict(command) for tokens, command in (
                _list(item) for item in _list(raw_commands))}
            parameters = {tokens: values for (tokens, _), values in zip(
                structure.commands, structure.parameters, strict=True)}
            space = ActionSpace(structure.revision, commands, selection, structure.terminal, parameters)
            space.__dict__['structure'] = structure
            tokens = None if action is None else _strings(action)
            demonstration = None
            if branching is not None:
                if tokens is None:
                    raise ValueError('derived demonstration has no action')
                demonstration = DemonstrationPath(tokens, tuple(_int(item) for item in _list(branching)))
                object.__setattr__(demonstration, 'structure', structure)
            cached_map = None
            if cached is not None:
                map_id, repeated_id, required_refs = _list(cached)
                cached_map = CachedMapInput(scene, _strings(required_refs),
                    None if map_id is None else versions[_int(map_id)], scenes[_int(repeated_id)])
            if outcome is not None and (type(outcome) not in (int, float) or outcome not in (0, 1)):
                raise ValueError('invalid derived terminal outcome')
            steps.append(ArrayTraceStep(space, tokens, structure, demonstration, _strings(refs),
                         scene, None if version is None else _string(version),
                         terminal_outcome=None if outcome is None else float(outcome),
                         cached_map=cached_map))
        if len(steps) != entry.steps:
            raise ValueError('invalid derived trajectory steps')
        return tuple(steps)
    except (BadZipFile, OSError, EOFError, KeyError, TypeError, ValueError,
            IndexError, RuntimeError, StopIteration) as error:
        raise ValueError(f'invalid derived trajectory: {error}') from error


def _check_source_metadata(directory: Path, entry: CacheEntry) -> None:
    """Keep the authoritative source present without reading its blob content."""
    from training.data.sql_cache import DATABASE_NAME

    try:
        uri = (directory / DATABASE_NAME).resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            row = connection.execute(
                'SELECT run_hash,sha256,bytes,steps,codec,uncompressed_bytes,length(content) '
                'FROM trajectory_blobs WHERE identity=?', (entry.identity,),
            ).fetchone()
        if row != (entry.run_hash, entry.sha256, entry.compressed_bytes, entry.steps,
                   'zlib', entry.uncompressed_bytes, entry.compressed_bytes):
            raise ValueError('authoritative array trajectory metadata or length mismatch')
    except (sqlite3.Error, OSError) as error:
        raise ValueError(f'cannot check derived source metadata: {error}') from error


def read_derived_trajectory(directory: Path, entry: CacheEntry) -> tuple[ArrayTraceStep, ...] | None:
    """Read a matching artifact. Missing/incompatible versions use raw arrays."""
    path = derived_path(directory, entry)
    if not path.exists():
        return None
    try:
        _check_source_metadata(directory, entry)
        return decode_derived_trajectory(path.read_bytes(), entry)
    except OSError as error:
        raise ValueError(f'cannot read derived trajectory {entry.run_hash}: {error}') from error


def prepare_derived_trajectory(directory: Path, entry: CacheEntry, *, data_jit: str = 'off') -> bool:
    """Incrementally publish one source-bound input; return whether it was built."""
    from encoding.array_kernels import data_jit_mode
    from encoding.map_input import cache_map_input
    from training.data.binary_cache import decode_binary_trajectory
    from training.data.cache import _publish

    path = derived_path(directory, entry)
    if path.exists():
        _check_source_metadata(directory, entry)
        decode_derived_trajectory(path.read_bytes(), entry)
        return False
    if entry.payload_format != 'arrays-v1' or entry.storage != 'sqlite':
        raise ValueError('derived preparation requires authoritative arrays-v1 SQL inputs')
    with data_jit_mode(data_jit):
        from training.data.sql_cache import _load_sql_entry

        raw, vocabulary = _load_sql_entry(directory, entry)
        if not isinstance(vocabulary, Vocabulary):
            raise ValueError('derived preparation requires finalized vocabulary')
        if hashlib.sha256(raw).hexdigest() != entry.sha256:
            raise ValueError('authoritative array trajectory content hash mismatch')
        steps = decode_binary_trajectory(raw, vocabulary)
        if len(steps) != entry.steps:
            raise ValueError('authoritative array trajectory step count mismatch')
        cached = tuple(replace(step, cached_map=cache_map_input(
            step.array_scene, vocabulary, required_refs=step.structure.references),
            prepared_map=None) for step in steps)
        content = encode_derived_trajectory(cached, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish(path, content)
    return True
