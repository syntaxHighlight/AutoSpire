"""Pickle-free trajectories: a few contiguous NPY pools and JSON layout metadata.

The caller owns compression and integrity checks. Reading arrays never rebuilds
Observation/SceneInput trees, numeric objects, or per-scene content hashes.
Generated values are already validated; decoding checks archive descriptors and
vocabulary binding without repeating numeric or scene-layout validation.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, fields
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput
from encoding.scene_input import BLOCK_ORDER
from encoding.tensors import LAYOUTS, Vocabulary
from game.action_structure import ActionStructure
from game.actions import ActionSpace
from policy.scene_trace import ArrayTraceStep, prepare_array_trajectory

if TYPE_CHECKING:
    from training.data.cache import CacheEntry

BINARY_SCHEMA = 'arrays-v1'
_ARRAY_DTYPES = {torch.int64, torch.int32, torch.uint8}


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid binary metadata object')
    return dict(value)


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError('invalid binary metadata list')
    return list(value)


def _integer(value: object) -> int:
    if type(value) is not int:
        raise ValueError('invalid binary metadata integer')
    return value


def _string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError('invalid binary metadata string')
    return value


def _strings(value: object) -> tuple[str, ...]:
    return tuple(_string(item) for item in _list(value))


def _vocabulary(value: object) -> Vocabulary:
    data = _object(value)
    catalog = data['catalog_fingerprint']
    if catalog is not None:
        catalog = _string(catalog)
    return Vocabulary({key: _strings(values)
                       for key, values in _object(data['categories']).items()},
                      _strings(data['relations']), _string(data['protocol']),
                      _string(data['game_build']), catalog)


class _Pools:
    """One archive member per dtype, regardless of step or tensor count."""

    def __init__(self) -> None:
        self.parts: dict[str, list[NDArray[np.generic]]] = {}
        self.sizes: dict[str, int] = {}

    def add(self, tensor: Tensor) -> dict[str, object]:
        if tensor.device.type != 'cpu' or tensor.dtype not in _ARRAY_DTYPES:
            raise ValueError('binary trajectory requires exact CPU array dtypes')
        array = tensor.detach().contiguous().numpy().reshape(-1)
        dtype = array.dtype.name
        offset = self.sizes.get(dtype, 0)
        self.parts.setdefault(dtype, []).append(array)
        self.sizes[dtype] = offset + array.size
        return dict(pool=dtype, offset=offset, shape=list(tensor.shape))

    def arrays(self) -> dict[str, NDArray[np.generic]]:
        return {dtype: np.concatenate(parts) for dtype, parts in self.parts.items()}


def encode_binary_trajectory(steps: Sequence[ArrayTraceStep], orders: Sequence[int],
                             local_vocabulary: Vocabulary) -> bytes:
    """Encode exact CPU tensors, retaining source positions and local vocabulary."""
    if not steps or len(steps) != len(orders):
        raise ValueError('binary trajectory requires nonempty, paired steps and record positions')
    if any(type(order) is not int or order < 0 for order in orders):
        raise ValueError('invalid original record position')
    pools = _Pools()
    reference_ids: dict[str, int] = {}

    def refs(values: Sequence[str]) -> list[int]:
        return [reference_ids.setdefault(value, len(reference_ids)) for value in values]

    records = []
    fingerprint = local_vocabulary.fingerprint()
    for step in steps:
        scene = step.array_scene
        if scene.vocabulary_fingerprint != fingerprint:
            raise ValueError('binary trajectory local vocabulary mismatch')
        groups = {}
        for kind, group in scene.groups.items():
            numbers = {name: {field.name: pools.add(getattr(number, field.name))
                              for field in fields(number)}
                       for name, number in group.numbers.items()}
            groups[kind] = dict(locations=pools.add(group.locations),
                                categories=pools.add(group.categories), numbers=numbers)
        layout = {name: pools.add(getattr(scene, name)) for name in (
            'relations', 'block_states', 'block_ids', 'record_indices',
            'map_indices', 'attachment_indices')}
        records.append(dict(scene=dict(references=refs(scene.references), groups=groups,
                                       scene_type=scene.scene_type, **layout),
                            references=refs(step.reference_table), action=step.action,
                            structure=step.structure.to_dict(), map_version=step.map_version,
                            terminal_outcome=step.terminal_outcome))
    metadata = dict(schema=BINARY_SCHEMA, vocabulary=asdict(local_vocabulary),
                    references=list(reference_ids), steps=records,
                    orders=pools.add(torch.tensor(orders, dtype=torch.int64)))
    raw_metadata = json.dumps(metadata, sort_keys=True, separators=(',', ':'),
                              allow_nan=False).encode()
    with BytesIO() as stream:
        np.savez(stream, allow_pickle=False,
                 metadata=np.frombuffer(raw_metadata, dtype=np.uint8), **pools.arrays())
        return stream.getvalue()


class _Reader:
    def __init__(self, arrays: dict[str, Tensor], references: tuple[str, ...]) -> None:
        self.arrays = arrays
        self.references = references

    def tensor(self, value: object, dtype: torch.dtype,
               shape: tuple[int, ...] | None = None) -> Tensor:
        data = _object(value)
        pool = self.arrays[_string(data['pool'])]
        offset = _integer(data['offset'])
        dimensions = tuple(_integer(item) for item in _list(data['shape']))
        size = 1
        for dimension in dimensions:
            if dimension < 0:
                raise ValueError('invalid binary tensor shape')
            size *= dimension
        if (pool.dtype != dtype or offset < 0 or offset + size > pool.numel() or
                (shape is not None and shape != dimensions)):
            raise ValueError('invalid binary tensor dtype, shape or offset')
        strides = []
        stride = 1
        for dimension in reversed(dimensions):
            strides.append(stride)
            stride *= max(dimension, 1)
        # One view operation per column; retain the pool's shared Tensor
        # storage so explicit DataLoader workers can still transfer it once.
        return pool.as_strided(dimensions, tuple(reversed(strides)), offset)

    def refs(self, value: object) -> tuple[str, ...]:
        return tuple(self.references[_integer(item)] for item in _list(value))


def _mappings(local: Vocabulary, target: Vocabulary) -> tuple[dict[str, Tensor], Tensor]:
    if (local.protocol, local.game_build) != (target.protocol, target.game_build):
        raise ValueError('binary vocabulary version mismatch')
    categories = {}
    for field, indices in local.category_indices.items():
        destination = target.category_indices.get(field, {})
        if any(value not in destination for value in indices):
            raise ValueError(f'target vocabulary is missing binary category: {field}')
        # Semantic IDs share one table across fields; a field's IDs can be sparse.
        mapping = torch.full((max(indices.values(), default=-1) + 1,), -1, dtype=torch.int64)
        if indices:
            mapping[torch.tensor(list(indices.values()))] = torch.tensor(
                [destination[value] for value in indices])
        categories[field] = mapping
    relations = {value: index for index, value in enumerate(target.relations)}
    if any(value not in relations for value in local.relations):
        raise ValueError('target vocabulary is missing binary relation')
    return categories, torch.tensor([relations[value] for value in local.relations],
                                    dtype=torch.int64)


def _scene(value: object, reader: _Reader, categories: dict[str, Tensor],
           relations: Tensor, fingerprint: str) -> ArraySceneInput:
    data = _object(value)
    references = reader.refs(data['references'])
    count = len(references)
    groups = {}
    for kind, value in _object(data['groups']).items():
        layout = LAYOUTS[kind]
        group = _object(value)
        locations = reader.tensor(group['locations'], torch.int64)
        if locations.ndim != 1:
            raise ValueError('invalid binary group locations')
        rows = len(locations)
        ids = reader.tensor(group['categories'], torch.int64, (rows, len(layout.categories)))
        ids = torch.stack([categories[f'{kind}:{field}'][ids[:, i]]
                           for i, field in enumerate(layout.categories)], dim=1) if (
                               layout.categories) else ids
        numeric = _object(group['numbers'])
        numbers: dict[str, ArrayNumber | ArrayDecimal] = {}
        for field in layout.numbers:
            number = _object(numeric[field])
            status = reader.tensor(number['status'], torch.uint8, (rows,))
            if field == 'amount':
                coefficient = reader.tensor(number['coefficient'], torch.int64, (rows, 2))
                sign = reader.tensor(number['sign'], torch.uint8, (rows,))
                scale = reader.tensor(number['scale'], torch.uint8, (rows,))
                numbers[field] = ArrayDecimal(coefficient, sign, scale, status)
            else:
                values = reader.tensor(number['values'], torch.int32, (rows,))
                numbers[field] = ArrayNumber(values, status)
        groups[kind] = ArrayGroup(locations, ids, numbers)
    edges = reader.tensor(data['relations'], torch.int64)
    if edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError('invalid binary relation shape')
    edges = edges.clone()
    edges[:, 1] = relations[edges[:, 1]]
    states = reader.tensor(data['block_states'], torch.int64, (len(BLOCK_ORDER) + 1,))
    block_ids = reader.tensor(data['block_ids'], torch.int64, (count,))
    outputs = [reader.tensor(data[name], torch.int64) for name in (
        'record_indices', 'map_indices', 'attachment_indices')]
    for output in outputs:
        if output.ndim != 1:
            raise ValueError('invalid binary output index shape')
    return ArraySceneInput(fingerprint, references, groups, edges, states, block_ids,
                           outputs[0], outputs[1], outputs[2], _string(data['scene_type']))


def _decode(raw: bytes, target_vocabulary: Vocabulary | None
            ) -> tuple[tuple[ArrayTraceStep, ...], tuple[int, ...]]:
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            encoded = archive['metadata']
            if encoded.dtype != np.uint8 or encoded.ndim != 1:
                raise ValueError('invalid binary metadata array')
            metadata = _object(json.loads(encoded.tobytes()))
            if metadata['schema'] != BINARY_SCHEMA:
                raise ValueError('unsupported binary trajectory schema')
            arrays = {}
            for name in archive.files:
                if name == 'metadata':
                    continue
                array = archive[name]
                if array.ndim != 1 or array.dtype.name != name:
                    raise ValueError('invalid binary dtype pool')
                tensor = torch.from_numpy(array)
                if tensor.dtype not in _ARRAY_DTYPES:
                    raise ValueError('invalid binary pool dtype')
                arrays[name] = tensor
        local = _vocabulary(metadata['vocabulary'])
        target = local if target_vocabulary is None else target_vocabulary
        categories, relations = _mappings(local, target)
        reader = _Reader(arrays, _strings(metadata['references']))
        records = _list(metadata['steps'])
        orders = reader.tensor(metadata['orders'], torch.int64, (len(records),))
        fingerprint = target.fingerprint()
        steps = []
        for raw_record in records:
            record = _object(raw_record)
            scene = _scene(record['scene'], reader, categories, relations, fingerprint)
            structure = ActionStructure.from_dict(_object(record['structure']))
            references = reader.refs(record['references'])
            action = None if record['action'] is None else _strings(record['action'])
            if structure.terminal or action is None:
                demonstration = None
            else:
                demonstration = structure.align_demonstration(action)
            version = record['map_version']
            if version is not None:
                version = _string(version)
            outcome = record.get('terminal_outcome')
            if outcome is not None and (type(outcome) not in (int, float) or outcome not in (0, 1)):
                raise ValueError('invalid terminal outcome')
            if outcome is not None and not structure.terminal:
                raise ValueError('nonterminal record contains terminal outcome')
            if structure.terminal and outcome is None:
                # arrays-v1 already retained the real terminal entity. Recover
                # its outcome without rebuilding observations or replaying games.
                group = scene.groups.get('terminal')
                kinds = target.category_indices.get('terminal:kind', {})
                if group is not None and group.categories.shape[0] == 1:
                    kind = int(group.categories[0, 0])
                    if kind == kinds.get('victory'):
                        outcome = 1.0
                    elif kind == kinds.get('defeat'):
                        outcome = 0.0
            steps.append(ArrayTraceStep(ActionSpace.from_structure(structure), action, structure,
                                         demonstration, references, scene, version,
                                         terminal_outcome=None if outcome is None else float(outcome)))
        return prepare_array_trajectory(steps, target), tuple(orders.tolist())
    except (BadZipFile, OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f'invalid binary trajectory: {error}') from error


def decode_binary_trajectory(raw: bytes, target_vocabulary: Vocabulary | None = None
                             ) -> tuple[ArrayTraceStep, ...]:
    """Read exact arrays and remap IDs in bulk; None preserves the local vocabulary."""
    return _decode(raw, target_vocabulary)[0]


def read_binary_trace_length(directory: Path, entry: 'CacheEntry') -> int:
    """Convert an old length index using metadata, without reading tensor pools."""
    from training.batching import training_positions
    from training.data.sql_cache import _load_sql_entry

    raw, _ = _load_sql_entry(directory, entry)
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            encoded = archive['metadata']
            if encoded.dtype != np.uint8 or encoded.ndim != 1:
                raise ValueError('invalid binary metadata array')
            metadata = _object(json.loads(encoded.tobytes()))
        if metadata['schema'] != BINARY_SCHEMA:
            raise ValueError('unsupported binary trajectory schema')
        records = _list(metadata['steps'])
        if len(records) != entry.steps:
            raise ValueError('binary trajectory step count mismatch')
        length = 0
        for index, value in enumerate(records):
            record = _object(value)
            terminal = _object(record['structure'])['terminal']
            if type(terminal) is not bool:
                raise ValueError('invalid terminal metadata')
            if terminal:
                if index != len(records) - 1 or record['action'] is not None:
                    raise ValueError('invalid terminal trajectory boundary')
            else:
                if record['action'] is None:
                    raise ValueError('supervision requires an action')
                length += 1
        return training_positions(length)
    except (BadZipFile, OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'invalid binary trajectory length: {error}') from error


def read_binary_trajectory(directory: Path, entry: 'CacheEntry') -> tuple[ArrayTraceStep, ...]:
    """Read one SQL array payload without checking raw or per-scene SHA again."""
    from training.data.sql_cache import _load_sql_entry

    if entry.payload_format != BINARY_SCHEMA or entry.storage != 'sqlite':
        raise ValueError('binary trajectory requires arrays-v1 SQL storage')
    if entry.vocabulary_fingerprint is None:
        raise ValueError('SQL trajectory is not finalized: missing global vocabulary binding')
    raw, vocabulary = _load_sql_entry(directory, entry)
    steps = decode_binary_trajectory(raw, vocabulary)
    if len(steps) != entry.steps:
        raise ValueError('binary trajectory step count mismatch')
    return steps


def decode_binary_trajectory_with_orders(
    raw: bytes, target_vocabulary: Vocabulary | None = None,
) -> tuple[tuple[ArrayTraceStep, ...], tuple[int, ...]]:
    """Expose original native positions for independently certified TD sidecars."""
    return _decode(raw, target_vocabulary)
