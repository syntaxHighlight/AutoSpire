"""Atomic MLX state storage in safetensors with a validated JSON tree.

This is a storage format, not a model/workflow compatibility check. Callers must
validate their own state identity before applying the returned state. Mapping
keys must be strings; container identity and shared array identity are not saved.
"""

import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx

_FORMAT = 'autospire-mlx-checkpoint-v1'
_MAX_DEPTH = 64
_MAX_METADATA_BYTES = 16 * 1024 * 1024


def _encode(value: object, arrays: dict[str, mx.array], depth: int = 0) -> object:
    if depth > _MAX_DEPTH:
        raise ValueError('checkpoint state exceeds maximum nesting depth')
    if value is None:
        return ['none']
    if type(value) is bool or type(value) is int or type(value) is str:
        return [type(value).__name__, value]
    if isinstance(value, float) and type(value) is float:
        if not math.isfinite(value):
            raise ValueError('checkpoint scalar floats must be finite')
        return ['float', value]
    if isinstance(value, mx.array):
        name = f'array_{len(arrays)}'
        arrays[name] = value
        return ['array', name]
    if isinstance(value, Mapping):
        entries: list[object] = []
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError('checkpoint mapping keys must be strings')
            entries.append([key, _encode(item, arrays, depth + 1)])
        return ['dict', entries]
    if (type(value) is list or type(value) is tuple) and isinstance(value, (list, tuple)):
        return [type(value).__name__, [_encode(item, arrays, depth + 1) for item in value]]
    raise ValueError('unsupported checkpoint state value')


def _decode(value: object, arrays: dict[str, mx.array], used: set[str],
            depth: int = 0) -> object:
    if depth > _MAX_DEPTH:
        raise ValueError('checkpoint state exceeds maximum nesting depth')
    if not isinstance(value, list) or not value or not isinstance(value[0], str):
        raise ValueError('invalid checkpoint tree node')
    tag = value[0]
    if tag == 'none' and len(value) == 1:
        return None
    if len(value) != 2:
        raise ValueError('invalid checkpoint tree node')
    payload = value[1]
    if tag in ('bool', 'int', 'str'):
        expected = {'bool': bool, 'int': int, 'str': str}[tag]
        if type(payload) is expected:
            return payload
    elif tag == 'float':
        if isinstance(payload, float) and math.isfinite(payload):
            return payload
    elif tag == 'array':
        if isinstance(payload, str) and payload in arrays:
            used.add(payload)
            return arrays[payload]
    elif tag in ('list', 'tuple') and isinstance(payload, list):
        items = [_decode(item, arrays, used, depth + 1) for item in payload]
        return items if tag == 'list' else tuple(items)
    elif tag == 'dict' and isinstance(payload, list):
        result: dict[str, object] = {}
        for entry in payload:
            if (not isinstance(entry, list) or len(entry) != 2
                    or not isinstance(entry[0], str) or entry[0] in result):
                raise ValueError('invalid checkpoint mapping entry')
            result[entry[0]] = _decode(entry[1], arrays, used, depth + 1)
        return result
    raise ValueError('invalid checkpoint tree value or missing array')


def save(path: Path, state: Mapping[str, object]) -> None:
    """Atomically commit state in an existing directory, preserving old state on failure.

    The caller creates the parent directory and validates workflow compatibility.
    """
    if not isinstance(state, Mapping):
        raise ValueError('checkpoint state must be a mapping')
    arrays: dict[str, mx.array] = {}
    tree = json.dumps(_encode(state, arrays), ensure_ascii=True, allow_nan=False,
                      separators=(',', ':'))
    if len(tree.encode('utf-8')) > _MAX_METADATA_BYTES:
        raise ValueError('checkpoint metadata exceeds size limit')
    descriptor, filename = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            mx.save_safetensors(stream, arrays, metadata={'format': _FORMAT, 'tree': tree})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load(path: Path) -> dict[str, object]:
    """Read and fully validate this storage format before returning any state."""
    try:
        loaded: object = mx.load(path, format='safetensors', return_metadata=True)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ValueError('invalid checkpoint container')
        raw_arrays, metadata = loaded
        if (not isinstance(metadata, dict) or set(metadata) != {'format', 'tree'}
                or metadata['format'] != _FORMAT or not isinstance(metadata['tree'], str)):
            raise ValueError('unrecognized MLX checkpoint format')
        tree = metadata['tree']
        if len(tree.encode('utf-8')) > _MAX_METADATA_BYTES:
            raise ValueError('checkpoint metadata exceeds size limit')
        if not isinstance(raw_arrays, dict):
            raise ValueError('invalid checkpoint arrays')
        arrays: dict[str, mx.array] = {}
        for key, array in raw_arrays.items():
            if not isinstance(key, str) or not isinstance(array, mx.array):
                raise ValueError('invalid checkpoint array')
            arrays[key] = array
        encoded: object = json.loads(tree)
        used: set[str] = set()
        state = _decode(encoded, arrays, used)
        if not isinstance(state, dict) or set(arrays) != used:
            raise ValueError('invalid checkpoint root or unreferenced arrays')
        mx.eval(*arrays.values())
        return state
    except (RuntimeError, ValueError, RecursionError, OverflowError) as error:
        raise ValueError('invalid or incompatible MLX checkpoint') from error
