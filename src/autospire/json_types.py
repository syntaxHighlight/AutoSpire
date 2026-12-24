"""JSON values shared by the engine and policy boundaries."""

import json
import os
import tempfile
from pathlib import Path
from typing import cast

type JSONValue = None | bool | int | float | str | list[JSONValue] | JSONObject
type JSONObject = dict[str, JSONValue]


def _reject_constant(value: str) -> JSONValue:
    raise ValueError(f"Invalid JSON numeric literal {value}")


def load_json(data: str | bytes) -> JSONValue:
    return cast(JSONValue, json.loads(data, parse_constant=_reject_constant))


def json_object(value: JSONValue, name: str) -> JSONObject:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(
    path: Path,
    value: JSONValue,
    *,
    durable: bool = False,
    overwrite: bool = False,
    sort_keys: bool = False,
) -> None:
    data = (
        json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        + b"\n"
    )
    if overwrite:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete_on_close=False) as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
            stream.close()
            os.replace(Path(stream.name), path)
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
            os.link(stream.name, path)
    if durable:
        _sync_directory(path.parent)
