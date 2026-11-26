"""Canonical identities for public observations and evidence."""

import hashlib

import rfc8785

from autospire.json_types import JSONObject, JSONValue


def _wire_numbers(value: JSONValue) -> JSONValue:
    if isinstance(value, dict):
        return {key: _wire_numbers(row) for key, row in value.items()}
    if isinstance(value, list):
        return [_wire_numbers(row) for row in value]
    if type(value) is int and abs(value) >= 2**53:
        # Protobuf Value and the public JSON contract use IEEE 754 binary64.
        return float(value)
    return value


def canonical_json(value: JSONValue) -> bytes:
    try:
        return rfc8785.dumps(value)
    except rfc8785.IntegerDomainError:
        return rfc8785.dumps(_wire_numbers(value))


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def is_content_id(text: object) -> bool:
    return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def content_id(kind: str, value: JSONValue) -> str:
    envelope: JSONObject = {"kind": kind, "value": value}
    return digest_bytes(canonical_json(envelope))
