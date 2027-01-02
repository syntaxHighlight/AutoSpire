"""Thin Python wrapper over the Rust SSOT vocabulary builder (`PyVocabulary.install_default`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autospire.json_types import JSONObject
from autospire.recipes import RecipeRows
from autospire.representation.scene_schema import SECTIONS

_REVIEW = Path("data/static/v115-mechanisms.json")


@dataclass(frozen=True, slots=True)
class FrozenVocabulary:
    vocabulary_id: str
    payload: bytes
    table_size: int
    definitions: tuple[str, ...]
    moves: tuple[str, ...]


class InstalledVocabulary:
    """Own a shared immutable Rust allocation for the lifetime of the policy."""

    def __init__(self, ext: Any, plan: FrozenVocabulary, *, _raw: Any = None) -> None:
        self._ext = ext
        self.plan = plan
        self._raw = _raw if _raw is not None else ext.PyVocabulary.install(plan.payload.decode())

    @property
    def vocabulary_id(self) -> str:
        return self.plan.vocabulary_id

    @property
    def table_size(self) -> int:
        return self.plan.table_size

    @property
    def definitions(self) -> tuple[str, ...]:
        return self.plan.definitions

    @property
    def moves(self) -> tuple[str, ...]:
        return self.plan.moves

    @classmethod
    def load(
        cls,
        ext: Any,
        repository: Path,
        fork: Path,
        *,
        overrides: dict[str, Any] | None = None,
        mechanisms_path: Path | None = _REVIEW,
    ) -> InstalledVocabulary:
        mech_arg: str | None = None
        if mechanisms_path is not None:
            resolved = mechanisms_path if mechanisms_path.is_absolute() else repository / mechanisms_path
            mech_arg = str(resolved)
        overrides_arg = json.dumps(overrides, allow_nan=False) if overrides is not None else None
        raw = ext.PyVocabulary.install_default(str(fork), mech_arg, overrides_arg)
        plan = FrozenVocabulary(
            vocabulary_id=raw.vocabulary_id,
            payload=raw.metadata_json.encode(),
            table_size=raw.table_size,
            definitions=tuple(raw.definitions),
            moves=tuple(raw.moves),
        )
        return cls(ext, plan, _raw=raw)

    def inspect(self, record: dict[str, Any]) -> RecipeRows:
        """Diagnostic only. Project one record through the installed native encoder."""
        raw = self._raw.inspect(json.dumps(record, allow_nan=False))
        offsets, ids, weights = json.loads(raw)
        return RecipeRows(
            len(offsets) - 1,
            np.asarray(offsets, np.uint32),
            np.asarray(ids, np.uint32),
            np.asarray(weights, np.float32),
        )


def _symbols_from_payload(payload: object, table_size: int) -> tuple[str, ...]:
    if not isinstance(payload, dict) or not isinstance(ids := payload.get("ids"), dict):
        raise ValueError("Vocabulary payload missing 'ids' mapping")
    inv = {int(idx): str(sym) for sym, idx in ids.items()}
    expected = table_size - 1
    if len(inv) != expected:
        raise ValueError(f"Vocabulary symbol table length {len(inv)} does not match table_size - 1 ({expected})")
    return tuple(inv[i] for i in range(1, table_size))


def _try_vocabulary_symbols(vocabulary: InstalledVocabulary) -> tuple[str, ...] | None:
    try:
        payload = json.loads(vocabulary.plan.payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("ids"), dict):
        return None
    return _symbols_from_payload(payload, vocabulary.table_size)


def vocabulary_symbols(vocabulary: InstalledVocabulary) -> tuple[str, ...]:
    """Return the ordered 1-based entity symbol table (indices 1..table_size-1) for a vocabulary."""
    payload = json.loads(vocabulary.plan.payload.decode("utf-8"))
    return _symbols_from_payload(payload, vocabulary.table_size)


def numeric_symbol_ids(vocabulary: InstalledVocabulary) -> tuple[int, ...] | None:
    """Return 1-based symbol indices for numeric (`num:*`) vocabulary entries, or None for stub payloads."""
    symbols = _try_vocabulary_symbols(vocabulary)
    if symbols is None:
        return None
    return tuple(i + 1 for i, sym in enumerate(symbols) if sym.startswith("num:"))


def checkpoint_vocabulary_metadata(
    vocabulary: InstalledVocabulary, move_id: str, critic_move_count: int,
) -> JSONObject:
    """Build self-describing checkpoint vocabulary metadata including ordered symbols and critic moves."""
    meta: JSONObject = {
        "recipeVocabularyID": vocabulary.vocabulary_id,
        "tableSize": vocabulary.table_size,
        "criticMoveVocabularyID": move_id,
        "criticMoveCount": critic_move_count,
    }
    symbols = _try_vocabulary_symbols(vocabulary)
    if symbols is not None:
        meta["symbols"] = list(symbols)
    if vocabulary.moves:
        meta["moves"] = list(vocabulary.moves)
    return meta


__all__ = [
    "SECTIONS",
    "FrozenVocabulary",
    "InstalledVocabulary",
    "checkpoint_vocabulary_metadata",
    "numeric_symbol_ids",
    "vocabulary_symbols",
]
