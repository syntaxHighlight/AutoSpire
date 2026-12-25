"""Thin Python wrapper over the Rust SSOT vocabulary builder (`PyVocabulary.install_default`)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autospire.engine.native import load_native_extension
from autospire.json_types import JSONObject
from autospire.recipes import RecipeRows
from autospire.representation.scene_schema import SECTIONS

_REVIEW = Path("data/static/v115-mechanisms.json")
_REQUIRED_EFFECT_FIELDS = frozenset(("operation", "trigger", "target"))
_OPTIONAL_EFFECT_FIELDS = frozenset(("parameter", "object", "condition"))
_EFFECT_FIELDS = _REQUIRED_EFFECT_FIELDS | _OPTIONAL_EFFECT_FIELDS
_TAG_FIELDS = frozenset(("operation", "trigger", "target", "condition"))
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def native_inventory(fork: Path) -> dict[str, Any]:
    """Read table definitions, pool references, and critic symbols from pinned Rust snapshots."""
    module = "spire_native/src/sim/mod.rs"
    source = (fork / module).read_bytes()
    constants = dict(re.findall(r'pub const (GAME|ADAPTER): &str = "([0-9a-f]{64})";', source.decode()))
    game = constants["GAME"]
    digests = {module: hashlib.sha256(source).hexdigest()}

    def snapshot(suffix: str) -> dict[str, Any]:
        path = Path("versions", game + suffix + ".json")
        data = (fork / path).read_bytes()
        digests[str(path)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    manifest = snapshot("")
    cards = snapshot(".cards")
    actors = snapshot(".actors")
    characters = snapshot(".characters")
    rooms = snapshot(".rooms")
    rewards = snapshot(".rewards")
    if {manifest["assembly_sha256"], actors["game"], rooms["game"]} != {game}:
        raise ValueError("Rust GAME and inventory snapshot identities disagree")
    if characters.keys() != rewards.keys() or characters.keys() != rooms["relics"].keys():
        raise ValueError("Character, reward and relic pools disagree")

    sources: dict[str, set[str]] = defaultdict(set)

    def add(kind: str, key: str, origin: str) -> None:
        if not key.startswith(kind + "."):
            raise ValueError(f"{origin}: expected {kind} ID, got {key!r}")
        sources[key].add(origin)

    for key in cards:
        add("CARD", key, "cards")
    for key, power in actors["powers"].items():
        if power["id"] != key:
            raise ValueError(f"Inconsistent power ID: {key}")
        add("POWER", key, "actors.powers")
    moves = {"STUNNED"}
    for monster, skills in actors["moves"].items():
        add("MONSTER", monster, "actors.moves")
        moves.update(f"MOVE:{monster.removeprefix('MONSTER.')}.{name}" for name in skills)
    for character, start in characters.items():
        add("CHARACTER", character, "characters")
        for card in start["deck"]:
            add("CARD", card, "characters.deck")
        for relic in start["relics"]:
            add("RELIC", relic, "characters.relics")
        for item in rooms["relics"][character]:
            add("RELIC", item["id"], "rooms.relics")
        for pool, kind in (("cards", "CARD"), ("potions", "POTION")):
            for item in rewards[character][pool]:
                add(kind, item["id"], "rewards." + pool)
    for item in rooms["shared_relics"]:
        add("RELIC", item["id"], "rooms.shared_relics")
    for event in rooms["shared_ancients"]:
        add("EVENT", event, "rooms.shared_ancients")
    for act, pools in rooms["acts"].items():
        add("ACT", act, "rooms.acts")
        for pool in ("ancients", "events"):
            for event in pools[pool]:
                add("EVENT", event, "rooms." + pool)
        for pool in ("weak", "normal", "elite"):
            for encounter in pools[pool]:
                add("ENCOUNTER", encounter["id"], "rooms." + pool)
        for encounter in pools["bosses"]:
            add("ENCOUNTER", encounter, "rooms.bosses")

    return {
        "version": manifest["version"],
        "game": game,
        "adapter": constants["ADAPTER"],
        "sha256": digests,
        "sources": {key: sorted(origins) for key, origins in sources.items()},
        "card_parameters": {key: [sorted(form["values"]) for form in card["forms"]] for key, card in cards.items()},
        "power_parameters": {key: sorted(power["stats"]) for key, power in actors["powers"].items()},
        "critic_moves": sorted(moves),
        "intents": sorted({intent for bank in actors["moves"].values() for row in bank.values() for intent in row}),
    }


def reviewed_effects(
    repository: Path,
    review_path: Path = _REVIEW,
    *,
    fork: Path | None = None,
    ext: Any = None,
) -> dict[str, list[dict[str, str]]]:
    """Keep native effect order and reviewed empty sets. Never import candidate metadata."""
    resolved = review_path if review_path.is_absolute() else repository / review_path
    data = json.loads(resolved.read_bytes())
    catalog_meta: dict[str, Any] | None = None
    if ext is not None:
        catalog_meta = json.loads(ext.training_catalog())
    else:
        try:
            catalog_meta = json.loads(load_native_extension(fork).training_catalog())
        except FileNotFoundError:
            catalog_meta = None
    if catalog_meta is not None:
        for identity in ("game", "adapter"):
            if catalog_meta[identity] != data[identity]:
                raise ValueError(f"Mechanism review {identity} does not match the Rust simulator")
    else:
        fork_root = fork if fork is not None else (repository / "vendor/spire-sim")
        source = (fork_root / "spire_native/src/sim/mod.rs").read_text()
        for identity in ("game", "adapter"):
            if f'pub const {identity.upper()}: &str = "{data[identity]}";' not in source:
                raise ValueError(f"Mechanism review {identity} does not match the Rust simulator")

    result: dict[str, list[dict[str, str]]] = {}
    for key, review in data["reviews"].items():
        status = review["status"]
        if status == "unreviewed":
            continue
        effects = review["effects"]
        if status not in {"partial", "reviewed"} or not review["rule"] or (status == "partial" and not effects):
            raise ValueError(f"{key}: incomplete mechanism review")
        for effect in effects:
            if not isinstance(effect, dict) or not _REQUIRED_EFFECT_FIELDS <= effect.keys() <= _EFFECT_FIELDS:
                raise ValueError(f"{key}: invalid public effect")
            for field, value in effect.items():
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key}: invalid public effect field {field!r}")
                if field in _TAG_FIELDS and not _IDENTIFIER.fullmatch(value):
                    raise ValueError(f"{key}: invalid mechanism tag {field}={value!r}")
        result[key] = effects
    return result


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
    "native_inventory",
    "numeric_symbol_ids",
    "reviewed_effects",
    "vocabulary_symbols",
]
