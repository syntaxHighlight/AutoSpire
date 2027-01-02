"""Offline Rust snapshot inventory & mechanism-review audit helpers (test-only)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from autospire.engine.native import load_native_extension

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
