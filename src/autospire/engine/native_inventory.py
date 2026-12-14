"""Offline inventory of evidence shipped with the pinned Rust simulator."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def native_inventory(fork: Path, compared_ids: set[str]) -> dict[str, Any]:
    """Keep table definitions, pool references and critic symbols distinguishable."""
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

    kinds = sorted({key.partition(".")[0] for key in sources})
    differences = {}
    for kind in kinds:
        current = {key for key in sources if key.startswith(kind + ".")}
        old = {key for key in compared_ids if key.startswith(kind + ".")}
        differences[kind] = {
            "observed": len(current),
            "missing_from_catalog": sorted(current - old),
            "catalog_only_unverified": sorted(old - current),
            "shared_rule_change_unknown": sorted(old & current),
        }
    return {
        "version": manifest["version"], "game": game, "adapter": constants["ADAPTER"],
        "sha256": digests,
        "sources": {key: sorted(origins) for key, origins in sources.items()},
        "card_parameters": {key: [sorted(form["values"]) for form in card["forms"]] for key, card in cards.items()},
        "power_parameters": {key: sorted(power["stats"]) for key, power in actors["powers"].items()},
        "critic_moves": sorted(moves),
        "intents": sorted({intent for bank in actors["moves"].values() for row in bank.values() for intent in row}),
        "comparison": differences,
        "catalog_outside_scope": sorted(key for key in compared_ids if key.partition(".")[0] not in kinds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork", type=Path, default=Path("vendor/spire-sim"))
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog-24724944.json"))
    parser.add_argument("--packet", type=Path, help="Verify both identities against a saved native frame")
    args = parser.parse_args()
    raw = args.catalog.read_bytes()
    report = native_inventory(args.fork, set(json.loads(raw)["model_ids"]))
    report["compared_catalog_sha256"] = hashlib.sha256(raw).hexdigest()
    if args.packet:
        packet = args.packet.read_bytes()
        contract = json.loads(packet)["contract"]
        for key in ("game", "adapter"):
            if contract[f"{key}_assembly_sha256"] != report[key]:
                raise ValueError(f"{key} mismatch between {args.packet} and {args.fork}")
        report["verified_packet_sha256"] = hashlib.sha256(packet).hexdigest()
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
