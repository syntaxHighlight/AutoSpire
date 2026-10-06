"""Expand an imitation policy vocabulary using an explicit YAML configuration."""

import argparse
import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from autospire.policy_migration import migrate_policy


class ConfigLoader(yaml.SafeLoader):  # type: ignore[misc]
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[str, Any]:
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("configuration keys must be unique strings")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def read_config(path: Path) -> dict[str, Any]:
    raw = yaml.load(path.read_text(), Loader=ConfigLoader)
    if not isinstance(raw, dict):
        raise ValueError("migration configuration must be a mapping")
    unknown = raw.keys() - {"model", "catalog", "output", "seed", "max_entities"}
    if unknown:
        raise ValueError(f"unknown migration configuration fields: {sorted(unknown)}")
    for field in ("model", "catalog", "output"):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f"migration configuration {field} must be a nonempty path string")
    seed = raw.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("migration seed must be an integer in [0, 2**64)")
    max_entities = raw.get("max_entities")
    if max_entities is not None and (type(max_entities) is not int or max_entities < 1):
        raise ValueError("migration max_entities must be a positive integer or null")
    return {**raw, "seed": seed, "max_entities": max_entities}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    catalog = json.loads(Path(config["catalog"]).read_text())
    if not isinstance(catalog, dict):
        raise ValueError("catalogue must be a JSON mapping")
    manifest = migrate_policy(
        Path(config["model"]), catalog, Path(config["output"]), config["seed"],
        max_entities=config["max_entities"],
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
