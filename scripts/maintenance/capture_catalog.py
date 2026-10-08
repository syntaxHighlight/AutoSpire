"""Capture registered static model identifiers from the pinned local game build."""

import argparse
import json
from pathlib import Path

from autospire.game.engine import EngineClient
from autospire.training.data.provenance import engine_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with EngineClient(args.engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "ascension": 0,
                "seed": "autospire-catalog-08",
            }
        )
        catalog = client.request({"cmd": "autospire_catalog"})
    catalog["provenance"] = {
        **engine_provenance(args.engine),
        "runtime": "9.0.20",
        "scope": "static registered definitions only; no RNG or run-state snapshot",
    }
    args.output.write_text(json.dumps(catalog, indent=2) + "\n")
    print(len(catalog["model_ids"]), "registered models")


if __name__ == "__main__":
    main()
