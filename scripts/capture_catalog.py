"""Capture registered static model identifiers from the pinned local game build."""

import argparse
import hashlib
import json
from pathlib import Path

from autospire.engine import EngineClient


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
    source = Path(__file__).resolve().parents[1] / "integrations/sts2-cli/AutoSpireCatalog.cs"
    catalog["provenance"] = {
        "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
        "runtime": "9.0.20",
        "exporter_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scope": "static registered definitions only; no RNG or run-state snapshot",
    }
    args.output.write_text(json.dumps(catalog, indent=2) + "\n")
    print(len(catalog["model_ids"]), "registered models")


if __name__ == "__main__":
    main()
