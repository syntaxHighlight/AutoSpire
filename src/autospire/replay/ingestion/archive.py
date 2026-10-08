"""Archive v6/v7 journals independently of replay or training eligibility.

The archive manifest is deliberately not a conversion manifest. Gameplay mods,
missing environment evidence, console commands and partial captures are retained
as evidence, never silently promoted to training candidates.
"""

import argparse
from pathlib import Path

from autospire.replay.ingestion.archival import collect_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--game-version", choices=("v0.110.0", "v0.111.0"), required=True)
    parser.add_argument("--cache-manifest", type=Path, action="append", default=[])
    parser.add_argument("--source-index", type=Path)
    parser.add_argument("--submitted-since", help="Inclusive UTC source-upload boundary (ISO 8601)")
    parser.add_argument("--max-candidates", type=int, default=20000)
    parser.add_argument("--max-body-bytes", type=int, default=1024 * 1024 * 1024)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--requests-per-minute", type=float)
    args = parser.parse_args()
    collect_archive(args)


if __name__ == "__main__":
    main()
