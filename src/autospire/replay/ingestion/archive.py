"""Archive v6/v7 journals independently of replay or training eligibility.

The archive manifest is deliberately not a conversion manifest. Gameplay mods,
missing environment evidence, console commands and partial captures are retained
as evidence, never silently promoted to training candidates.
Source screening shares the archive parse pass. candidates-manifest.json lists
only sources passing preliminary screening; engine validation is still required.
Resuming also refreshes screening of existing archives during checksum verification.

For local v0.111.0-v7 acquisition, use --game-version v0.111.0
--recorder-version 7 --refresh-index. Repeating the command verifies and reuses
completed files. --submitted-since optionally excludes earlier upload dates.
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
    parser.add_argument(
        "--refresh-index", action="store_true", help="Discover newly listed sources"
    )
    parser.add_argument("--api-key-file", type=Path, help="Private local key file; never logged")
    parser.add_argument(
        "--recorder-version",
        type=int,
        choices=(6, 7),
        action="append",
        help="Recorder versions to retain; repeat to select both (default: 6 and 7)",
    )
    parser.add_argument(
        "--max-downloads", type=int, help="Maximum source downloads in this invocation"
    )
    parser.add_argument("--submitted-since", help="Inclusive UTC source-upload boundary (ISO 8601)")
    parser.add_argument(
        "--old-version-streak",
        type=int,
        default=50,
        help="For v7-only archives, stop after this many consecutive confirmed older "
        "recorder versions in upload-time order (default: 50; 0 disables). "
        "Heuristic: earlier v7 uploads may remain unexamined.",
    )
    parser.add_argument("--max-candidates", type=int, default=20000)
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=1024 * 1024 * 1024,
        help="Cumulative journal transfer budget across resumes; checked between batches, "
        "so in-flight requests can exceed it. Raise to continue a paused dataset.",
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--requests-per-minute", type=float)
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable terminal progress on stderr"
    )
    args = parser.parse_args()
    collect_archive(args)


if __name__ == "__main__":
    main()
