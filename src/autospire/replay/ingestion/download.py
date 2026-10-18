"""Enumerate public replay candidates and screen journals before engine replay.

Resumable, globally paced requests. Output stays in the requested dataset;
ready means eligible for conversion, never that a replay has been validated.
"""

import argparse
from pathlib import Path

from autospire.replay.ingestion.candidates import collect_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, help="Optional existing source cache")
    parser.add_argument("--max-candidates", type=int, default=6000)
    parser.add_argument("--max-downloads", type=int, default=6000)
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=1024 * 1024 * 1024,
        help="Cumulative journal transfer budget across resumes; checked between batches, "
        "so in-flight requests can exceed it. Raise to continue a paused dataset.",
    )
    parser.add_argument("--api-key-file", type=Path, help="Private local key file; never logged")
    parser.add_argument("--requests-per-minute", type=float)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable terminal progress on stderr"
    )
    parser.add_argument(
        "--refresh-index",
        action="store_true",
        help="Re-enumerate public candidates while retaining source screening and cached journals",
    )
    args = parser.parse_args()
    collect_candidates(args)


if __name__ == "__main__":
    main()
