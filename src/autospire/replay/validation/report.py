"""Validate a complete conversion batch and write its acceptance report."""

import argparse
import json
from pathlib import Path

from autospire.replay.validation.acceptance import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-unknown-environment", action="store_true")
    args = parser.parse_args()
    report = build_report(args.dataset, allow_unknown_environment=args.allow_unknown_environment)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("counts", "categories")}))


if __name__ == "__main__":
    main()
