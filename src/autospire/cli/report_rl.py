"""Print a compact Chinese diagnostic report without starting or modifying training."""

import argparse
from pathlib import Path

from autospire.training.rl.config import read_config
from autospire.training.rl.report import report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rl/local.yaml"))
    parser.add_argument("--output", type=Path, help="Read this run instead of YAML output")
    args = parser.parse_args()
    output = args.output if args.output is not None else Path(read_config(args.config).output)
    print(report(output))


if __name__ == "__main__":
    main()
