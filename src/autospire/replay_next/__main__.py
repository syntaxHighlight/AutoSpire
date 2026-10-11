"""Compile v7 sources into verified IR, or play an IR package without its source."""

import argparse
import json
import os
from pathlib import Path

from autospire.replay_next.artifacts import atomic_json, replay_package, revalidate_package

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["check", "run", "compile", "status", "report", "validate", "replay"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/replays/ir-v1.yaml")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--dotnet", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--worker-timeout", type=float)
    parser.add_argument("--search-limit", type=int)
    parser.add_argument("--reload-limit", type=int)
    parser.add_argument("--recovery", choices=["auto", "off"])
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--records", type=Path, help="optional execution records JSON")
    args = parser.parse_args()
    try:
        if args.command in {"validate", "replay"}:
            if args.package is None or args.engine is None:
                parser.error("validate/replay require --package and --engine")
            if args.dotnet:
                os.environ["AUTOSPIRE_DOTNET"] = str(args.dotnet.resolve())
            if args.command == "validate":
                result = revalidate_package(args.package, args.engine, output=args.output)
            else:
                result = replay_package(args.package, args.engine)
                if args.records:
                    atomic_json(args.records, result["records"])
                result.pop("records", None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        from autospire.replay.config import load_config
        from autospire.replay_next.batch import RUN_FORMAT, check_batch, run_batch

        overrides = {key: getattr(args, key) for key in ("output", "engine", "dotnet", "workers",
                     "worker_timeout", "search_limit", "reload_limit", "recovery", "reuse")}
        if args.manifest:
            overrides["sources"] = [dict(name="v7", manifest=str(args.manifest), allow_unknown_environment=False)]
        config = load_config(args.config, overrides, root=ROOT)
        if args.command == "check":
            inputs = check_batch(config, ROOT)
            result = dict(status="preflight_ok", source_count=inputs["source_count"], output=config["output"])
        elif args.command in {"status", "report"}:
            output = Path(config["output"])
            if json.loads((output / "run.json").read_text()).get("format") != RUN_FORMAT:
                raise ValueError("not an IR batch output")
            report = json.loads((output / "status.json").read_text())
            result = report if args.command == "report" else report["summary"]
        else:
            report = run_batch(config, ROOT)
            result = dict(output=config["output"], **report["summary"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
