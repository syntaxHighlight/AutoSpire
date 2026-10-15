"""Compile v7 sources into executable IR, or play an IR package without its source."""

import argparse
import json
import os
import shlex
from pathlib import Path

from autospire.monitoring.replay_ir_progress import ir_progress
from autospire.replay_next.artifacts import atomic_json, replay_package, revalidate_package

ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["check", "run", "status", "report", "audit", "validate", "replay"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/replays/ir-victories.yaml")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--dotnet", type=Path)
    parser.add_argument("--initialization", choices=["off", "infer"],
                        help="在构建阶段按来源证据筛选有界初始化候选（默认 off）")
    parser.add_argument("--initialization-history", help="候选排序历史：auto（默认，随建随用）、off 或固定历史批次目录")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--worker-timeout", type=float)
    parser.add_argument("--search-limit", type=int)
    parser.add_argument("--backtrack-limit", type=int)
    parser.add_argument("--reload-limit", type=int)
    parser.add_argument("--recovery", choices=["auto", "off"])
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None,
                        help="构建后额外独立复播验收（默认关闭）")
    parser.add_argument("--package", type=Path)
    parser.add_argument("--records", type=Path, help="optional execution records JSON")
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True,
                        help='运行或隔离复播时显示 Rich 进度（stderr）')
    parser.add_argument('--initial', type=Path, help='audit 对照的先前批次目录')
    parser.add_argument('--baseline', type=Path, help='audit 使用的旧实现基线')
    args = parser.parse_args(argv)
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
                     "worker_timeout", "search_limit", "backtrack_limit", "reload_limit", "recovery", "reuse", "initialization", "initialization_history", "verify")}
        if args.manifest:
            overrides["sources"] = [dict(name="v7", manifest=str(args.manifest), allow_unknown_environment=False)]
        config = load_config(args.config, overrides, root=ROOT)
        if args.command in {'audit', 'status', 'report'}:
            output = Path(config['output'])
            if not (output / 'run.json').is_file():
                raise ValueError(
                    f'目录 {output} 中没有运行记录 run.json。check 只做预检查，不生成批次结果。'
                    f'请先运行 python -m autospire.cli.replay run --output {shlex.quote(str(output))}，'
                    '或用 --output 指向已有运行目录；audit 请在 run 完成后执行。')
        if args.command == 'audit':
            from autospire.replay_next.audit import audit

            request = argparse.Namespace(run=Path(config['output']), initial=args.initial,
                manifest=args.manifest,
                baseline=args.baseline,
                output=Path(config['output']) / 'regression.json', workers=config['workers'],
                timeout=config['worker_timeout'])
            with ir_progress(enabled=args.progress) as update:
                report = audit(request, on_progress=update)
            result = {k: v for k, v in report.items() if k not in {'rows', 'conditions'}}
        elif args.command == "check":
            inputs = check_batch(config, ROOT)
            result = dict(status="preflight_ok", source_count=inputs["source_count"], output=config["output"])
        elif args.command in {"status", "report"}:
            output = Path(config["output"])
            if json.loads((output / "run.json").read_text()).get("format") != RUN_FORMAT:
                raise ValueError("not an IR batch output")
            report = json.loads((output / "status.json").read_text())
            result = report if args.command == "report" else report["summary"]
        else:
            with ir_progress(enabled=args.progress) as update:
                report = run_batch(config, ROOT, on_progress=update)
            result = dict(output=config["output"], **report["summary"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == 'audit' and report.get('audit_errors', 0):
            return 1
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
