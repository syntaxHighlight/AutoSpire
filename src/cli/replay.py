"""Compile v7 sources into executable IR, or play an IR package without its source."""

import argparse
import json
import os
import shlex
from pathlib import Path

from monitoring.replay_ir_progress import ir_progress
from replay.artifacts import exists, read_json
from replay.playback.package import replay_package
from replay.snapshot import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["check", "run", "resume", "runs", "status", "report", "audit", "replay"])
    parser.add_argument('--run-id', help='status/report/audit 选择已有运行；省略时选择最近一次')
    parser.add_argument("--config", type=Path,
                        help="共享 YAML 配置；批次命令默认 configs/replays/ir-sql.yaml")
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
    parser.add_argument("--session-reuse", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cache-adjacent", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--replay-evidence-profile", choices=["full", "core_v1"])
    parser.add_argument("--probe-cache", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--records", type=Path, help="optional execution records JSON")
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True,
                        help='运行或隔离复播时显示 Rich 进度（stderr）')
    parser.add_argument('--initial', type=Path, help='audit 对照的先前批次目录')
    args = parser.parse_args(argv)
    try:
        from replay.config import load_config
        from replay.jobs.runs import list_runs, resolve_run

        if args.run_id is not None and args.command not in {'status', 'report', 'audit', 'resume'}:
            parser.error('--run-id only applies to status/report/audit/resume')

        if args.command == "replay":
            if any(getattr(args, key) is not None for key in
                   ('session_reuse', 'cache_adjacent', 'replay_evidence_profile', 'probe_cache')):
                parser.error("构建优化覆盖参数仅用于批次；单包复播遵循包内 start 并使用 fresh 进程")
            if args.config is not None:
                config = load_config(args.config, dict(engine=args.engine, dotnet=args.dotnet), root=ROOT)
                args.engine, args.dotnet = Path(config['engine']), Path(config['dotnet'])
            if args.package is None or args.engine is None:
                parser.error("replay requires --package and --engine (or --config)")
            if args.dotnet:
                os.environ["AUTOSPIRE_DOTNET"] = str(args.dotnet.resolve())
            result = replay_package(args.package, args.engine,
                                    retain_observations=args.records is not None)
            if args.records:
                atomic_json(args.records, result["records"])
            result.pop("records", None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        from replay.jobs.batch import RUN_FORMAT, check_batch, run_batch

        overrides = {key: getattr(args, key) for key in ("output", "engine", "dotnet", "workers",
                     "worker_timeout", "search_limit", "backtrack_limit", "reload_limit", "recovery", "reuse", "initialization", "initialization_history",
                     "session_reuse", "cache_adjacent", "replay_evidence_profile", "probe_cache")}
        if args.manifest:
            overrides["sources"] = [dict(name="v7", manifest=str(args.manifest), allow_unknown_environment=False)]
        config = load_config(args.config or ROOT / "configs/replays/ir-sql.yaml", overrides, root=ROOT)
        if args.command == 'runs':
            print(json.dumps(list_runs(Path(config['output'])), ensure_ascii=False, indent=2))
            return 0
        if args.command in {'audit', 'status', 'report', 'resume'}:
            output = resolve_run(Path(config['output']), args.run_id,
                                 prefer_latest=config['output_mode'] == 'runs')
            config['output'] = str(output)
            if not exists(output / 'run.json'):
                raise ValueError(
                    f'目录 {output} 中没有运行记录。check 只做预检查，不生成批次结果。'
                    f'请先运行 python -m cli.replay run --output {shlex.quote(str(output))}，'
                    '或用 --output 指向已有运行目录；audit 请在 run 完成后执行。')
        if args.command == 'resume':
            saved = read_json(Path(config['output']) / 'run.json')
            if saved.get('format') != RUN_FORMAT:
                raise ValueError('not an IR batch output')
            # Defaults and the YAML used to locate a run must not replace its
            # pinned source cohort. Explicit CLI values still apply on resume.
            resumed = dict(saved['config'])
            resumed.update({key: config[key] for key, value in overrides.items()
                            if value is not None and key != 'output'})
            with ir_progress(enabled=args.progress) as update:
                report = run_batch(resumed, ROOT, on_progress=update, resume=True)
            print(json.dumps(dict(output=report['output'], **report['summary']), ensure_ascii=False, indent=2))
            return 0
        if args.command == 'audit':
            from replay.jobs.audit import audit

            request = argparse.Namespace(run=Path(config['output']), initial=args.initial,
                manifest=args.manifest,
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
            if read_json(output / "run.json").get("format") != RUN_FORMAT:
                raise ValueError("not an IR batch output")
            report = read_json(output / "status.json")
            result = report if args.command == "report" else report["summary"]
        else:
            with ir_progress(enabled=args.progress) as update:
                report = run_batch(config, ROOT, on_progress=update)
            result = dict(output=report.get('output', config["output"]), **report["summary"])
            if report.get('run_id') is not None:
                result['run_id'] = report['run_id']
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == 'audit' and report.get('audit_errors', 0):
            return 1
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
