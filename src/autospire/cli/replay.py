"""统一重放入口：YAML 配置，命令行覆盖；固定代码和引擎后可安全续跑。"""
import argparse
import json
import subprocess
from pathlib import Path

from autospire.replay.batch import check_inputs, check_output, execute, status
from autospire.replay.config import load_config

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=['check', 'run', 'status', 'report'])
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/replays/local.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--dotnet', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--worker-timeout', type=float, help='每条来源转换的总超时，秒')
    parser.add_argument('--reload-limit', type=int, help='每次原生执行允许的恢复次数')
    parser.add_argument('--search-limit', type=int, help='额外候选重放和引擎启动上限，0 关闭重试')
    parser.add_argument('--recovery', choices=['auto', 'off'])
    parser.add_argument('--include-noncombat', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--reuse', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--source', action='append', help='只处理指定数据组；可重复指定')
    args = parser.parse_args(argv)
    overrides = {k: v for k, v in vars(args).items() if k not in {'command', 'config', 'source'}}
    try:
        config = load_config(args.config, overrides, root=ROOT)
        if args.source and set(args.source) - {s['name'] for s in config['sources']}:
            raise ValueError('未知数据组：' + ', '.join(args.source))
        if args.command == 'check':
            inputs = check_inputs(config, ROOT)
            check_output(config, inputs)
            print(json.dumps({'config': config, 'source_count': inputs['source_count'],
                              'status': 'preflight_ok'}, ensure_ascii=False, indent=2))
        elif args.command == 'status':
            print(json.dumps(status(config, args.source), ensure_ascii=False, indent=2))
        else:
            execute(config, ROOT, report_only=args.command == 'report', names=args.source)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
