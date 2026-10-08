"""Run a local, concurrent PPO experiment from an imitation policy."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from autospire.monitoring.terminal import TrainingUI
from autospire.training.rl.config import config_from_dict, read_config
from autospire.training.rl.training import run_training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/rl/local.yaml'))
    parser.add_argument('--model')
    parser.add_argument('--output')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--rollout-size', type=int)
    parser.add_argument('--eval-every', type=int)
    parser.add_argument('--eval-games-per-character', type=int)
    parser.add_argument('--trackio', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--dashboard', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--compile-backend', choices=['inductor', 'aot_eager'])
    parser.add_argument('--diagnostics', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--probe-every', type=int)
    parser.add_argument('--probe-samples', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    raw = asdict(read_config(args.config))
    for key in raw:
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
    runtime = Path('.local/runtime/dotnet/dotnet').resolve()
    if runtime.is_file():
        os.environ.setdefault('AUTOSPIRE_DOTNET', str(runtime))
    try:
        with TrainingUI(manage_signals=False) as ui:
            result = run_training(config_from_dict(raw), resume=args.resume, ui=ui)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result['status'] == 'stopped':
            raise SystemExit(130)
    except KeyboardInterrupt:
        print('Stopped; resume from the last complete update with --resume.')
        raise SystemExit(130) from None


if __name__ == '__main__':
    main()
