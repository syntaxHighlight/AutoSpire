"""Bind autonomous evaluation to a checkpoint and all admitted training sources."""

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from monitoring.terminal import TrainingUI
from policy.scene_trace import SceneTracePolicy
from training.evaluation import (
    EvaluationConfig,
    EvaluationReport,
    evaluate_games,
    evaluation_config_identity,
    evaluation_engine_identity,
)


def evaluation_config(args: argparse.Namespace) -> EvaluationConfig:
    return EvaluationConfig(games_per_character=args.eval_games, ascension=args.eval_ascension,
                            seed=args.eval_seed, workers=args.eval_workers,
                            max_actions=args.eval_max_actions, max_seconds=args.eval_timeout,
                            engine_timeout=args.eval_request_timeout)


def prepare_engine(args: argparse.Namespace) -> str:
    """Fail before training when the enabled evaluator cannot launch."""
    if args.eval_dotnet:
        os.environ['AUTOSPIRE_DOTNET'] = str(Path(args.eval_dotnet).resolve(strict=True))
    return evaluation_engine_identity(Path(args.eval_engine))


def model_identity(model: SceneTracePolicy) -> str:
    digest = hashlib.sha256(json.dumps(model.policy_config.to_dict(), sort_keys=True).encode())
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_games(args: argparse.Namespace, model: SceneTracePolicy, ui: TrainingUI, *,
              epoch: int, engine_identity: str,
              on_progress: Callable[[EvaluationReport], None] | None = None) -> dict[str, Any]:
    config = evaluation_config(args)
    if (args.dataset / 'preprocessing.sqlite3').exists():
        from training.preprocessing.loading import read_manifest

        manifest = read_manifest(args.dataset)
    else:
        manifest = json.loads((args.dataset / 'trace-manifest.json').read_text())
    rows = manifest['runs']
    seeds: set[str] = set()
    players: set[str] = set()
    for row in rows:
        for key, identities in (('seed_hash', seeds), ('player_group', players)):
            value = row.get(key)
            if key == 'player_group' and value is None:
                continue
            if (not isinstance(value, str) or len(value) != 64
                    or any(character not in '0123456789abcdef' for character in value)):
                raise ValueError(f'invalid training source {key}: expected a SHA-256 identity')
            identities.add(value)
    identity = model_identity(model)
    suite = hashlib.sha256((evaluation_config_identity(config) + engine_identity).encode()).hexdigest()
    destination = args.output / 'evaluations' / f'epoch-{epoch:04d}-{identity[:12]}-{suite[:12]}'
    ui.stage(f'自主游玩评估 · epoch {epoch}',
             len(config.characters) * config.games_per_character)

    def progress(report: EvaluationReport) -> None:
        metrics = report.metrics()
        values: dict[str, object] = {
            '评估局数': f'{len(report.results)}/{report.expected_games}',
            '胜 / 负 / 超时 / 引擎错误': ' / '.join(str(int(metrics[key])) for key in (
                'victory', 'death', 'timeout', 'engine_error')),
            '评估对应 epoch': epoch,
        }
        if 'macro_win_rate' in metrics:
            values['角色等权胜率'] = f'{metrics["macro_win_rate"]:.1%}'
        ui.summary(values)
        ui.update(completed=len(report.results))
        if on_progress is not None:
            on_progress(report)

    report = evaluate_games(model, config, engine=Path(args.eval_engine),
                            output_dir=destination, checkpoint_identity=identity,
                            training_seed_hashes=frozenset(seeds),
                            training_player_groups=frozenset(players),
                            engine_identity=engine_identity, on_progress=progress)
    return dict(metrics=report.metrics(), complete=report.complete, suite=suite,
                results_path=str(destination / 'evaluation.json'), identity=report.identity)
