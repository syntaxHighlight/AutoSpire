"""Bind autonomous evaluation to a checkpoint and all admitted training sources."""

import argparse
import hashlib
import json
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from monitoring.terminal import TrainingUI
from policy.scene_trace import SceneTracePolicy
from training.evaluation import (
    EvaluationConfig,
    EvaluationReport,
    evaluate_games,
    evaluation_config_identity,
    evaluation_engine_identity,
    resolve_evaluation_config,
)


def evaluation_config(args: argparse.Namespace, *, ascension: int | None = None) -> EvaluationConfig:
    """Build one difficulty; suite orchestration supplies ascension explicitly."""
    return EvaluationConfig(games_per_character=args.eval_games,
                            ascension=args.eval_ascension if ascension is None else ascension,
                            seed=args.eval_seed, workers=args.eval_workers,
                            batch_size=args.eval_batch_size,
                            batch_wait_ms=args.eval_batch_wait_ms,
                            decision_mode=args.eval_decision_mode, precision=args.eval_precision,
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
              round_index: int = 1, global_step: int | None = None,
              on_progress: Callable[[EvaluationReport, int], None] | None = None) -> dict[str, Any]:
    """Evaluate each difficulty independently, retaining single-difficulty journals."""
    configured = getattr(args, 'eval_ascensions', None)
    ascensions = configured if configured is not None else [args.eval_ascension]
    identity = model_identity(model)
    evaluations = []
    for ascension in ascensions:
        def progress(report: EvaluationReport) -> None:
            if on_progress is not None:
                on_progress(report, ascension)

        evaluations.append(_run_games(
            args, model, ui, config=evaluation_config(args, ascension=ascension),
            identity=identity, epoch=epoch, engine_identity=engine_identity,
            round_index=round_index, global_step=global_step, on_progress=progress))
    if len(evaluations) == 1:
        return evaluations[0]
    suite = hashlib.sha256(json.dumps([result['suite'] for result in evaluations]).encode()).hexdigest()
    return dict(metrics={f'a{result["ascension"]}/{key}': value
                         for result in evaluations for key, value in result['metrics'].items()},
                complete=all(result['complete'] for result in evaluations), suite=suite,
                evaluations=evaluations, epoch=epoch, round=round_index, global_step=global_step)


def _run_games(args: argparse.Namespace, model: SceneTracePolicy, ui: TrainingUI, *,
              config: EvaluationConfig, identity: str, epoch: int, engine_identity: str,
              round_index: int = 1, global_step: int | None = None,
              on_progress: Callable[[EvaluationReport], None] | None = None) -> dict[str, Any]:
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
    effective_config = resolve_evaluation_config(config, model)
    suite = hashlib.sha256((evaluation_config_identity(effective_config)
                            + engine_identity).encode()).hexdigest()
    legacy_destination = (args.output / 'evaluations'
                          / f'epoch-{epoch:04d}-{identity[:12]}-{suite[:12]}')
    destination = legacy_destination
    if global_step is not None and not (round_index == 1 and legacy_destination.exists()):
        destination = legacy_destination.with_name(
            f'epoch-{epoch:04d}-round-{round_index:04d}-step-{global_step:08d}'
            f'-{identity[:12]}-{suite[:12]}')
    ui.stage(f'自主游玩评估 · A{config.ascension} · epoch {epoch} · 第 {round_index} 轮',
             len(config.characters) * config.games_per_character)

    def progress(report: EvaluationReport) -> None:
        metrics = report.metrics()
        values: dict[str, object] = {
            '评估难度': f'A{config.ascension}',
            '评估局数': f'{len(report.results)}/{report.expected_games}',
            '胜 / 负 / 超时 / 引擎错误': ' / '.join(str(int(metrics[key])) for key in (
                'victory', 'death', 'timeout', 'engine_error')),
            '评估对应 epoch': epoch,
            '评估轮次': round_index,
        }
        if 'macro_win_rate' in metrics:
            values['角色等权胜率'] = f'{metrics["macro_win_rate"]:.1%}'
        for key, label in (('mean_floor_reached', '平均累计到达层数'),
                           ('mean_bosses_defeated', '平均击败 Boss 数')):
            values[label] = f'{metrics[key]:.2f}' if key in metrics else '不可用'
        if global_step is not None:
            values['评估对应更新步'] = global_step
        ui.summary(values)
        ui.update(completed=len(report.results))
        if on_progress is not None:
            on_progress(report)

    # Evaluation shares the paused training model but owns no training randomness.
    python_rng, rng = random.getstate(), torch.get_rng_state()
    device_rng = (torch.mps.get_rng_state() if model.device.type == 'mps' else None)
    cuda_rng = torch.cuda.get_rng_state_all() if model.device.type == 'cuda' else None
    was_training = model.training
    try:
        report = evaluate_games(model, config, engine=Path(args.eval_engine),
                                output_dir=destination, checkpoint_identity=identity,
                                training_seed_hashes=frozenset(seeds),
                                training_player_groups=frozenset(players),
                                engine_identity=engine_identity, on_progress=progress)
    finally:
        random.setstate(python_rng)
        torch.set_rng_state(rng)
        if device_rng is not None:
            torch.mps.set_rng_state(device_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        model.train(was_training)
    if report.complete:
        metrics = report.metrics()
        ui.log(f'A{config.ascension} · 角色 | 局数 | 胜率 | 平均累计到达层数 | 平均击败 Boss 数')
        for character in report.characters:
            prefix = character.lower() + '/'
            formatted = []
            for key in ('win_rate', 'mean_floor_reached', 'mean_bosses_defeated'):
                value = metrics.get(prefix + key)
                formatted.append('不可用' if value is None else
                                 f'{value:.1%}' if key == 'win_rate' else f'{value:.2f}')
            ui.log(' | '.join((character, str(int(metrics[prefix + 'games'])), *formatted)))
    return dict(metrics=report.metrics(), complete=report.complete, suite=suite,
                results_path=str(destination / 'evaluation.json'), identity=report.identity,
                ascension=config.ascension,
                epoch=epoch, round=round_index, global_step=global_step)
