"""Publish development and autonomous evaluation through one shared workflow."""

import argparse
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from monitoring.terminal import TrainingUI
from monitoring.tracking import atomic_json
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata
from training.evaluation import EvaluationReport
from training.memory_guard import MemoryLimitExceeded
from training.monitoring import log_evaluation_progress, log_evaluation_summary
from training.run_session import RunSession


@dataclass
class DevelopmentResult:
    """Algorithm-specific diagnostics with comparable public validation metrics."""

    metrics: dict[str, float]
    report: dict[str, object]


def publish_development(session: RunSession, result: DevelopmentResult, *, step: int,
                        epoch: int, identity: str, output: Path) -> None:
    """Retain every evaluation identity even when update-clock metrics deduplicate.

    Adapters only provide ``decoded_action_accuracy`` for a full development set.
    Bounded decoding uses ``sampled_decoded_action_accuracy`` and its denominator.
    Canonical curves retain TrackingRun's first observation at a given update;
    identity-specific curves and reports retain changed limits at that update.
    """
    if re.fullmatch(r'[A-Za-z0-9_-]+', identity) is None:
        raise ValueError('development identity must be a nonempty filename-safe identifier')
    values: dict[str, object] = dict(identity=identity, step=step, epoch=epoch,
                                    metrics=result.metrics, report=result.report)
    atomic_json(output / 'development' / f'{identity}.json', values)
    metrics = {f'validation/{name}': value for name, value in result.metrics.items()}
    metrics.update({f'validation_runs/{identity}/{name}': value
                    for name, value in result.metrics.items()})
    session.tracking.log(metrics, step=step)
    session.write_scalars(metrics, step)
    lines = [
        '# Development evaluation', '', f'- Identity: `{identity}`',
        f'- Checkpoint update: {step}', f'- Completed epochs: {epoch}', '',
        '| Metric | Value |', '| --- | --- |',
        *(f'| {name} | {value:g} |' for name, value in result.metrics.items()), '',
        'Full-set decoded action accuracy is only reported for complete development decoding. '
        'Sampled metrics retain their own decoded-action denominator. Canonical curves keep '
        'the first observation at an update; identity-specific metrics and this report retain '
        'evaluations with different sample limits at that same update.',
    ]
    session.tracking.log_report(f'validation_runs/{identity}/summary', '\n'.join(lines), step=step)


def run_game_evaluation(
    args: argparse.Namespace, policy: MLXPolicy, ui: TrainingUI, session: RunSession, *,
    epoch: int, global_step: int, round_index: int = 1, engine_identity: str | None = None,
    check_memory: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Use the existing game executor and publish its progress, tables and summary."""
    from training.game_evaluation import prepare_engine, run_games

    if check_memory is not None:
        check_memory('before_game_evaluation')

    def progress(report: EvaluationReport, ascension: int) -> None:
        log_evaluation_progress(session.tracking, report, step=global_step, epoch=epoch,
                                round_index=round_index, ascension=ascension)
        if check_memory is not None:
            check_memory('game_evaluation_progress')

    games = run_games(args, policy, ui, epoch=epoch, global_step=global_step,
                      round_index=round_index,
                      engine_identity=engine_identity if engine_identity is not None
                      else prepare_engine(args), on_progress=progress)
    log_evaluation_summary(session.tracking, games['metrics'], suite=games['suite'],
                           step=global_step, epoch=epoch, round_index=round_index,
                           complete=games['complete'], ascension=games.get('ascension'))
    return games


def _checkpoint_evaluation_identity(
    args: argparse.Namespace, checkpoint: Path,
    development_binding: Mapping[str, object] | None = None,
) -> str:
    with checkpoint.open('rb') as stream:
        content_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    binding = dict(checkpoint=content_hash, dataset=str(Path(args.dataset).resolve()),
                   action_limit=args.eval_action_limit, seed=args.seed, precision=args.precision,
                   device=args.device, iql_gamma=args.iql_gamma,
                   value_loss_weight=args.value_loss_weight, 
                   validation_fraction=args.validation_fraction, split_seed=args.split_seed,
                   development_binding=(dict(development_binding)
                                        if development_binding is not None else None))
    return hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_checkpoint_evaluation(
    args: argparse.Namespace, ui: TrainingUI, *, policy: MLXPolicy, checkpoint: Path,
    global_step: int, epoch: int, development: Callable[[], DevelopmentResult] | None,
    round_index: int = 1, check_memory: Callable[[str], None] | None = None,
    development_binding: Mapping[str, object] | None = None,
    total_parameters: int | None = None,
    development_total: int | None = None,
    parameter_details: Mapping[str, object] | None = None,
) -> int:
    """Evaluate one loaded checkpoint without writing any training/checkpoint state."""
    identity = _checkpoint_evaluation_identity(args, checkpoint, development_binding)
    output = Path(args.output)
    status: dict[str, object] = dict(identity=identity, checkpoint=str(checkpoint.resolve()),
                                    global_step=global_step, epoch=epoch, round=round_index,
                                    status='running')

    def save_status(outcome: str, **details: object) -> None:
        status.update(status=outcome, updated_at=datetime.now(UTC).isoformat(), **details)
        atomic_json(output / 'evaluation-status.json', status)

    # Independent evaluation must not replace the terminal's saved training view.
    previous_ui_status = ui.status
    ui.status = None
    try:
        ui.configure(experiment=output.name, device=args.device,
                     parameters=(total_parameters if total_parameters is not None else
                                 parameter_metadata(policy)['total_parameters']))
        if parameter_details is not None:
            ui.configure(trainable_parameters=parameter_details.get('trainable_parameters'),
                         target_parameters=parameter_details.get('target_parameters'),
                         modules=parameter_details.get('modules'))
            atomic_json(output / 'evaluation-parameters.json', parameter_details)
        save_status('running')
        with RunSession(args, ui, resume=True, preserve_training_status=True) as session:
            if development is not None:
                ui.stage('开发验证 · 轨迹', development_total)
                if check_memory is not None:
                    check_memory('before_development')
                result = development()
                publish_development(session, result, step=global_step, epoch=epoch,
                                    identity=identity, output=output)
            games = run_game_evaluation(
                args, policy, ui, session, epoch=epoch, global_step=global_step,
                round_index=round_index, check_memory=check_memory)
            atomic_json(output / 'checkpoint-evaluation.json', dict(
                identity=identity, checkpoint=str(checkpoint.resolve()), global_step=global_step,
                epoch=epoch, round=round_index, development=(
                    str(output / 'development' / f'{identity}.json') if development is not None
                    else None), games=games))
            session.outcome = 'completed' if games['complete'] else 'interrupted'
            save_status(session.outcome)
        ui.stage('检查点评估完成' if games['complete'] else '检查点评估未完成')
        return 0
    except MemoryLimitExceeded as error:
        save_status('interrupted', error=str(error), memory_guard=error.event.to_dict())
        ui.log(f'{error}; evaluation stopped, training checkpoint preserved')
        return 130
    except KeyboardInterrupt:
        save_status('interrupted')
        raise
    except Exception as error:
        save_status('failed', error=str(error))
        raise
    finally:
        ui.status = previous_ui_status
