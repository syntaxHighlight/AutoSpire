"""Organize training observations using Trackio's native pages and clocks."""

from collections.abc import Mapping

from monitoring.tracking import TrackingRun
from training.evaluation import EvaluationReport

_LEARNING = frozenset({
    'train/action_loss', 'train/value_loss', 'train/teacher_forced_choice_accuracy',
    'train/teacher_forced_action_accuracy',
})
_OPTIMIZATION = {'train/loss': 'optimization/weighted_loss',
                 'train/grad_norm': 'optimization/grad_norm'}
_PERFORMANCE = frozenset({'effective_actions_per_second', 'update_seconds'})
_PROGRESS = frozenset({'epoch', 'skipped_updates'})


def log_training_metrics(tracking: TrackingRun, metrics: Mapping[str, float], *,
                         step: int, updated: bool = True) -> None:
    """Keep learning on the update clock and workload/resources on wall time."""
    learning: dict[str, object] = {}
    system: dict[str, object] = {'progress/updates': step}
    for key, value in metrics.items():
        if key in _LEARNING or key.startswith('optimizer/'):
            learning[key] = value
        elif key in _OPTIMIZATION:
            learning[_OPTIMIZATION[key]] = value
        elif key.startswith('train/'):
            name = key.removeprefix('train/')
            group = ('performance' if name in _PERFORMANCE else
                     'progress' if name in _PROGRESS else 'workload')
            system[f'{group}/{name}'] = value
        else:
            system[key] = value
    if updated:
        tracking.log(learning, step=step)
    tracking.log_system(system)


def log_evaluation_progress(tracking: TrackingRun, report: EvaluationReport, *,
                            step: int, epoch: int) -> None:
    """Publish game completions without inventing optimization updates."""
    metrics = report.metrics()
    progress: dict[str, object] = {
        f'evaluation_progress/{key}': metrics[key]
        for key in ('games', 'victory', 'death', 'timeout', 'engine_error')
    }
    progress.update({'evaluation_progress/expected_games': report.expected_games,
                     'evaluation_progress/checkpoint_update': step,
                     'evaluation_progress/epoch': epoch})
    tracking.log_system(progress)
    if report.complete:
        tracking.log_table(f'evaluation/{report.identity[:12]}/games', columns=(
            'character', 'seed', 'outcome', 'actions', 'seconds', 'act_reached',
            'act_floor_reached', 'bosses_defeated', 'error'), rows=[
                (row.character, row.seed, row.outcome, row.actions, row.seconds,
                 row.act_reached, row.act_floor_reached, row.bosses_defeated, row.error)
                for row in report.results], step=step)


def log_evaluation_summary(tracking: TrackingRun, metrics: Mapping[str, float], *,
                           suite: str, step: int, epoch: int, complete: bool) -> None:
    tracking.log({f'evaluation/{suite[:12]}/{key}': value
                  for key, value in metrics.items()}, step=step)
    rate = metrics.get('macro_win_rate')
    rate_text = f'{rate:.1%}' if rate is not None else 'unavailable'
    tracking.log_report(f'evaluation/{suite[:12]}/summary', (
        f'# Autonomous evaluation · epoch {epoch}\n\n'
        f'- Checkpoint update: {step}\n'
        f'- Suite: `{suite}`\n'
        f'- Complete: {complete}\n'
        f'- Completed games: {int(metrics["games"])}\n'
        f'- Character-equal win rate: {rate_text}\n'
        f'- Victories / deaths / timeouts / engine errors: '
        + ' / '.join(str(int(metrics[key])) for key in (
            'victory', 'death', 'timeout', 'engine_error'))
        + '\n\nWin-rate denominators include timeouts and engine errors. '
          'Floor numbers are local to the reported Act. '
          'Per-game results are in Media & Tables.\n'), step=step)


def log_monitoring_guide(tracking: TrackingRun) -> None:
    tracking.log_report('monitoring/guide', (
        '# Training dashboard\n\n'
        '- **Metrics / train**: action CE, value BCE and batch teacher-forced accuracy.\n'
        '- **Metrics / optimization and optimizer**: weighted loss, pre-clipping '
        'gradient norm and learning rates.\n'
        '- **Metrics / evaluation**: completed autonomous evaluation suites.\n'
        '- **System Metrics**: update performance, workload, memory and live '
        'evaluation completion counts, using wall time. No heartbeat is collected.\n'
        '- **Media & Tables**: completed per-game evaluation results.\n\n'
        'Learning curves use cumulative successful optimizer updates. Accuracy '
        'uses the same pre-update training forward pass and correct demonstration '
        'prefixes. Only choices with multiple legal candidates are counted; '
        'an action is correct when all its non-forced choices are correct. '
        'This is neither held-out validation nor free-decoding accuracy. '
        'Batches with no eligible choices omit accuracy instead of reporting zero.\n\n'
        'Action CE is averaged over effective complete actions. Value BCE is '
        'averaged over labeled trajectories after averaging their positions. '
        'Weighted loss combines the two configured objectives. Update time '
        'excludes subsequent logging, checkpoint saving and autonomous evaluation; '
        'throughput counts effective complete actions. Device allocations are '
        'not peak device memory.\n'), step=0)
