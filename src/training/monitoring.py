"""Organize training observations using Trackio's native pages and clocks."""

from collections.abc import Mapping

from monitoring.tracking import TrackingRun
from training.evaluation import EvaluationReport

_LEARNING = frozenset({
    'train/action_loss', 'train/value_loss', 'train/weighted_policy_loss', 'train/teacher_forced_choice_accuracy',
    'train/teacher_forced_action_accuracy',
})
_OPTIMIZATION = {'train/loss': 'optimization/weighted_loss',
                 'train/grad_norm': 'optimization/grad_norm'}
_PERFORMANCE = frozenset({'effective_actions_per_second', 'update_seconds'})
_PROGRESS = frozenset({'epoch', 'skipped_updates'})
_EVALUATION_CURVES = ('macro_win_rate', 'mean_floor_reached', 'mean_bosses_defeated')


def log_training_metrics(tracking: TrackingRun, metrics: Mapping[str, float], *,
                         step: int, updated: bool = True) -> None:
    """Keep learning on the update clock and workload/resources on wall time."""
    learning: dict[str, object] = {}
    system: dict[str, object] = {'progress/updates': step}
    for key, value in metrics.items():
        if key in _LEARNING or key.startswith(('optimizer/', 'collapse/')):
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
                            step: int, epoch: int, round_index: int = 1) -> None:
    """Publish game completions without inventing optimization updates."""
    metrics = report.metrics()
    progress: dict[str, object] = {
        f'evaluation_progress/{key}': metrics[key]
        for key in ('games', 'victory', 'death', 'timeout', 'engine_error')
    }
    progress.update({'evaluation_progress/expected_games': report.expected_games,
                     'evaluation_progress/checkpoint_update': step,
                     'evaluation_progress/epoch': epoch,
                     'evaluation_progress/round': round_index})
    tracking.log_system(progress)
    if report.complete:
        name = (f'evaluation/{report.identity[:12]}/epoch-{epoch:04d}/'
                f'round-{round_index:04d}/games')
        tracking.log_table(name, columns=(
            'character', 'seed', 'outcome', 'actions', 'seconds', 'act_reached',
            'act_floor_reached', 'floor_reached', 'bosses_defeated', 'error'), rows=[
                (row.character, row.seed, row.outcome, row.actions, row.seconds,
                 row.act_reached, row.act_floor_reached, row.floor_reached,
                 row.bosses_defeated, row.error)
                for row in report.results], step=step)


def log_evaluation_summary(tracking: TrackingRun, metrics: Mapping[str, float], *,
                           suite: str, step: int, epoch: int, complete: bool,
                           round_index: int = 1) -> None:
    if complete:
        tracking.log({f'evaluation/{suite[:12]}/{key}': metrics[key]
                      for key in _EVALUATION_CURVES if key in metrics}, step=step)
    rate = metrics.get('macro_win_rate')
    rate_text = f'{rate:.1%}' if rate is not None else 'unavailable'
    floors = metrics.get('mean_floor_reached')
    bosses = metrics.get('mean_bosses_defeated')
    floor_text = f'{floors:.2f}' if floors is not None else 'unavailable'
    boss_text = f'{bosses:.2f}' if bosses is not None else 'unavailable'
    characters = tuple(key.removesuffix('/games') for key in metrics if key.endswith('/games'))
    character_lines = [
        '| Character | Games | Win rate | Mean cumulative floor reached | Mean bosses defeated |',
        '| --- | --- | --- | --- | --- |',
    ]
    for character in characters:
        values = [metrics.get(character + '/' + name) for name in (
            'win_rate', 'mean_floor_reached', 'mean_bosses_defeated')]
        formatted = [('unavailable' if value is None else
                      f'{value:.1%}' if index == 0 else f'{value:.2f}')
                     for index, value in enumerate(values)]
        games = str(int(metrics[character + '/games']))
        character_lines.append('| ' + ' | '.join([character.upper(), games, *formatted]) + ' |')
    name = f'evaluation/{suite[:12]}/epoch-{epoch:04d}/round-{round_index:04d}/summary'
    tracking.log_report(name, (
        f'# Autonomous evaluation · round {round_index} · epoch {epoch}\n\n'
        f'- Checkpoint update: {step}\n'
        f'- Suite: `{suite}`\n'
        f'- Complete: {complete}\n'
        f'- Completed games: {int(metrics["games"])}\n'
        f'- Character-equal win rate: {rate_text}\n'
        f'- Mean cumulative floor reached: {floor_text}\n'
        f'- Mean bosses defeated: {boss_text}\n'
        '- Victories / deaths / timeouts / engine errors: '
        + ' / '.join(str(int(metrics[key])) for key in (
            'victory', 'death', 'timeout', 'engine_error'))
        + '\n\n' + '\n'.join(character_lines)
        + '\n\nWin-rate denominators include timeouts and engine errors. '
          'Progress averages include only games with recorded values; missing values '
          'are unavailable, never zero. '
          'Per-game results are in Media & Tables.\n'), step=step)


def log_monitoring_guide(tracking: TrackingRun) -> None:
    tracking.log_report('monitoring/guide', (
        '# Training dashboard\n\n'
        '- **Metrics / train**: action CE, value Huber and batch teacher-forced accuracy.\n'
        '- **Metrics / optimization and optimizer**: weighted loss, pre-clipping '
        'gradient norm and learning rates.\n'
        '- **Metrics / collapse**: source/target candidate counts, near-flat logits, '
        'first-candidate argmax, accuracy above uniform chance and normalized entropy '
        'every 20 successful updates, using existing teacher-forced logits. '
        'Only ordinary conditional heads with at least two legal candidates count; '
        'Crystal, operation and multiselect heads are excluded. Near-flat means '
        'max(logit)-min(logit) <= 1e-5 in FP32. Nonfinite rows are counted separately '
        'and excluded from ratios; empty roles only report count=0.\n'
        '- **Metrics / evaluation**: overall win rate, mean cumulative floor reached '
        'and mean bosses defeated for completed autonomous evaluation suites.\n'
        '- **System Metrics**: update performance, workload, memory and live '
        'evaluation completion counts, using wall time. No heartbeat is collected.\n'
        '- **Alerts & Reports**: per-character evaluation summary tables.\n'
        '- **Media & Tables**: completed per-game evaluation results.\n\n'
        'Learning curves use cumulative successful optimizer updates. Accuracy '
        'uses the same pre-update training forward pass and correct demonstration '
        'prefixes. Only choices with multiple legal candidates are counted; '
        'an action is correct when all its non-forced choices are correct. '
        'This is neither held-out validation nor free-decoding accuracy. '
        'Batches with no eligible choices omit accuracy instead of reporting zero.\n\n'
        'Action CE is averaged over effective complete actions. Value Huber loss is '
        'averaged over labeled trajectories after averaging their positions. '
        'Weighted loss combines the two configured objectives. Update time '
        'excludes subsequent logging, checkpoint saving and autonomous evaluation; '
        'throughput counts effective complete actions. Device allocations are '
        'not peak device memory.\n'), step=0)
