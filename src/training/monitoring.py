"""Organize training observations using Trackio's native pages and clocks."""

from collections.abc import Mapping
from typing import TypedDict, cast

from mlx.nn.layers.base import Module

from monitoring.tracking import TrackingRun
from policy.mlx_execution import execution_for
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
_COMPILE_SCOPES = ('scene', 'trace', 'flow', 'global')


class _CompilationKernel(TypedDict):
    scope: str
    traces: int
    trace_seconds: float


class _CompilationReport(TypedDict):
    kernels: list[_CompilationKernel]


def compilation_metrics(model: Module, *, target: Module | None = None,
                        previous: Mapping[str, float] | None = None) -> dict[str, float]:
    """Read host-only trace counters for current online and target callables.

    Totals reset when execution entries are invalidated. Call before and after
    each update, after stage preparation, to exclude development/evaluation work
    from the update delta. No arrays or device execution are inspected.
    """
    metrics = {f'compile/{scope}/{name}': 0.
               for scope in _COMPILE_SCOPES
               for name in ('python_traces', 'python_trace_seconds')}
    for module in (model, target):
        execution = None if module is None else execution_for(module)
        if execution is None:
            continue
        # Compilation.report is an internal producer with this fixed schema;
        # narrow its general report type once without validating each hot-path row.
        report = cast(_CompilationReport, execution.report())
        for kernel in report['kernels']:
            scope = kernel['scope']
            metrics[f'compile/{scope}/python_traces'] += kernel['traces']
            metrics[f'compile/{scope}/python_trace_seconds'] += kernel['trace_seconds']
    for name in ('python_traces', 'python_trace_seconds'):
        metrics[f'compile/{name}'] = sum(metrics[f'compile/{scope}/{name}']
                                        for scope in _COMPILE_SCOPES)
    if previous is not None:
        for key, value in tuple(metrics.items()):
            metrics[key.replace('/python_', '/new_python_')] = max(0., value - previous[key])
    return metrics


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
                            step: int, epoch: int, round_index: int = 1,
                            ascension: int | None = None) -> None:
    """Publish game completions without inventing optimization updates."""
    metrics = report.metrics()
    difficulty = f'a{ascension}/' if ascension is not None else ''
    prefix = f'evaluation_progress/{difficulty}'
    progress: dict[str, object] = {
        f'{prefix}{key}': metrics[key]
        for key in ('games', 'victory', 'death', 'timeout', 'engine_error')
    }
    progress.update({f'{prefix}expected_games': report.expected_games,
                     f'{prefix}checkpoint_update': step,
                     f'{prefix}epoch': epoch,
                     f'{prefix}round': round_index})
    tracking.log_system(progress)
    if report.complete:
        name = (f'evaluation/{report.identity[:12]}/{difficulty}epoch-{epoch:04d}/'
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
                           round_index: int = 1, ascension: int | None = None) -> None:
    # Suite metrics contain only difficulty-prefixed members, never mixed rates.
    difficulties = dict.fromkeys(key.split('/')[0] for key in metrics
                                 if key.split('/')[0] in {f'a{i}' for i in range(11)})
    if difficulties:
        for difficulty in difficulties:
            prefix = difficulty + '/'
            log_evaluation_summary(
                tracking, {key.removeprefix(prefix): value for key, value in metrics.items()
                           if key.startswith(prefix)}, suite=suite, step=step, epoch=epoch,
                complete=complete, round_index=round_index, ascension=int(difficulty[1:]))
        return
    difficulty = f'a{ascension}/' if ascension is not None else ''
    label = f' · A{ascension}' if ascension is not None else ''
    if complete:
        tracking.log({f'evaluation/{suite[:12]}/{difficulty}{key}': metrics[key]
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
    name = (f'evaluation/{suite[:12]}/{difficulty}epoch-{epoch:04d}/'
            f'round-{round_index:04d}/summary')
    tracking.log_report(name, (
        f'# Autonomous evaluation{label} · round {round_index} · epoch {epoch}\n\n'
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


def log_flow_monitoring_guide(tracking: TrackingRun) -> None:
    tracking.log_report('monitoring/flow_guide', (
        '# Flow/IQL dashboard\n\n'
        'Metrics use cumulative successful optimizer updates. BC and joint stages '
        'report Flow endpoint CE, gradient norms and optimizer learning rates; '
        'learning rates are those used by that update before scheduler advancement. '
        'MC and joint stages report the active Q/V objectives.\n\n'
        'System Metrics `compile/` counters combine the online model and EMA '
        'target, with totals and fixed scene/trace/flow/global scopes. '
        '`python_traces` and `python_trace_seconds` cover currently retained '
        'compilation entries, and can decrease after stage/runtime invalidation '
        'or process restart. `new_python_traces` and '
        '`new_python_trace_seconds` measure only the current update. '
        'Timing covers Python tracing, excluding Metal compilation and execution; '
        'counts are not Metal libraries or pipelines. These counters read only '
        'host metadata. `resources/mlx_cache_bytes` is allocator buffer cache, '
        'not compiled kernel cache.\n\n'
        '`denoising_endpoint_slot_accuracy` is the unweighted argmax accuracy of '
        'endpoint logits from the existing pre-update training forward, conditioned '
        'on sampled time and a noisy complete action, whose slots can already '
        'contain true endpoint labels. Only scene-defined slots with '
        'multiple candidates count, including variable-length PAD choices. '
        '`denoising_endpoint_action_accuracy` requires all those slots to match '
        'together. Actions with no such slots are excluded. Counts are summed '
        'across microbatches before division; zero denominators omit accuracy.\n\n'
        'These training diagnostics do not run CTMC generation or constrained '
        'projection, and cannot be directly compared with autoregressive '
        'teacher-forced accuracy or full decoding accuracy. Development '
        '`complete_action_match` compares the generated '
        'complete current action against the demonstration, conditioned on '
        'demonstrated history, under the configured decoding limit. Neither '
        'diagnostic establishes autonomous game quality.\n'), step=0)


def log_monitoring_guide(tracking: TrackingRun) -> None:
    tracking.log_report('monitoring/guide', (
        '# Training dashboard\n\n'
        '- **Metrics / train**: action CE, configured value loss and batch teacher-forced accuracy.\n'
        '- **Metrics / optimization and optimizer**: weighted loss, pre-clipping '
        'gradient norm and learning rates.\n'
        '- **Metrics / collapse**: source/target candidate counts, near-flat logits, '
        'first-candidate argmax, accuracy above uniform chance and normalized entropy '
        'every 20 successful updates, using existing teacher-forced logits. '
        'Only ordinary conditional heads with at least two legal candidates count; '
        'Crystal, operation and multiselect heads are excluded. Near-flat means '
        'max(logit)-min(logit) <= 1e-5 in FP32. Nonfinite rows are counted separately '
        'and excluded from ratios; empty roles only report count=0.\n'
        '- **Metrics / validation**: epoch-end action CE, value errors, teacher-forced '
        'choice accuracy and decoded action accuracy on held-out game seeds. '
        'This diagnostic does not update model weights.\n'
        '- **Metrics / evaluation**: per-difficulty win rate, mean cumulative floor reached '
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
        'Action CE is averaged over effective complete actions. The configured value loss is '
        'averaged over labeled trajectories after averaging their positions. '
        'Weighted loss combines the two configured objectives. Update time '
        'excludes subsequent logging, checkpoint saving and autonomous evaluation; '
        'throughput counts effective complete actions. Device allocations are '
        'not peak device memory.\n'), step=0)
