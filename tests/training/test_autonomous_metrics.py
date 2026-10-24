"""Evaluation curves stay focused while retaining missing historical progress."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from cli.status import report as status_report
from monitoring.tracking import TrackingRun
from tests.monitoring.test_tracking import FakeTrackio
from training.evaluation import EvaluationGame, EvaluationReport, GameResult, _load_results
from training.monitoring import log_evaluation_progress, log_evaluation_summary


class RecordingTracking(TrackingRun):
    def __init__(self, output: Path) -> None:
        super().__init__(output, enabled=False)
        self.curves: list[dict[str, object]] = []
        self.system: list[dict[str, object]] = []
        self.reports: list[str] = []
        self.tables: list[tuple[Sequence[str], Sequence[Sequence[object]]]] = []

    def log(self, metrics: Mapping[str, object], step: int) -> bool:
        self.curves.append(dict(metrics))
        return True

    def log_system(self, metrics: Mapping[str, object]) -> bool:
        self.system.append(dict(metrics))
        return True

    def log_report(self, name: str, markdown: str, *, step: int) -> bool:
        self.reports.append(markdown)
        return True

    def log_table(self, name: str, *, columns: Sequence[str],
                  rows: Sequence[Sequence[object]], step: int) -> bool:
        self.tables.append((columns, rows))
        return True


def metric_report() -> EvaluationReport:
    return EvaluationReport('identity', (
        GameResult('IRONCLAD', 'a', 'victory', 1, 1, 3, 4, 2, floor_reached=38),
        GameResult('IRONCLAD', 'b', 'timeout', 1, 1, 1, 6, 0, floor_reached=6),
        GameResult('SILENT', 'a', 'engine_error', 0, 0, None, None, None),
    ), 3, ('IRONCLAD', 'SILENT'))


def test_progress_averages_exclude_missing_values_and_keep_faults_in_win_rate() -> None:
    metrics = metric_report().metrics()
    assert metrics['macro_win_rate'] == 0.25
    assert metrics['mean_floor_reached'] == metrics['ironclad/mean_floor_reached'] == 22
    assert metrics['mean_bosses_defeated'] == 1
    assert 'silent/mean_floor_reached' not in metrics
    assert 'silent/mean_bosses_defeated' not in metrics
    assert 'ironclad/mean_act_floor_reached' not in metrics
    assert metrics['timeout'] == metrics['engine_error'] == 1


def test_old_journal_without_cumulative_floor_restores_unknown_not_zero(tmp_path: Path) -> None:
    path = tmp_path / 'evaluation.json'
    path.write_text(json.dumps({'identity': 'old', 'results': [{
        'character': 'IRONCLAD', 'seed': 'a', 'outcome': 'death', 'actions': 2,
        'seconds': 1, 'act_reached': 2, 'act_floor_reached': 3,
        'bosses_defeated': 1, 'error': None,
    }]}))
    result, = _load_results(path, 'old', (EvaluationGame('IRONCLAD', 'a'),))
    assert result.floor_reached is None
    report = EvaluationReport('old', (result,), 1, ('IRONCLAD',))
    assert 'mean_floor_reached' not in report.metrics()
    assert report.metrics()['mean_bosses_defeated'] == 1


@pytest.mark.parametrize('floor', [-1, True, 1.5, '3'])
def test_journal_rejects_invalid_cumulative_floor(tmp_path: Path, floor: object) -> None:
    path = tmp_path / 'evaluation.json'
    path.write_text(json.dumps({'identity': 'old', 'results': [{
        'character': 'IRONCLAD', 'seed': 'a', 'outcome': 'death', 'actions': 2,
        'seconds': 1, 'act_reached': 1, 'act_floor_reached': 3,
        'bosses_defeated': 0, 'floor_reached': floor,
    }]}))
    with pytest.raises(ValueError, match='invalid'):
        _load_results(path, 'old', (EvaluationGame('IRONCLAD', 'a'),))


def test_monitoring_logs_only_three_overall_curves_and_retains_tables(tmp_path: Path) -> None:
    tracking = RecordingTracking(tmp_path)
    report = metric_report()
    log_evaluation_progress(tracking, report, step=12, epoch=2, round_index=3)
    log_evaluation_summary(tracking, report.metrics(), suite='suite', step=12, epoch=2,
                           complete=True, round_index=3)
    assert tracking.curves == [{
        'evaluation/suite/macro_win_rate': 0.25,
        'evaluation/suite/mean_floor_reached': 22,
        'evaluation/suite/mean_bosses_defeated': 1,
    }]
    assert tracking.system[0]['evaluation_progress/timeout'] == 1
    assert tracking.system[0]['evaluation_progress/engine_error'] == 1
    assert tracking.system[0]['evaluation_progress/round'] == 3
    assert '| IRONCLAD | 2 | 50.0% | 22.00 | 1.00 |' in tracking.reports[0]
    assert '| SILENT | 1 | 0.0% | unavailable | unavailable |' in tracking.reports[0]
    assert 'round 3' in tracking.reports[0]
    columns, rows = tracking.tables[0]
    assert 'floor_reached' in columns and len(rows) == 3
    assert rows[2][columns.index('floor_reached')] is None


def test_incomplete_report_does_not_publish_curves(tmp_path: Path) -> None:
    tracking = RecordingTracking(tmp_path)
    log_evaluation_summary(tracking, metric_report().metrics(), suite='suite', step=12,
                           epoch=2, complete=False)
    assert tracking.curves == []


def test_round_media_survives_same_update_and_resumed_tracking(tmp_path: Path) -> None:
    backend = FakeTrackio()
    tracking = TrackingRun(tmp_path, backend=backend)
    first = metric_report()
    second = replace(first, results=(
        replace(first.results[0], outcome='timeout'), *first.results[1:]))
    for round_index, report in enumerate((first, second), start=1):
        log_evaluation_progress(tracking, report, step=12, epoch=2, round_index=round_index)
        log_evaluation_summary(tracking, report.metrics(), suite='suite', step=12, epoch=2,
                               complete=True, round_index=round_index)
    run, = backend.runs.values()
    values = {key: value for _, metrics in run.calls for key, value in metrics.items()}
    for round_index in (1, 2):
        suffix = f'epoch-0002/round-{round_index:04d}'
        assert f'evaluation/identity/{suffix}/games' in values
        assert f'evaluation/suite/{suffix}/summary' in values
    assert values['evaluation/identity/epoch-0002/round-0001/games'] != values[
        'evaluation/identity/epoch-0002/round-0002/games']
    assert values['evaluation/suite/epoch-0002/round-0001/summary'] != values[
        'evaluation/suite/epoch-0002/round-0002/summary']
    curves = [key for _, metrics in run.calls for key in metrics
              if key.rsplit('/', 1)[-1] in (
                  'macro_win_rate', 'mean_floor_reached', 'mean_bosses_defeated')]
    assert len(curves) == 3
    tracking.finish('interrupted')
    resumed = TrackingRun(tmp_path, backend=backend, resume=True)
    previous_calls = len(run.calls)
    log_evaluation_progress(resumed, second, step=12, epoch=2, round_index=2)
    log_evaluation_summary(resumed, second.metrics(), suite='suite', step=12, epoch=2,
                           complete=True, round_index=2)
    assert len(run.calls) == previous_calls
    log_evaluation_progress(resumed, second, step=12, epoch=3, round_index=1)
    log_evaluation_summary(resumed, second.metrics(), suite='suite', step=12, epoch=3,
                           complete=True, round_index=1)
    assert len(run.calls) == previous_calls + 2


def test_status_shows_three_metrics_and_character_table(tmp_path: Path) -> None:
    (tmp_path / 'bootstrap-metrics.json').write_text(json.dumps({'epochs': [{
        'epoch': 2, 'autonomous_evaluation': {
            'round': 3, 'global_step': 12, 'complete': True, 'metrics': metric_report().metrics(),
        },
    }]}))
    text = status_report(tmp_path)
    assert '评估轮次：3' in text and '评估对应更新：12' in text
    assert '平均累计到达层数：22.0000' in text
    assert '平均击败 Boss 数：1.0000' in text
    assert 'IRONCLAD | 2 | 50.0% | 22.0000 | 1.0000' in text
    assert 'SILENT | 1 | 0.0% | 暂无结果 | 暂无结果' in text


def test_cumulative_floor_counts_reached_floors_once_across_variable_acts() -> None:
    from tests.training.test_autonomous_evaluation import Session
    from training.evaluation import _RunningGame

    game = _RunningGame(EvaluationGame('IRONCLAD', 'a'), Session())
    for act, floor in ((1, 0), (1, 1), (1, 1), (1, 12), (1, 12), (2, 0), (2, 1)):
        game.observe({'decision': 'map_select', 'context': {'act': act, 'floor': floor}})
    assert game.result('timeout').floor_reached == 13
    game.observe({'decision': 'game_over', 'victory': False, 'context': {'act': 2, 'floor': 7}})
    assert game.result('death').floor_reached == 19


@pytest.mark.parametrize('states', [
    [{'act': 2, 'floor': 1}],
    [{'act': 1, 'floor': 4}, {'act': 3, 'floor': 1}],
    [{'act': 1, 'floor': 4}, {'act': 2, 'floor': 1}, {'act': 1, 'floor': 4}],
    [{'act': 1, 'floor': 4}, {'act': 2}],
    [{'act': 1, 'floor': 4}, None],
])
def test_cumulative_floor_omits_incomplete_history(states: list[dict[str, int] | None]) -> None:
    from tests.training.test_autonomous_evaluation import Session
    from training.evaluation import _RunningGame

    game = _RunningGame(EvaluationGame('IRONCLAD', 'a'), Session())
    for context in states:
        game.observe({'decision': 'map_select', 'context': context})
    assert game.result('timeout').floor_reached is None
