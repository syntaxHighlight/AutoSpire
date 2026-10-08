import json

from autospire.training.rl.evaluation import compare, evaluate, evaluation_jobs
from tests.training.rl.test_rollout import FixtureEngine, game_actor


def test_action_budget_finishes_all_jobs_and_marks_truncation(tmp_path):
    report = tmp_path / 'evaluation.json'
    rows = evaluate(game_actor(), lambda: FixtureEngine(steps=100), evaluation_jobs(42, 1),
                    num_envs=2, max_actions=2, per_floor=0.005, destination=report)
    assert len(rows) == 5
    assert all(r.truncated and not r.victory and r.actions == 2 for r in rows)
    saved = json.loads(report.read_text())
    assert saved['complete'] and saved['errors'] == []
    assert saved['max_actions'] == 2
    result = compare(rows, rows, seed=42, minimum_games=1, bootstrap_samples=20)
    assert result['verdict'] == 'incomplete_episodes'
    assert result['truncated_games'] == {'baseline': 5, 'candidate': 5}


def test_terminal_on_last_allowed_action_is_not_truncated(tmp_path):
    rows = evaluate(game_actor(), lambda: FixtureEngine(steps=2), evaluation_jobs(42, 1),
                    num_envs=2, max_actions=2, per_floor=0.005,
                    destination=tmp_path / 'evaluation.json')
    assert len(rows) == 5 and all(not r.truncated for r in rows)


def test_budget_exhausted_inside_crystal_control_truncates_all_jobs(tmp_path):
    from tests.game.test_crystal_autoplay import grid
    from tests.training.rl.test_rest_guard import SequenceEngine
    from tests.training.rl.test_rollout import game_states

    initial, terminal = game_states()
    rows = evaluate(game_actor(),
                    lambda: SequenceEngine([initial, grid(3), grid(2), grid(1), terminal]),
                    evaluation_jobs(42, 1), num_envs=2, max_actions=2, per_floor=0.005,
                    crystal_controller='visible-v1', destination=tmp_path / 'evaluation.json')
    assert len(rows) == 5
    assert all(row.truncated and row.actions == 2 and row.crystal_actions == 1 for row in rows)
    assert all(not row.crystal_runs[0]['grid_complete'] for row in rows)
    report = json.loads((tmp_path / 'evaluation.json').read_text())
    assert report['complete'] and not report['errors']


def test_start_crystal_budget_finishes_jobs_and_notifies_detached_progress(tmp_path):
    from tests.game.test_crystal_autoplay import grid
    from tests.training.rl.test_rest_guard import SequenceEngine

    snapshots = []
    rows = evaluate(game_actor(), lambda: SequenceEngine([grid(3), grid(2)]),
                    evaluation_jobs(42, 1), num_envs=2, max_actions=1, per_floor=0.005,
                    crystal_controller='visible-v1', destination=tmp_path / 'evaluation.json',
                    progress_callback=snapshots.append)
    assert len(rows) == 5 and all(row.truncated and row.actions == 1 for row in rows)
    assert [row['completed_games'] for row in snapshots] == [2, 4, 5]
    assert all(row['total_games'] == 5 for row in snapshots)
    assert snapshots[0]['sessions'][0]['truncated']
    assert not snapshots[0]['sessions'][0]['active']
    assert snapshots[0]['episodes'][0]['character'] == 'Ironclad'
    assert 'crystal_runs' not in snapshots[-1]['episodes'][0]
    snapshots[-1]['episodes'][0]['floors'] = -1
    assert rows[0].floors >= 0


def test_evaluation_callback_reports_running_and_completed_games_separately(tmp_path):
    snapshots = []
    rows = evaluate(game_actor(), FixtureEngine, evaluation_jobs(42, 1), num_envs=2,
                    max_actions=3, per_floor=0.005, destination=tmp_path / 'evaluation.json',
                    progress_callback=snapshots.append)
    assert snapshots[0]['completed_games'] == 0 and not snapshots[0]['episodes']
    assert snapshots[1]['sessions'][0]['floor'] == 1
    assert snapshots[1]['completed_games'] == 0
    assert snapshots[-1]['completed_games'] == len(rows) == 5
    assert all(not row['truncated'] for row in snapshots[-1]['episodes'])
