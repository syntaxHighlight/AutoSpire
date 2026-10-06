import json

from test_rollout import FixtureEngine, game_actor

from autospire.rl_evaluation import compare, evaluate, evaluation_jobs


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
    from test_crystal_autoplay import grid
    from test_rest_guard import SequenceEngine
    from test_rollout import game_states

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
