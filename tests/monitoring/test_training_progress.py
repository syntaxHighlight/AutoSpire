import json

from autospire.monitoring.progress import TrainingProgress
from autospire.monitoring.terminal import TrainingUI


def test_phase_change_clears_live_game_positions_but_preserves_learning_effect(tmp_path):
    ui = TrainingUI(manage_signals=False)
    progress = TrainingProgress(tmp_path, ui)
    progress.stage('采样', total=6)
    progress.summary({'独立评估楼层': '8.0 → 12.0'})
    progress.sampling({'actions': 2, 'completed_games': 0, 'sessions': [
        {'character': 'Silent', 'act': 1, 'floor': 7, 'actions': 21, 'active': True},
    ]})
    assert 'Silent' in ui.metrics['当前游戏']
    progress.stage('PPO 策略更新')
    assert ui.metrics['当前游戏'] == '—'
    assert ui.metrics['独立评估楼层'] == '8.0 → 12.0'
    snapshot = json.loads((tmp_path / 'progress.json').read_text())
    assert snapshot['phase'] == 'PPO 策略更新'
    assert 'sessions' not in snapshot
    assert 'phase_completed_games' not in snapshot
