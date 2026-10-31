"""Offline validation must not hide the last independent game result."""

import json
from pathlib import Path

import pytest

from cli.status import report


@pytest.mark.parametrize('separate', [False, True])
def test_status_retains_independent_games_after_offline_validation(
    tmp_path: Path, separate: bool,
) -> None:
    (tmp_path / 'flow-iql-progress.json').write_text(json.dumps({'stage': 'joint'}))
    games = {'epoch': 2, 'complete': True, 'metrics': {'games': 10, 'macro_win_rate': 0.7}}
    (tmp_path / 'flow-iql-evaluation.json').write_text(json.dumps({
        'epoch': 1, 'metrics': {'games': 10, 'macro_win_rate': 0.1}}))
    destination = 'checkpoint-games-evaluation.json' if separate else 'checkpoint-evaluation.json'
    (tmp_path / destination).write_text(json.dumps({'games': games}))
    if separate:
        (tmp_path / 'checkpoint-evaluation.json').write_text(json.dumps({
            'mode': 'development', 'development': 'development/result.json'}))
    result = report(tmp_path)
    assert '真实游戏评估 epoch：2' in result
    assert '角色等权胜率：70.0%' in result
