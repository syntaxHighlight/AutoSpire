import io
import sys
from contextlib import redirect_stdout

import pytest
from rich.text import Text

from autospire.json_types import JSONObject
from autospire.training.console import TrainingConsole

_START: JSONObject = {
    "type": "rloo_started", "rounds": 3, "completed_rounds": 1, "groups_per_round": 2,
    "group_size": 4, "rollout_concurrency": 4, "experiment_dir": "output/[trial]",
    "parameter_count": 20_580_243, "precision": "bfloat16", "optimizer": "moonlight-muon",
    "model_configuration": {
        "width": 384, "heads": 8, "sceneLayers": "ABCABC DE | DE", "precision": "bfloat16",
        "historySlots": 12, "historyLayers": 2, "historyWidth": 192, "critic": {"layers": 1},
    },
}
_SUMMARY: JSONObject = {
    "planned_runs": 8, "valid_runs": 7, "wins": 2, "act1_boss_wins": 3, "mean_progress": 0.6,
    "mean_floors_reached": 14.5, "max_floors_reached": 32,
    "mean_within_group_score_sd": 0.2, "mean_abs_advantage": 0.19,
    "nonzero_advantage_fraction": 0.75, "policy_loss": -0.01, "difference_loss": 0.015,
    "capture_seconds": 20.1, "update_seconds": 6.2, "critic_value_loss": 0.023,
    "combat_entropy": 0.654, "between_combat_entropy": 0.432, "ppo_clip_fraction": 0.05,
    "learning_rate": 0.005, "adamw_learning_rate": 0,
}


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_training_console_only_renders_to_terminal_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")

    with TrainingConsole() as console:
        console.handle(_START)
        progress = console._progress
        games = console._games
        assert progress is not None and games is not None
        rounds, = progress.tasks
        assert (rounds.completed, rounds.total) == (1, 3)
        with redirect_stdout(sys.stderr):
            print("Trackio started", flush=True)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        rollouts, = games.tasks
        assert (rollouts.completed, rollouts.total) == (0, 8)
        print('{"type":"rloo_round_started"}', flush=True)
        console.handle({"type": "rloo_rollout_progress", "round": 2, "completed_runs": 8, "planned_runs": 8})
        assert rollouts.completed == 8
        console.handle({"type": "rloo_update_started", "round": 2, "valid_runs": 7, "mean_progress": 0.6})
        assert progress.tasks == [rounds]
        assert not games.tasks
        console.handle({
            "type": "rloo_round_committed", "round": 2,
            "committed_policy_decisions_per_second": 196.5, "summary": _SUMMARY,
        })
        assert rounds.completed == 2
        console.handle({"type": "rloo_evaluation_started", "round": 2, "attempts": 3})
        evaluation, = games.tasks
        assert (evaluation.completed, evaluation.total) == (0, 3)
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "completed_runs": 2, "attempts": 3})
        assert evaluation.completed == 2
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "completed_runs": 3, "attempts": 3})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "attempts": 3, "verified_terminal_runs": 0,
            "wins": 0, "act1_boss_wins": 0, "mean_remaining_progress": None,
        })
        assert progress.tasks == [rounds]
        assert not games.tasks
        console.handle({"type": "rloo_round_started", "round": 3, "planned_runs": 8})
        console.handle({
            "type": "rloo_round_committed", "round": 3, "committed_policy_decisions_per_second": 214.0,
            "summary": {**_SUMMARY, "valid_runs": 8, "mean_progress": 0.7,
                        "mean_floors_reached": 21.5, "max_floors_reached": 40},
        })
        assert sys.stderr is not stderr

    assert sys.stderr is stderr
    raw_output = stderr.getvalue()
    assert "\x1b[2KTrackio started\n" in raw_output
    output = Text.from_ansi(raw_output.replace("\r", "\n")).plain
    assert "RLOO 训练" in output
    assert "Trackio started\n╭" in output
    assert "实验目录 output/[trial]" in output
    assert "采集对局 · 第 2/3 轮" in output
    assert "更新模型 · 第 2/3 轮" in output
    assert "评估 · 第 2/3 轮" in output
    for line in output.splitlines():
        if "首幕首领" in line:
            assert line.startswith("│")

    final_frame = Text.from_ansi(raw_output.rsplit("\x1b[2K", 1)[-1]).plain
    assert "20,580,243 参数 · bfloat16 · moonlight-muon" in final_frame
    assert "场景编码 · 宽度 384 · 8 个头 · ABCABC DE | DE" in final_frame
    assert "MinGRU · 12 个槽 · 2 层 · 宽度 192  |  Critic · 1 层" in final_frame
    assert "训练成绩 · 第 3/3 轮" in final_frame
    assert "评估成绩 · 第 2/3 轮" in final_frame
    assert "7/8" not in final_frame
    rows = [" ".join(line.split()) for line in final_frame.splitlines() if line.startswith("│ 整体")]
    assert rows == ["│ 整体 21.5 40 25.0% 2/8 3 8/8 │", "│ 整体 — — — 0/0 0 0/3 │"]
    assert "非零比例 75.0%" in output
    assert "学习率 0.005" in " ".join(output.split())
    assert "AdamW 0" in output
    assert "Critic 0.023" in output
    assert "战斗 0.654" in output
    assert "非战斗 0.432" in output
    assert "裁剪 5.0%" in output
    assert "196.5 决策/秒" in output
    assert stdout.getvalue() == '{"type":"rloo_round_started"}\n'


def test_training_console_keeps_all_latest_evaluations_and_promotions(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "24")
    roles = (
        ("CHARACTER.IRONCLAD", "铁甲战士"), ("CHARACTER.SILENT", "静默猎手"),
        ("CHARACTER.DEFECT", "故障机器人"), ("CHARACTER.REGENT", "储君"),
        ("CHARACTER.NECROBINDER", "亡灵契约师"),
    )
    openings: list[JSONObject] = [
        {"character": role, "ascension": level, "planned_runs": 4, "valid_runs": 2, "wins": 1,
         "act1_boss_wins": 1, "mean_floors_reached": 11.5, "max_floors_reached": 19}
        for level, (role, _) in enumerate(roles)
    ]
    openings.append({**openings[0], "ascension": 1})
    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({
            "type": "rloo_round_committed", "round": 2,
            "summary": {**_SUMMARY, "valid_runs": 12, "planned_runs": 24, "wins": 6, "act1_boss_wins": 6,
                        "mean_floors_reached": 11.5, "max_floors_reached": 19, "by_opening": [*openings]},
        })
        for level, (role, _) in enumerate(roles):
            console.handle({
                "type": "rloo_evaluation_restored" if level == 0 else "rloo_evaluation",
                "round": 2, "character": role, "target_ascension": level,
                "ascension": None, "verified_terminal_runs": 3, "attempts": 4, "wins": 0,
                "act1_boss_wins": 2, "mean_floors_reached": 20.0, "max_floors_reached": 21,
            })
        console.handle({"type": "rloo_curriculum_promoted", "round": 2, "character": roles[0][0], "ascension": 1})

        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        training, evaluation = frame.split("评估成绩 · 第 2/3 轮")
        for level, (_, name) in enumerate(roles):
            assert f"{name} A{level} 11.5 19 50.0% 1/2 1 2/4" in " ".join(training.split())
            assert f"{name} A{level} 20.0 21 0.0% 0/3 2 3/4" in " ".join(evaluation.split())
        assert "铁甲战士 A1" in training
        assert "晋级 · 铁甲战士 · 进阶 1" in evaluation
        assert frame.splitlines()[-1].endswith("╯")

        assert console._live is not None
        console._live.console.width = 40
        active_evaluation: JSONObject = {
            "round": 3, "character": roles[-1][0], "target_ascension": 5, "attempts": 64,
        }
        console.handle({**active_evaluation, "type": "rloo_evaluation_started"})
        console.handle({**active_evaluation, "type": "rloo_evaluation_progress", "completed_runs": 24})
        console._live.refresh()
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        for level, (_, name) in enumerate(roles):
            assert f"{name} A{level}" in frame
        assert "胜率 50.0% 6/12" in frame
        assert any("评估" in line and "亡灵契约师 A5" in line and "24/64" in line for line in frame.splitlines())
        assert "Ctrl+C 停止" in frame.splitlines()[-1]

        console._live.console.height = 12
        console._live.refresh()
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        assert "评估成绩 · 第 2/3 轮 · 最近 1 组" in frame
        assert "亡灵契约师 A4" in frame
        assert "平均 20.0 最高 21 首幕首领 2" in frame
        assert "胜率 0.0% 0/3 有效 3/4" in frame
        assert "胜率 50.0% 6/12" in frame
        assert any("评估" in line and "亡灵契约师 A5" in line and "24/64" in line for line in frame.splitlines())
        assert "Ctrl+C 停止" in frame.splitlines()[-1]

        console._live.console.width = 80
        console._live.console.height = 24
        console.handle({
            "type": "rloo_evaluation", "round": 3, "character": roles[-1][0], "target_ascension": 5,
            "verified_terminal_runs": 3, "attempts": 3, "wins": 3, "act1_boss_wins": 3,
        })
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        _, evaluation = frame.split("评估成绩 · 第 3/3 轮")
        assert "亡灵契约师 A5 — — 100.0% 3/3 3 3/3" in " ".join(evaluation.split())
        assert "晋级" not in evaluation
        assert "铁甲战士" not in evaluation


@pytest.mark.parametrize(("width", "height"), [("40", "24"), ("80", "12")])
def test_training_console_keeps_progress_and_results_in_small_terminal(
    monkeypatch: pytest.MonkeyPatch, width: str, height: str,
) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", width)
    monkeypatch.setenv("LINES", height)

    with TrainingConsole() as console:
        console.handle({**_START, "rounds": 256, "completed_rounds": 126,
                        "experiment_dir": "/long/parent/" * 10 + "trial"})
        console.handle({"type": "rloo_round_committed", "round": 127, "summary": _SUMMARY})
        console.handle({"type": "rloo_evaluation_started", "round": 127, "attempts": 64})
        console.handle({"type": "rloo_evaluation_progress", "round": 127, "completed_runs": 26, "attempts": 64})
        assert console._live is not None
        console._live.refresh()
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        assert "127/256" in frame
        assert "26/64" in frame

        console.handle({
            "type": "rloo_evaluation", "round": 127, "attempts": 64, "verified_terminal_runs": 59,
            "wins": 5, "act1_boss_wins": 29, "mean_floors_reached": 15.5, "max_floors_reached": 42,
        })
        console.handle({"type": "rloo_round_started", "round": 128, "planned_runs": 8})
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        assert "59/64" in frame
        assert "胜率 28.6% 2/7 有效 7/8" in frame
        assert "平均 14.5 最高 32 首幕首领 3" in frame
        assert "胜率 8.5% 5/59 有效 59/64" in frame
        assert "采集对局" in frame
        assert "20,580,243 参数" in frame


def test_training_console_is_silent_when_redirected(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("FORCE_COLOR", "1")

    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})

    assert stderr.getvalue() == ""


def test_training_console_keeps_prefetched_rollout_progress_when_prior_round_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")
    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        console.handle({"type": "rloo_update_started", "round": 2, "valid_runs": 7, "mean_progress": 0.6})
        console.handle({"type": "rloo_round_started", "round": 3, "planned_runs": 8})
        console.handle({"type": "rloo_rollout_progress", "round": 3, "completed_runs": 2})
        assert console._games is not None and console._activity is not None
        rollouts, = console._games.tasks
        assert rollouts.completed == 2 and console._activity.tasks
        console.handle({"type": "rloo_round_committed", "round": 2, "summary": _SUMMARY})
        console.handle({"type": "rloo_rollout_progress", "round": 3, "completed_runs": 5})
        assert rollouts.completed == 5 and not console._activity.tasks


def test_training_console_shows_stop_control_and_interruption(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "12")

    with pytest.raises(KeyboardInterrupt), TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        assert "Ctrl+C 停止" in Text.from_ansi(stderr.getvalue()).plain
        console.handle({"type": "rloo_stopping"})
        frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
        assert "正在停止 · 等待清理" in frame
        assert "采集对局" not in frame
        raise KeyboardInterrupt

    assert sys.stderr is stderr
    final_frame = Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain
    assert "已中断" in final_frame
    assert "训练进度 1/3" in final_frame


def test_training_console_tracks_concurrent_character_evaluations_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")

    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_evaluation_started", "round": 2, "character": "Ironclad", "target_ascension": 0, "attempts": 4})
        console.handle({"type": "rloo_evaluation_started", "round": 2, "character": "Silent", "target_ascension": 0, "attempts": 4})
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "character": "Ironclad", "completed_runs": 2, "attempts": 4})
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "character": "Silent", "completed_runs": 1, "attempts": 4})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "character": "Ironclad", "target_ascension": 0,
            "verified_terminal_runs": 4, "attempts": 4, "wins": 1, "act1_boss_wins": 2,
            "mean_floors_reached": 12.0, "max_floors_reached": 18,
        })
        # Remaining character continues receiving progress updates without KeyError.
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "character": "Silent", "completed_runs": 3, "attempts": 4})
        assert console._games is not None
        remaining, = console._games.tasks
        assert remaining.completed == 3
        console.handle({
            "type": "rloo_evaluation", "round": 2, "character": "Silent", "target_ascension": 0,
            "verified_terminal_runs": 4, "attempts": 4, "wins": 2, "act1_boss_wins": 3,
            "mean_floors_reached": 15.0, "max_floors_reached": 20,
        })
        assert not console._games.tasks
