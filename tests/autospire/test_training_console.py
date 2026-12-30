import io
import sys

import pytest
from rich.text import Text

from autospire.json_types import JSONObject
from autospire.training.console import TrainingConsole

_START: JSONObject = {
    "type": "rloo_started", "rounds": 3, "completed_rounds": 1, "groups_per_round": 2,
    "group_size": 4, "rollout_concurrency": 4, "experiment_dir": "output/[trial]",
    "parameter_count": 20_580_243, "precision": "bfloat16",
    "model_configuration": {
        "width": 384, "heads": 8, "sceneLayers": "ABCABC DE | FG", "precision": "bfloat16",
        "critic": {"layers": 1},
    },
}
_SUMMARY: JSONObject = {
    "planned_runs": 8, "valid_runs": 7, "wins": 2, "act1_boss_wins": 3, "mean_native_progress": 0.6,
    "mean_floors_reached": 14.5, "max_floors_reached": 32,
    "mean_within_group_score_sd": 0.2, "mean_abs_advantage": 0.19,
    "nonzero_advantage_fraction": 0.75, "policy_loss": -0.01, "critic_brier_score": 0.015,
    "capture_seconds": 20.1, "update_seconds": 6.2, "critic_value_loss": 0.023,
    "critic_win_loss": 0.015,
    "combat_entropy": 0.654, "between_combat_entropy": 0.432,
    "credit_diagnostics": {"combat": {"advantage_rms": 0.018}, "between_combat": {"advantage_rms": 0.125}},
    "actor_gradient_norm": 2.5, "actor_gradient_clip_scale": 1.0,
    "critic_gradient_norm": 6.0, "critic_gradient_clip_scale": 0.25,
    "actor_steps_performed": 2, "optimizer_steps_performed": 2, "kl_early_stop": True,
    "learning_rate": 0.005, "adamw_learning_rate": 0,
}


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _last_frame(stderr: io.StringIO) -> str:
    return Text.from_ansi(stderr.getvalue().rsplit("\x1b[2K", 1)[-1]).plain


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
        print("external stderr notice", file=sys.stderr, flush=True)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        print('{"type":"rloo_round_started"}', flush=True)
        console.handle({"type": "rloo_rollout_progress", "round": 2, "completed_runs": 8, "planned_runs": 8})
        console.handle({"type": "rloo_update_started", "round": 2, "valid_runs": 7, "mean_native_progress": 0.6})
        update_frame = _last_frame(stderr)
        assert "更新模型 · 第 2/3 轮" in update_frame
        assert "采集对局" not in update_frame
        console.handle({
            "type": "rloo_round_committed", "round": 2,
            "committed_policy_decisions_per_second": 196.5, "summary": _SUMMARY,
        })
        committed_frame = _last_frame(stderr)
        assert "2/3" in committed_frame
        assert "更新模型" not in committed_frame
        console.handle({"type": "rloo_evaluation_started", "round": 2, "attempts": 3})
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "completed_runs": 2, "attempts": 3})
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "completed_runs": 3, "attempts": 3})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "attempts": 3, "verified_terminal_runs": 0,
            "wins": 0, "act1_boss_wins": 0, "mean_remaining_progress": None,
        })
        assert "评估 · 第 2/3 轮" not in _last_frame(stderr)
        console.handle({"type": "rloo_round_started", "round": 3, "planned_runs": 8})
        console.handle({
            "type": "rloo_round_committed", "round": 3, "committed_policy_decisions_per_second": 214.0,
            "summary": {**_SUMMARY, "valid_runs": 8, "mean_native_progress": 0.7,
                        "mean_floors_reached": 21.5, "max_floors_reached": 40},
        })
        assert sys.stderr is not stderr

    assert sys.stderr is stderr
    raw_output = stderr.getvalue()
    assert "\x1b[2Kexternal stderr notice\n" in raw_output
    output = Text.from_ansi(raw_output.replace("\r", "\n")).plain
    assert "整局训练 · 统一 GAE · HL-Gauss Critic" in output
    assert "每轮 2 组 × 4 局 · 并发 4" in output
    assert "external stderr notice\n╭" in output
    assert "实验目录 output/[trial]" in output
    assert "采集对局 · 第 2/3 轮" in output
    assert "更新模型 · 第 2/3 轮" in output
    assert "评估 · 第 2/3 轮" in output
    for line in output.splitlines():
        if "首幕首领" in line:
            assert line.startswith("│")

    final_frame = _last_frame(stderr)
    assert "20,580,243 参数 · bfloat16" in final_frame
    assert "场景编码 · 宽度 384 · 8 个头 · ABCABC DE | FG" in final_frame
    assert "分层动作头" in final_frame
    assert "HL-Gauss Critic · 1 层" in final_frame
    assert "训练成绩 · 第 3/3 轮" in final_frame
    assert "评估成绩 · 第 2/3 轮" in final_frame
    assert "7/8" not in final_frame
    rows = [" ".join(line.split()) for line in final_frame.splitlines() if line.startswith("│ 整体")]
    assert rows == ["│ 整体 21.5 40 25.0% 2/8 3 8/8 │", "│ 整体 — — — 0/0 0 0/3 │"]
    assert "非零比例 75.0%" in output
    assert "学习率 0.005" in " ".join(output.split())
    assert "AdamW 0" in output
    assert "HL-Gauss 0.023" in output
    assert "胜率 BCE 0.015" in output
    assert "KL 早停" in output
    assert "战斗 0.654" in output
    assert "非战斗 0.432" in output
    assert "196.5 决策/秒" in output
    assert stdout.getvalue() == '{"type":"rloo_round_started"}\n'


def test_console_shows_shared_width_for_separate_scene_expert_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")
    model: JSONObject = {
        "width": 384, "heads": 6, "sceneLayers": "ABCDEFGHIJKL", "precision": "bfloat16", "critic": {"layers": 4},
        "characterExperts": {"layers": "ABCD", "sharedWidth": 640, "expertWidth": 512, "characters": ["Silent", "Defect"]},
        "sceneExperts": {"layers": "IJKL", "sharedWidth": 896, "expertWidth": 256, "scenes": ["combat", "card_select", "map", "meta"]},
    }
    with TrainingConsole() as console:
        console.handle({**_START, "model_configuration": model})
    frame = _last_frame(stderr)
    assert "角色专家 ABCD (640+512×2)" in frame
    assert "场景专家 IJKL (896+256×4)" in frame


def test_console_labels_curriculum_and_shows_new_ascension(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")
    panel: JSONObject = {"round": 2, "panel": "curriculum", "character": "Silent", "target_ascension": 3, "attempts": 4}
    with TrainingConsole() as console:
        console.handle({**_START, "curriculum": {"promotionWinRate": 0.55}})
        assert "课程评估 · 暂无结果" in _last_frame(stderr)
        console.handle({**panel, "type": "rloo_evaluation_started"})
        assert "课程评估 静默猎手 A3" in _last_frame(stderr)
        console.handle({**panel, "type": "rloo_evaluation", "wins": 3, "verified_terminal_runs": 4})
        console.handle({**panel, "type": "rloo_evaluation_summary", "greedy": True, "mean_win_rate": 0.75})
        console.handle({"type": "rloo_curriculum", "round": 2, "characters": [{
            "character": "Silent", "ascension": 3, "next_ascension": 4, "promoted": True, "passed": True,
            "peak_eval_win_rate": 0.75, "in_backoff": False, "verified_terminal_runs": 4, "attempts": 4, "wins": 3,
            "win_rate": 0.75, "consecutive_passes": 2, "reasons": [],
        }]})
        frame = " ".join(_last_frame(stderr).split())
        assert "课程评估" in frame and "课程贪心胜率（角色等权） 75.0%" in frame
        assert "静默猎手 A3" in frame and "升至 A4" in frame
        assert "75.0%" in frame and "否" in frame
        console.handle({"type": "rloo_evaluation_summary", "round": 3, "greedy": True, "mean_win_rate": 0.5})
        frame = _last_frame(stderr)
        assert "角色等权贪心胜率 50.0%" in frame
        assert "课程评估" not in frame and "升至 A4" not in frame


def test_bootstrap_only_reports_action_distillation(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")
    with TrainingConsole() as console:
        console.handle({**_START, "type": "bootstrap_started", "epochs": 1, "rounds": 1})
        console.handle({
            "type": "bootstrap_epoch_committed", "epoch": 1, "epochs": 1, "optimizer_updates": 8,
            "summary": {"bootstrap_policy_kl": 0.015, "actor_gradient_norm": 1.25},
        })
    frame = " ".join(_last_frame(stderr).split())
    assert "策略 KL 总计 0.0150" in frame
    assert "更新步 8" in frame
    assert "Actor 范数 1.250" in frame
    assert "Critic" not in frame


def test_training_console_keeps_all_latest_evaluations_and_equal_weight_win_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    roles = (
        ("CHARACTER.IRONCLAD", "铁甲战士"), ("CHARACTER.SILENT", "静默猎手"),
        ("CHARACTER.DEFECT", "故障机器人"), ("CHARACTER.REGENT", "储君"),
        ("CHARACTER.NECROBINDER", "亡灵契约师"), ("CHARACTER.FOOL", "愚者"),
    )
    openings: list[JSONObject] = [
        {"character": role, "ascension": level, "planned_runs": 4, "valid_runs": 2, "wins": 1,
         "act1_boss_wins": 1, "mean_floors_reached": 11.5, "max_floors_reached": 19}
        for level, (role, _) in enumerate(roles)
    ]
    openings.append({**openings[0], "ascension": 1})
    committed_round_2: JSONObject = {
        "type": "rloo_round_committed", "round": 2,
        "summary": {**_SUMMARY, "valid_runs": 14, "planned_runs": 28, "wins": 7, "act1_boss_wins": 7,
                    "mean_floors_reached": 11.5, "max_floors_reached": 19, "by_opening": [*openings]},
    }
    eval_round_2: list[JSONObject] = [
        {
            "type": "rloo_evaluation_restored" if level == 0 else "rloo_evaluation",
            "round": 2, "character": role, "target_ascension": level,
            "ascension": None, "verified_terminal_runs": 3, "attempts": 4, "wins": 0,
            "act1_boss_wins": 2, "mean_floors_reached": 20.0, "max_floors_reached": 21,
        }
        for level, (role, _) in enumerate(roles)
    ]
    summary: JSONObject = {"type": "rloo_evaluation_summary", "round": 2, "greedy": True, "mean_win_rate": 0.0}

    def feed_round_2(console: TrainingConsole) -> None:
        console.handle(_START)
        console.handle(committed_round_2)
        for event in eval_round_2:
            console.handle(event)
        console.handle(summary)

    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "24")
    with TrainingConsole() as console:
        feed_round_2(console)
        frame = _last_frame(stderr)
        training, evaluation = frame.split("评估成绩 · 第 2/3 轮")
        for level, (_, name) in enumerate(roles):
            assert f"{name} A{level} 11.5 19 50.0% 1/2 1 2/4" in " ".join(training.split())
            assert f"{name} A{level} 20.0 21 0.0% 0/3 2 3/4" in " ".join(evaluation.split())
        assert "铁甲战士 A1" in training
        assert "角色等权贪心胜率 0.0%" in evaluation
        assert frame.splitlines()[-1].endswith("╯")

        console.handle({
            "type": "rloo_evaluation", "round": 3, "character": roles[-1][0], "target_ascension": 6,
            "verified_terminal_runs": 3, "attempts": 3, "wins": 3, "act1_boss_wins": 3,
        })
        frame = _last_frame(stderr)
        _, evaluation = frame.split("评估成绩 · 第 3/3 轮")
        assert "愚者 A6 — — 100.0% 3/3 3 3/3" in " ".join(evaluation.split())
        assert "角色等权贪心胜率" not in evaluation
        assert "铁甲战士" not in evaluation

    active_evaluation: JSONObject = {
        "round": 3, "character": roles[-1][0], "target_ascension": 6, "attempts": 64,
    }
    for height, compact_recent in (("24", False), ("12", True)):
        compact_stderr = _Terminal()
        monkeypatch.setattr(sys, "stderr", compact_stderr)
        monkeypatch.setenv("COLUMNS", "40")
        monkeypatch.setenv("LINES", height)
        with TrainingConsole() as console:
            feed_round_2(console)
            console.handle({**active_evaluation, "type": "rloo_evaluation_started"})
            assert "Ctrl+C 停止" in _last_frame(compact_stderr).splitlines()[-1]
            console.handle({**active_evaluation, "type": "rloo_evaluation_progress", "completed_runs": 24})
        frame = _last_frame(compact_stderr)
        assert "胜率 50.0% 7/14" in frame
        assert any("评估" in line and "愚者 A6" in line and "24/64" in line for line in frame.splitlines())
        if compact_recent:
            assert "评估成绩 · 第 2/3 轮 · 最近 2 组" in frame
            assert "亡灵契约师 A4 均 20.0 高 21 首领 2" in frame
            assert "愚者 A5 均 20.0 高 21 首领 2" in frame
            assert "胜率 0.0% 0/3 有效 3/4" in frame
        else:
            for level, (_, name) in enumerate(roles):
                assert f"{name} A{level}" in frame


@pytest.mark.parametrize(("width", "height"), [("40", "24"), ("80", "12")])
def test_training_console_keeps_progress_and_results_in_small_terminal(
    monkeypatch: pytest.MonkeyPatch, width: str, height: str,
) -> None:
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", width)
    monkeypatch.setenv("LINES", height)
    start_event: JSONObject = {
        **_START, "rounds": 256, "completed_rounds": 126,
        "experiment_dir": "/long/parent/" * 10 + "trial",
    }

    progress_stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", progress_stderr)
    with TrainingConsole() as console:
        console.handle(start_event)
        console.handle({"type": "rloo_round_committed", "round": 127, "summary": _SUMMARY})
        console.handle({"type": "rloo_evaluation_started", "round": 127, "attempts": 64})
        console.handle({"type": "rloo_evaluation_progress", "round": 127, "completed_runs": 26, "attempts": 64})
    progress_frame = _last_frame(progress_stderr)
    assert "127/256" in progress_frame
    assert "26/64" in progress_frame

    completed_stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", completed_stderr)
    with TrainingConsole() as console:
        console.handle(start_event)
        console.handle({"type": "rloo_round_committed", "round": 127, "summary": _SUMMARY})
        console.handle({
            "type": "rloo_evaluation", "round": 127, "attempts": 64, "verified_terminal_runs": 59,
            "wins": 5, "act1_boss_wins": 29, "mean_floors_reached": 15.5, "max_floors_reached": 42,
        })
        console.handle({"type": "rloo_round_started", "round": 128, "planned_runs": 8})
        frame = _last_frame(completed_stderr)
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


def test_training_console_shows_phase_credit_and_independent_gradient_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")
    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_round_started", "round": 2, "planned_runs": 8})
        assert "0/8" in _last_frame(stderr)
        console.handle({"type": "rloo_update_started", "round": 2})
        console.handle({
            "type": "rloo_round_committed", "round": 2, "summary": {**_SUMMARY, "valid_runs": 4},
        })
        frame = " ".join(_last_frame(stderr).split())
        assert "胜局/有效" in frame and "有效/计划" in frame and "4/8" in frame
        assert "50.0%" in frame and "组内标准差 0.200" in frame
        assert "优势 RMS 战斗 0.018 局外 0.125" in frame
        assert "Actor 范数 2.500 裁剪系数 1.000" in frame
        assert "Critic 范数 6.000 裁剪系数 0.250" in frame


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
        frame = _last_frame(stderr)
        assert "正在停止 · 等待清理" in frame
        assert "采集对局" not in frame
        raise KeyboardInterrupt

    assert sys.stderr is stderr
    final_frame = _last_frame(stderr)
    assert "已中断" in final_frame
    assert "训练进度 1/3" in final_frame


def test_training_console_tracks_concurrent_character_evaluations_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")

    in_flight_stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", in_flight_stderr)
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
    mid_frame = _last_frame(in_flight_stderr)
    assert "评估 静默猎手 A0" in mid_frame and "3/4" in mid_frame
    assert "评估 铁甲战士 A0" not in mid_frame
    assert "铁甲战士 A0" in mid_frame

    done_stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", done_stderr)
    with TrainingConsole() as console:
        console.handle(_START)
        console.handle({"type": "rloo_evaluation_started", "round": 2, "character": "Ironclad", "target_ascension": 0, "attempts": 4})
        console.handle({"type": "rloo_evaluation_started", "round": 2, "character": "Silent", "target_ascension": 0, "attempts": 4})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "character": "Ironclad", "target_ascension": 0,
            "verified_terminal_runs": 4, "attempts": 4, "wins": 1, "act1_boss_wins": 2,
            "mean_floors_reached": 12.0, "max_floors_reached": 18,
        })
        console.handle({"type": "rloo_evaluation_progress", "round": 2, "character": "Silent", "completed_runs": 3, "attempts": 4})
        console.handle({
            "type": "rloo_evaluation", "round": 2, "character": "Silent", "target_ascension": 0,
            "verified_terminal_runs": 4, "attempts": 4, "wins": 2, "act1_boss_wins": 3,
            "mean_floors_reached": 15.0, "max_floors_reached": 20,
        })
    final_frame = _last_frame(done_stderr)
    assert "评估 静默猎手 A0" not in final_frame
    assert "评估 铁甲战士 A0" not in final_frame
    assert "铁甲战士 A0" in final_frame
    assert "静默猎手 A0" in final_frame
