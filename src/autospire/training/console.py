"""Render synchronous training events for an interactive stderr terminal."""

import sys
from asyncio import CancelledError
from dataclasses import dataclass
from types import TracebackType
from typing import Self, cast

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Column, Table
from rich.text import Text

from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training import character_label


def _metric(value: JSONValue, spec: str = ".3f") -> str:
    # The training emitter supplies numeric values, or None when a metric is unavailable.
    return "—" if value is None else format(cast(int | float, value), spec)


def _line(label: str, style: str = "") -> Text:
    return Text(label, style=style, no_wrap=True, overflow="ellipsis")


def _model_lines(event: JSONObject) -> tuple[Text, ...]:
    model = json_object(event["model_configuration"], "Model configuration")
    parameters = cast(int, event["parameter_count"])
    active = cast(int | None, event.get("active_parameter_count"))
    param_summary = f"{parameters:,} 参数" if active is None else f"{parameters:,} 参数（激活 {active:,}）"
    scene_line = f"场景编码 · 宽度 {model['width']} · {model['heads']} 个头 · {model['sceneLayers']}"
    routes = []
    if (raw_characters := model.get("characterExperts")) is not None:
        chars = json_object(raw_characters, "Character experts configuration")
        count = len(cast(list[JSONValue], chars["characters"]))
        routes.append(f"角色专家 {chars['layers']} ({chars['sharedWidth']}+{chars['expertWidth']}×{count})")
    if (raw_scenes := model.get("sceneExperts")) is not None:
        scenes = json_object(raw_scenes, "Scene experts configuration")
        count = len(cast(list[JSONValue], scenes["scenes"]))
        shared = f"{scenes['sharedWidth']}+" if "sharedWidth" in scenes else ""
        routes.append(f"场景专家 {scenes['layers']} ({shared}{scenes['expertWidth']}×{count})")
    head_line = "分层动作头 · 类别概率 × 类内条件概率"
    if event["type"] == "rloo_started":
        layers = json_object(model["critic"], "Critic configuration")["layers"]
        head_line += f" · HL-Gauss Critic · {layers} 层"
    lines = [
        _line(f"模型 · {param_summary} · {model['precision']}", "bold"),
        _line(scene_line),
        _line(head_line),
    ]
    if routes:
        lines.append(_line(" · ".join(routes)))
    lines.append(_line(f"实验目录 {event['experiment_dir']}", "dim"))
    return tuple(lines)


def _opening(character: str | None, ascension: JSONValue, *, short: bool = False) -> str:
    if character is None:
        return "整体"
    name = character_label(character)
    level = _metric(ascension, "d")
    return f"{name} A{level}" if short else f"{name} · 进阶 {level}"


def _promotion_status(row: JSONObject) -> str:
    if row["promoted"]:
        if row.get("forced_by_win_rate"):
            return f"高速升至 A{row['next_ascension']}"
        return f"升至 A{row['next_ascension']}"
    if row["passed"]:
        return f"连续达标 {row['consecutive_passes']} 次"
    if "max_ascension" in cast(list[str], row["reasons"]):
        return "已达上限"
    return "未达标"


@dataclass(frozen=True, slots=True)
class _Outcome:
    opening: str
    mean: str
    maximum: str
    win_rate: str
    wins: str
    boss: str
    valid: str
    curriculum: JSONObject | None = None

    @classmethod
    def from_metrics(
        cls, metrics: JSONObject, opening: str, *, valid_key: str = "valid_runs", total_key: str = "planned_runs",
        curriculum: bool = False,
    ) -> Self:
        valid = cast(int | None, metrics.get(valid_key))
        wins = cast(int | None, metrics.get("wins"))
        rate = wins / valid if wins is not None and valid else None
        return cls(
            opening,
            _metric(metrics.get("mean_floors_reached"), ".1f"),
            _metric(metrics.get("max_floors_reached"), "d"),
            _metric(metrics["win_rate"] if curriculum else rate, ".1%"),
            f"{_metric(wins, 'd')}/{_metric(valid, 'd')}",
            _metric(metrics.get("act1_boss_wins"), "d"),
            f"{_metric(valid, 'd')}/{_metric(metrics.get(total_key), 'd')}",
            metrics if curriculum else None,
        )

    def compact(self) -> Group:
        if self.curriculum is not None:
            return Group(
                _line(f"{self.opening} · {_promotion_status(self.curriculum)}"),
                _line(f"胜率 {self.win_rate} {self.wins} 有效 {self.valid}"),
            )
        floors = (
            f"平均 {self.mean} 最高 {self.maximum} 首幕首领 {self.boss}"
            if self.opening == "整体" else f"{self.opening} 均 {self.mean} 高 {self.maximum} 首领 {self.boss}"
        )
        return Group(
            _line(floors),
            _line(f"胜率 {self.win_rate} {self.wins} 有效 {self.valid}"),
        )


def _outcomes_table(rows: tuple[_Outcome, ...]) -> Table:
    table = Table(box=None, expand=True, padding=(0, 1), pad_edge=False, header_style="dim")
    table.add_column("角色 / 进阶", ratio=1, no_wrap=True)
    if rows[0].curriculum is not None:
        for label in ("胜率", "有效/计划", "峰值", "回退", "升阶"):
            table.add_column(label, justify="right", no_wrap=True)
        for row in rows:
            gate = row.curriculum
            assert gate is not None
            peak = _metric(gate.get("peak_eval_win_rate"), ".1%")
            backoff = "是" if gate.get("in_backoff") else "否"
            table.add_row(
                _line(row.opening), row.win_rate, row.valid, peak, backoff, _promotion_status(gate),
            )
        return table
    for label in ("平均楼层", "最高楼层", "胜率", "胜局/有效", "首幕首领", "有效/计划"):
        table.add_column(label, justify="right", no_wrap=True)
    for row in rows:
        table.add_row(
            _line(row.opening), row.mean, row.maximum, row.win_rate, row.wins, row.boss, row.valid,
        )
    return table


@dataclass(frozen=True, slots=True)
class _Dashboard:
    progress: tuple[Progress, ...]
    progress_lines: int
    model: tuple[Text, ...]
    plan: Text
    status: Text | None
    training_title: Text
    training: tuple[_Outcome, ...]
    evaluation_title: Text
    evaluation_score: str
    evaluations: tuple[_Outcome, ...]
    details: Table | None
    title: str = "整局训练 · 统一 GAE · HL-Gauss Critic"

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        room = options.max_height - self.progress_lines - 2
        panels: list[RenderableType]
        if options.max_width < 80 or room < 13:
            # Keep enough room for both summaries and any in-flight work before optional context.
            panels = [self.training_title]
            if self.training:
                panels.append(self.training[0].compact())
                room -= 2
            room -= 2
            limit = max(1, room // 2)
            title = self.evaluation_title
            if len(self.evaluations) > limit:
                title = _line(f"{title.plain} · 最近 {limit} 组", "bold cyan")
            panels.append(title)
            if self.evaluation_score and room > 2 * len(self.evaluations):
                panels.append(_line(self.evaluation_score, "bold cyan"))
                room -= 1
            for evaluation in self.evaluations[-limit:]:
                panels.append(evaluation.compact())
                room -= 2
            if room > 0:
                panels.append(self.model[0])
        else:
            evaluation_height = 2 + len(self.evaluations) if self.evaluations else 1
            training_limit = room - evaluation_height - 2
            if len(self.training) > training_limit:
                training_limit = max(1, training_limit - 1)
            visible = self.training[:training_limit]
            panels = [self.training_title]
            if visible:
                panels.append(_outcomes_table(visible))
            title = self.evaluation_title
            if self.evaluation_score:
                title = _line(f"{title.plain} · {self.evaluation_score}", "bold cyan")
            panels.append(title)
            if self.evaluations:
                panels.append(_outcomes_table(self.evaluations))
            room -= (2 + len(visible) if visible else 1) + evaluation_height
            if len(visible) < len(self.training) and room > 0:
                panels.append(_line(f"另有 {len(self.training) - len(visible)} 个训练分组", "dim"))
                room -= 1
            if room > 0:
                panels.append(self.model[0])
                room -= 1
            if self.details is not None and room >= self.details.row_count:
                panels.append(self.details)
                room -= self.details.row_count
            panels.extend((*self.model[1:], self.plan)[:max(0, room)])
        progress = Group(*self.progress)
        if options.max_width < 55:
            # Leave room for the active role and run count when the bars and timers cannot fit.
            progress = Group(*(
                _line(f"{int(task.completed)}/{int(task.total)}  {task.description}"
                      if task.total is not None else task.description)
                for stage in self.progress for task in stage.tasks
            ))
        yield Panel(
            Group(progress, *panels), title=self.title, title_align="left", border_style="cyan",
            subtitle=self.status, subtitle_align="right",
        )


class TrainingConsole:
    def __init__(self) -> None:
        self._progress: Progress | None = None
        self._games: Progress | None = None
        self._activity: Progress | None = None
        self._live: Live | None = None
        if sys.stderr.isatty():
            console = Console(file=sys.stderr)
            self._progress = Progress(
                TextColumn("{task.description}", markup=False, table_column=Column(no_wrap=True)),
                MofNCompleteColumn(table_column=Column(no_wrap=True)),
                BarColumn(bar_width=None, table_column=Column(ratio=1)), TimeElapsedColumn(),
                console=console, auto_refresh=False, expand=True,
            )
            self._games = Progress(
                TextColumn("{task.description}", markup=False, table_column=Column(no_wrap=True)),
                MofNCompleteColumn(table_column=Column(no_wrap=True)),
                BarColumn(bar_width=None, table_column=Column(ratio=1)),
                TextColumn("剩余", style="dim"), TimeRemainingColumn(compact=True),
                console=console, auto_refresh=False, expand=True,
            )
            self._activity = Progress(
                SpinnerColumn(style="cyan"),
                TextColumn("{task.description}", markup=False, table_column=Column(no_wrap=True)),
                TimeElapsedColumn(), console=console, auto_refresh=False,
            )
            self._live = Live(console=console, refresh_per_second=4,
                              redirect_stdout=False, redirect_stderr=True)
        self._overall: TaskID | None = None
        self._phases: dict[tuple[str, int, str | None], tuple[Progress, TaskID]] = {}
        self._rounds = 0
        self._mode: str | None = None
        self._model: tuple[Text, ...] = ()
        self._plan = Text()
        self._status: Text | None = _line("Ctrl+C 停止", "dim")
        self._training_title = _line("训练成绩 · 暂无结果", "dim")
        self._training: tuple[_Outcome, ...] = ()
        self._round_details: Table | None = None
        self._evaluation_round: int | None = None
        self._curriculum_panel = False
        self._evaluations: dict[str | None, _Outcome] = {}
        self._evaluation_score = ""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._live is not None:
            if self._live.is_started:
                self._status = None
                if isinstance(exc_value, (KeyboardInterrupt, CancelledError)):
                    self._clear_phases()
                    self._status = _line("已中断", "yellow")
                self._live.update(self._dashboard())
            self._live.stop()

    def _start_phase(self, key: tuple[str, int, str | None], description: str, *, total: int | None = None) -> None:
        assert self._games is not None and self._activity is not None
        phase = self._activity if total is None else self._games
        self._phases[key] = phase, phase.add_task(description, total=total)

    def _end_phase(self, key: tuple[str, int, str | None]) -> None:
        finished = self._phases.pop(key, None)
        if finished is not None:
            progress, task = finished
            progress.remove_task(task)

    def _clear_phases(self) -> None:
        for key in tuple(self._phases):
            self._end_phase(key)

    def _dashboard(self) -> _Dashboard:
        assert self._model and self._progress is not None
        progress = (self._progress, *dict.fromkeys(phase for phase, _ in self._phases.values()))
        panel_name = "课程评估" if self._curriculum_panel else "评估成绩"
        evaluation_title = (
            _line(f"{panel_name} · 暂无结果", "dim") if self._evaluation_round is None
            else _line(f"{panel_name} · 第 {self._evaluation_round}/{self._rounds} 轮", "bold cyan")
        )
        title = (
            "离线软标签预热 · 策略 KL 散度"
            if self._mode == "bootstrap"
            else "整局训练 · 统一 GAE · HL-Gauss Critic"
        )
        return _Dashboard(
            progress, len(self._phases) + 1, self._model, self._plan, self._status,
            self._training_title, self._training, evaluation_title, self._evaluation_score, tuple(self._evaluations.values()),
            self._round_details, title=title,
        )

    def _select_evaluation_round(self, round_index: int, curriculum: bool) -> None:
        if round_index != self._evaluation_round or curriculum != self._curriculum_panel:
            self._curriculum_panel = curriculum
            self._evaluation_round = round_index
            self._evaluations.clear()
            self._evaluation_score = ""

    def _round_label(self, event: JSONObject) -> str:
        return f"第 {event['round']}/{self._rounds} 轮"

    def _round_result(self, event: JSONObject) -> None:
        summary = json_object(event["summary"], "Round summary")
        self._training_title = _line(f"训练成绩 · {self._round_label(event)}", "bold cyan")
        openings = cast(list[JSONObject] | None, summary.get("by_opening"))
        self._training = (
            _Outcome.from_metrics(summary, "整体"),
            *(_Outcome.from_metrics(
                row, _opening(cast(str, row["character"]), row["ascension"], short=True),
            ) for row in openings or ()),
        )
        details = Table.grid(padding=(0, 1))
        details.add_column(style="dim", no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_row(
            "优势", f"组内标准差 {_metric(summary.get('mean_within_group_score_sd'))}",
            f"平均绝对值 {_metric(summary.get('mean_abs_advantage'))}",
            f"非零比例 {_metric(summary.get('nonzero_advantage_fraction'), '.1%')}",
        )
        phases = cast(dict[str, JSONObject] | None, summary.get("credit_diagnostics"))
        if phases:
            details.add_row(
                "优势 RMS", f"战斗 {_metric(phases['combat']['advantage_rms'])}",
                f"局外 {_metric(phases['between_combat']['advantage_rms'])}",
            )
        details.add_row(
            "损失", f"策略 {_metric(summary.get('policy_loss'))}",
            f"HL-Gauss {_metric(summary.get('critic_value_loss'))}",
            f"胜率 BCE {_metric(summary.get('critic_win_loss'))}",
        )
        if "actor_steps_performed" in summary:
            details.add_row(
                "更新步", f"Actor {_metric(summary['actor_steps_performed'], 'd')}",
                f"优化器 {_metric(summary['optimizer_steps_performed'], 'd')}",
                "KL 早停" if summary["kl_early_stop"] else "",
            )
        c_ent = summary.get("combat_entropy")
        b_ent = summary.get("between_combat_entropy")
        if c_ent is not None or b_ent is not None:
            details.add_row(
                "熵",
                f"战斗 {_metric(c_ent)}" if c_ent is not None else "",
                f"非战斗 {_metric(b_ent)}" if b_ent is not None else "",
            )
        for label, key in (("Actor", "actor"), ("Critic", "critic")):
            details.add_row(
                label, f"范数 {_metric(summary.get(f'{key}_gradient_norm'))}",
                f"裁剪系数 {_metric(summary.get(f'{key}_gradient_clip_scale'))}",
            )
        speed = event.get("committed_policy_decisions_per_second")
        details.add_row(
            "性能", f"采集 {_metric(summary.get('capture_seconds'), '.1f')} 秒",
            f"更新 {_metric(summary.get('update_seconds'), '.1f')} 秒",
            f"{_metric(speed, '.1f')} 决策/秒" if speed is not None else "",
        )
        rate = summary.get("learning_rate")
        adamw_rate = summary.get("adamw_learning_rate")
        if rate is not None or adamw_rate is not None:
            details.add_row(
                "学习率", _metric(rate, ".3g") if rate is not None else "",
                f"AdamW {_metric(adamw_rate, '.3g')}" if adamw_rate is not None else "",
            )
        self._round_details = details

    def _bootstrap_epoch_result(self, event: JSONObject) -> None:
        raw_summary = event.get("summary")
        summary = json_object(raw_summary, "Bootstrap summary") if isinstance(raw_summary, dict) else {}
        epoch = cast(int, event.get("epoch", event.get("round", 0)))
        epochs = event.get("epochs")
        shards_done = event.get("shards_completed")
        shards_total = event.get("shards_total")
        epoch_label = f"第 {epoch}/{epochs} 轮" if isinstance(epochs, int) and epochs > 0 else f"第 {epoch} 轮"
        shard_suffix = (
            f" · 分片 {shards_done}/{shards_total}"
            if isinstance(shards_done, int) and isinstance(shards_total, int) and shards_total > 0
            else ""
        )
        self._training_title = _line(f"预热指标 · {epoch_label}{shard_suffix}", "bold cyan")
        self._training = ()
        details = Table.grid(padding=(0, 1))
        details.add_column(style="dim", no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)

        def _val(key: str) -> JSONValue:
            return summary[key] if key in summary else event.get(key)

        details.add_row(
            "策略 KL",
            f"总计 {_metric(_val('bootstrap_policy_kl'), '.4f')}",
            f"战斗 {_metric(_val('bootstrap_combat_policy_kl'), '.4f')}",
            f"局外 {_metric(_val('bootstrap_between_combat_policy_kl'), '.4f')}",
        )
        if _val("bootstrap_critic_bce") is not None:
            details.add_row(
                "Critic",
                f"BCE {_metric(_val('bootstrap_critic_bce'), '.4f')}",
                f"Brier {_metric(_val('bootstrap_critic_brier'), '.4f')}",
                f"EV {_metric(_val('bootstrap_critic_ev'), '.3f')}",
            )
        details.add_row("更新步", _metric(event.get("optimizer_updates"), "d"))
        if summary.get("actor_gradient_norm") is not None:
            details.add_row(
                "Actor", f"范数 {_metric(summary.get('actor_gradient_norm'))}",
                f"裁剪系数 {_metric(summary.get('actor_gradient_clip_scale'))}",
            )
        if summary.get("critic_gradient_norm") is not None:
            details.add_row(
                "Critic 梯度", f"范数 {_metric(summary.get('critic_gradient_norm'))}",
                f"裁剪系数 {_metric(summary.get('critic_gradient_clip_scale'))}",
            )
        speed = event.get("committed_policy_decisions_per_second")
        details.add_row(
            "性能",
            f"重放 {_metric(summary.get('replay_seconds'), '.1f')} 秒",
            f"更新 {_metric(summary.get('update_seconds'), '.1f')} 秒",
            f"{_metric(speed, '.1f')} 决策/秒" if speed is not None else "",
        )
        rate = _val("learning_rate")
        if rate is not None:
            details.add_row("学习率", _metric(rate, ".3g"), "", "")
        self._round_details = details

    def handle(self, event: JSONValue) -> None:
        progress = self._progress
        live = self._live
        if progress is None or live is None or not isinstance(event, dict):
            return
        round_index = cast(int, event.get("round"))
        rollout = "rollout", round_index, None
        update = "update", round_index, None
        evaluation = "evaluation", round_index, cast(str | None, event.get("character"))
        match event.get("type"):
            case "rloo_started":
                self._rounds = cast(int, event["rounds"])
                self._mode = cast(str | None, event.get("mode"))
                self._curriculum_panel = event.get("curriculum") is not None
                self._model = _model_lines(event)
                self._plan = _line(f"每轮 {event['groups_per_round']} 组 × {event['group_size']} 局"
                                   f" · 并发 {event['rollout_concurrency']}", "dim")
                self._overall = progress.add_task("训练进度", total=self._rounds,
                                                  completed=cast(int, event["completed_rounds"]))
                live.update(self._dashboard())
                live.start(refresh=True)
                return
            case "bootstrap_started":
                self._rounds = cast(int, event.get("rounds", event.get("epochs", 1)))
                self._mode = "bootstrap"
                self._model = _model_lines(event)
                self._plan = _line(
                    f"离线软标签预热 · {event.get('shards', '—')} 分片 · "
                    f"{event.get('episodes', '—')} 局 · {_metric(event.get('decisions'), ',d')} 决策",
                    "dim",
                )
                self._training_title = _line("预热指标 · 等待首轮完成", "dim")
                self._overall = progress.add_task("预热进度", total=self._rounds, completed=0)
                live.update(self._dashboard())
                live.start(refresh=True)
                return
            case "bootstrap_epoch_committed":
                self._clear_phases()
                assert self._overall is not None
                step = cast(int, event.get("round", event.get("epoch", 0)))
                progress.update(self._overall, completed=step)
                self._bootstrap_epoch_result(event)
            case "bootstrap_completed":
                self._clear_phases()
                self._status = _line("预热完成", "green")
            case "rloo_round_started":
                self._start_phase(rollout, f"采集对局 · {self._round_label(event)}", total=cast(int, event["planned_runs"]))
            case "rloo_rollout_progress" | "rloo_evaluation_progress":
                stage, task = self._phases[rollout if event["type"] == "rloo_rollout_progress" else evaluation]
                stage.update(task, completed=cast(int, event["completed_runs"]))
                return
            case "rloo_update_started":
                self._end_phase(rollout)
                self._start_phase(update, f"更新模型 · {self._round_label(event)}")
            case "rloo_round_committed":
                self._end_phase(update)
                self._end_phase(rollout)
                assert self._overall is not None
                progress.update(self._overall, completed=cast(int, event["round"]))
                self._round_result(event)
            case "rloo_evaluation_started":
                kind = "课程评估" if event.get("panel") == "curriculum" else "评估"
                label = f"{kind} · {self._round_label(event)}"
                if (character := event.get("character")) is not None:
                    opening = _opening(cast(str, character), event.get("target_ascension"), short=True)
                    label = f"{kind} {opening} · {event['round']}/{self._rounds}"
                self._start_phase(evaluation, label, total=cast(int, event["attempts"]))
            case "rloo_evaluation" | "rloo_evaluation_restored":
                self._end_phase(evaluation)
                self._select_evaluation_round(round_index, event.get("panel") == "curriculum")
                evaluation_character = cast(str | None, event.get("character"))
                ascension = event.get("ascension")
                if ascension is None:
                    ascension = event.get("target_ascension")
                self._evaluations[evaluation_character] = _Outcome.from_metrics(
                    event, _opening(evaluation_character, ascension, short=True), valid_key="verified_terminal_runs",
                    total_key="attempts",
                )
            case "rloo_evaluation_summary":
                self._select_evaluation_round(round_index, event.get("panel") == "curriculum")
                method = "贪心" if event["greedy"] else "采样"
                name = f"课程{method}胜率（角色等权）" if self._curriculum_panel else f"角色等权{method}胜率"
                self._evaluation_score = f"{name} {_metric(event['mean_win_rate'], '.1%')}"
            case "rloo_curriculum":
                self._select_evaluation_round(round_index, True)
                self._evaluations.clear()
                for row in cast(list[JSONObject], event["characters"]):
                    character = cast(str, row["character"])
                    shown_ascension = row.get("landing_ascension", row["ascension"])
                    self._evaluations[character] = _Outcome.from_metrics(
                        row, _opening(character, shown_ascension, short=True),
                        valid_key="verified_terminal_runs", total_key="attempts", curriculum=True,
                    )
            case "rloo_stopping":
                self._clear_phases()
                self._status = _line("正在停止 · 等待清理", "yellow")
            case _:
                return
        live.update(self._dashboard(), refresh=True)
