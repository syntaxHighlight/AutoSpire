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
from autospire.training._labels import character_label


def _metric(value: JSONValue, spec: str = ".3f") -> str:
    # The training emitter supplies numeric values, or None when a metric is unavailable.
    return "—" if value is None else format(cast(int | float, value), spec)


def _line(label: str, style: str = "") -> Text:
    return Text(label, style=style, no_wrap=True, overflow="ellipsis")


def _model_lines(event: JSONObject) -> tuple[Text, ...]:
    model = json_object(event["model_configuration"], "Model configuration")
    parameters = cast(int, event["parameter_count"])
    active = cast(int | None, event.get("active_parameter_count"))
    layers = json_object(model["critic"], "Critic configuration")["layers"]
    param_summary = f"{parameters:,} 参数" if active is None else f"{parameters:,} 参数（激活 {active:,}）"
    scene_line = f"场景编码 · 宽度 {model['width']} · {model['heads']} 个头 · {model['sceneLayers']}"
    if (raw_experts := model.get("characterExperts")) is not None:
        experts = json_object(raw_experts, "Character experts configuration")
        chars = experts["characters"]
        char_count = len(chars) if isinstance(chars, list) else 0
        scene_line += (
            f" · 角色专家 {experts['layers']} ({experts['sharedWidth']}+{experts['expertWidth']}×{char_count})"
        )
    return (
        _line(f"模型 · {param_summary} · {model['precision']} · {event['optimizer']}", "bold"),
        _line(scene_line),
        _line(f"MinGRU · {model['historySlots']} 个槽 · {model['historyLayers']} 层"
              f" · 宽度 {model.get('historyWidth', model['width'])}  |  Critic · {layers} 层"),
        _line(f"实验目录 {event['experiment_dir']}", "dim"),
    )


def _opening(character: str | None, ascension: JSONValue, *, short: bool = False) -> str:
    if character is None:
        return "整体"
    name = character_label(character)
    level = _metric(ascension, "d")
    return f"{name} A{level}" if short else f"{name} · 进阶 {level}"


@dataclass(frozen=True, slots=True)
class _Outcome:
    opening: str
    mean: str
    maximum: str
    win_rate: str
    wins: str
    boss: str
    valid: str
    segments: bool

    @classmethod
    def from_metrics(
        cls, metrics: JSONObject, opening: str, *, valid_key: str = "valid_runs", total_key: str = "planned_runs",
        segments: bool = False,
    ) -> Self:
        valid = cast(int | None, metrics.get(valid_key))
        wins = cast(int | None, metrics.get("wins"))
        return cls(
            opening,
            _metric(metrics.get("mean_floors_reached"), ".1f"),
            _metric(metrics.get("max_floors_reached"), "d"),
            _metric(wins / valid if wins is not None and valid else None, ".1%"),
            f"{_metric(wins, 'd')}/{_metric(valid, 'd')}",
            _metric(metrics.get("act1_boss_wins"), "d"),
            f"{_metric(valid, 'd')}/{_metric(metrics.get(total_key), 'd')}",
            segments,
        )

    def compact(self) -> Group:
        floors = (
            f"平均 {self.mean} 最高 {self.maximum} 首幕首领 {self.boss}"
            if self.opening == "整体" else f"{self.opening} 均 {self.mean} 高 {self.maximum} 首领 {self.boss}"
        )
        return Group(
            _line(floors),
            _line(f"胜率 {self.win_rate} {self.wins} {'终局/片段' if self.segments else '有效'} {self.valid}"),
        )


def _outcomes_table(rows: tuple[_Outcome, ...]) -> Table:
    table = Table(box=None, expand=True, padding=(0, 1), pad_edge=False, header_style="dim")
    table.add_column("角色 / 进阶", ratio=1, no_wrap=True)
    wins, count = ("胜局/终局", "终局/片段") if rows[0].segments else ("胜局/有效", "有效/计划")
    for label in ("平均楼层", "最高楼层", "胜率", wins, "首幕首领", count):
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
    evaluations: tuple[_Outcome, ...]
    promotions: tuple[Text, ...]
    details: Table | None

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
            for evaluation in self.evaluations[-limit:]:
                panels.append(evaluation.compact())
                room -= 2
            context = [*self.promotions[-1:], self.model[0]]
            panels.extend(context[:max(0, room)])
        else:
            # Evaluation rows take priority when the curriculum mixes several ascensions per role.
            evaluation_height = 2 + len(self.evaluations) if self.evaluations else 1
            promotions = self.promotions[:max(0, room - evaluation_height - 3)]
            training_limit = room - evaluation_height - len(promotions) - 2
            if len(self.training) > training_limit:
                training_limit = max(1, training_limit - 1)
            visible = self.training[:training_limit]
            panels = [self.training_title]
            if visible:
                panels.append(_outcomes_table(visible))
            panels.append(self.evaluation_title)
            if self.evaluations:
                panels.append(_outcomes_table(self.evaluations))
            panels.extend(promotions)
            room -= (2 + len(visible) if visible else 1) + evaluation_height + len(promotions)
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
            Group(progress, *panels), title="RLOO / GAE 训练", title_align="left", border_style="cyan",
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
        self._model: tuple[Text, ...] = ()
        self._plan = Text()
        self._status: Text | None = _line("Ctrl+C 停止", "dim")
        self._training_title = _line("训练成绩 · 暂无结果", "dim")
        self._training: tuple[_Outcome, ...] = ()
        self._round_details: Table | None = None
        self._evaluation_round: int | None = None
        self._evaluations: dict[str | None, _Outcome] = {}
        self._promotions: dict[str, Text] = {}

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
        evaluation_title = (
            _line("评估成绩 · 暂无结果", "dim") if self._evaluation_round is None
            else _line(f"评估成绩 · 第 {self._evaluation_round}/{self._rounds} 轮", "bold cyan")
        )
        return _Dashboard(
            progress, len(self._phases) + 1, self._model, self._plan, self._status,
            self._training_title, self._training, evaluation_title, tuple(self._evaluations.values()),
            tuple(self._promotions.values()), self._round_details,
        )

    def _round_label(self, event: JSONObject) -> str:
        return f"第 {event['round']}/{self._rounds} 轮"

    def _round_result(self, event: JSONObject) -> None:
        summary = json_object(event["summary"], "Round summary")
        gae = summary["credit_mode"] == "gae"
        mode = (
            f"GAE · 终局 {summary['terminal_runs']} · 截断 {summary['truncated_segments']}"
            if gae else "RLOO"
        )
        self._training_title = _line(f"训练成绩 · {self._round_label(event)} · {mode}", "bold cyan")
        openings = cast(list[JSONObject] | None, summary.get("by_opening"))
        self._training = (
            _Outcome.from_metrics(summary, "整体", segments=gae),
            *(_Outcome.from_metrics(
                row, _opening(cast(str, row["character"]), row["ascension"], short=True), segments=gae,
            ) for row in openings or ()),
        )
        details = Table.grid(padding=(0, 1))
        details.add_column(style="dim", no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_column(no_wrap=True)
        details.add_row(
            "优势", (f"预算耗尽 {summary['budget_exhausted']}" if gae
                   else f"组内标准差 {_metric(summary['mean_within_group_score_sd'])}"),
            f"平均绝对值 {_metric(summary['mean_abs_advantage'])}",
            f"非零比例 {_metric(summary['nonzero_advantage_fraction'], '.1%')}",
        )
        critic = summary.get("critic_value_loss")
        details.add_row(
            "损失", f"策略 {_metric(summary['policy_loss'])}", f"后继 {_metric(summary['difference_loss'])}",
            f"Critic {_metric(critic)}" if critic is not None else "",
        )
        c_ent = summary.get("combat_entropy")
        b_ent = summary.get("between_combat_entropy")
        if c_ent is not None or b_ent is not None:
            details.add_row(
                "熵",
                f"战斗 {_metric(c_ent)}" if c_ent is not None else "",
                f"非战斗 {_metric(b_ent)}" if b_ent is not None else "",
            )
        speed = event.get("committed_policy_decisions_per_second")
        details.add_row(
            "性能", f"采集 {_metric(summary['capture_seconds'], '.1f')} 秒",
            f"更新 {_metric(summary['update_seconds'], '.1f')} 秒",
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
                self._model = _model_lines(event)
                self._plan = _line(f"RLOO {event['groups_per_round']} 组 × {event['group_size']} 局"
                                   f" · GAE {event['rollout_concurrency']} 槽 × {event['gae_horizon']} 步", "dim")
                self._overall = progress.add_task("训练进度", total=self._rounds,
                                                  completed=cast(int, event["completed_rounds"]))
                live.update(self._dashboard())
                live.start(refresh=True)
                return
            case "rloo_round_started":
                if event["credit_mode"] == "gae":
                    self._start_phase(rollout, f"采集 GAE 片段 · {self._round_label(event)}")
                else:
                    self._start_phase(rollout, f"采集对局 · {self._round_label(event)}", total=cast(int, event["planned_runs"]))
            case "rloo_rollout_progress" | "rloo_evaluation_progress":
                stage, task = self._phases[rollout if event["type"] == "rloo_rollout_progress" else evaluation]
                stage.update(task, completed=cast(int, event["completed_runs"]))
                return
            case "rloo_update_started":
                self._end_phase(rollout)
                mode = "GAE" if event["credit_mode"] == "gae" else "RLOO"
                self._start_phase(update, f"更新模型 · {self._round_label(event)} · {mode}")
            case "rloo_round_committed":
                self._end_phase(update)
                self._end_phase(rollout)
                assert self._overall is not None
                progress.update(self._overall, completed=cast(int, event["round"]))
                self._round_result(event)
            case "rloo_evaluation_started":
                label = f"评估 · {self._round_label(event)}"
                if (character := event.get("character")) is not None:
                    opening = _opening(cast(str, character), event.get("target_ascension"), short=True)
                    label = f"评估 {opening} · {event['round']}/{self._rounds}"
                self._start_phase(evaluation, label, total=cast(int, event["attempts"]))
            case "rloo_evaluation" | "rloo_evaluation_restored":
                self._end_phase(evaluation)
                if round_index != self._evaluation_round:
                    self._evaluation_round = round_index
                    self._evaluations.clear()
                    self._promotions.clear()
                evaluation_character = cast(str | None, event.get("character"))
                ascension = event.get("ascension")
                if ascension is None:
                    ascension = event.get("target_ascension")
                self._evaluations[evaluation_character] = _Outcome.from_metrics(
                    event, _opening(evaluation_character, ascension, short=True), valid_key="verified_terminal_runs",
                    total_key="attempts",
                )
            case "rloo_curriculum_promoted":
                promoted = cast(str, event["character"])
                self._promotions[promoted] = _line(
                    f"晋级 · {_opening(promoted, event['ascension'])}", "bold green",
                )
            case "rloo_stopping":
                self._clear_phases()
                self._status = _line("正在停止 · 等待清理", "yellow")
            case _:
                return
        live.update(self._dashboard(), refresh=True)
