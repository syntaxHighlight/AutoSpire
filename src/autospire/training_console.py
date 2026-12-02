"""Render RLOO training events for an interactive stderr terminal."""

import sys
from types import TracebackType
from typing import Self, cast

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskID, TextColumn

from autospire.json_types import JSONObject, JSONValue, json_object


def _metric(value: JSONValue, spec: str = ".3f") -> str:
    # The training emitter supplies numeric values, or None when a metric is unavailable.
    return "n/a" if value is None else format(cast(int | float, value), spec)


class TrainingConsole:
    def __init__(self) -> None:
        self._progress = (
            Progress(
                TextColumn("{task.description}", markup=False),
                BarColumn(bar_width=None),
                console=Console(file=sys.stderr),
                transient=True,
                refresh_per_second=4,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            if sys.stderr.isatty() else None
        )
        self._task: TaskID | None = None
        self._rounds = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._progress is not None:
            self._progress.stop()

    def _show(self, progress: Progress, description: str, *, total: int | None = None) -> None:
        if self._task is not None:
            progress.remove_task(self._task)
        self._task = progress.add_task(description, total=total)
        progress.start()
        progress.refresh()

    def _round_label(self, event: JSONObject) -> str:
        return f"Round {event['round']}/{self._rounds}"

    def handle(self, event: JSONValue) -> None:
        progress = self._progress
        if progress is None or not isinstance(event, dict):
            return
        match event.get("type"):
            case "rloo_started":
                self._rounds = cast(int, event["rounds"])
                progress.console.print(
                    f"RLOO training · {event['completed_rounds']}/{self._rounds} rounds complete · "
                    f"{event['groups_per_round']} groups × {event['group_size']} runs · "
                    f"concurrency {event['rollout_concurrency']}\n"
                    f"Experiment {event['experiment_dir']}",
                    markup=False, highlight=False,
                )
            case "rloo_round_started":
                planned = cast(int, event["planned_runs"])
                self._show(progress, f"{self._round_label(event)} · Rollouts 0/{planned}", total=planned)
            case "rloo_rollout_progress":
                completed = cast(int, event["completed_runs"])
                planned = event["planned_runs"]
                assert self._task is not None
                progress.update(
                    self._task, completed=completed,
                    description=f"{self._round_label(event)} · Rollouts {completed}/{planned}",
                )
            case "rloo_update_started":
                self._show(
                    progress,
                    f"{self._round_label(event)} · Updating model · {event['valid_runs']} valid · "
                    f"mean progress {_metric(event['mean_progress'])}",
                )
            case "rloo_round_committed":
                progress.stop()
                summary = json_object(event["summary"], "Round summary")
                rate = summary.get("learning_rate")
                adamw_rate = summary.get("adamw_learning_rate")
                rates = f" · learning rate {_metric(rate, '.3g')}" if rate is not None else ""
                if adamw_rate is not None:
                    rates += f" · AdamW rate {_metric(adamw_rate, '.3g')}"
                progress.console.print(
                    f"{self._round_label(event)} · {summary['valid_runs']}/{summary['planned_runs']} valid · "
                    f"wins {summary['wins']} · mean progress {_metric(summary['mean_progress'])}\n"
                    f"  Within-group score SD {_metric(summary['mean_within_group_score_sd'])} · "
                    f"mean |advantage| {_metric(summary['mean_abs_advantage'])} · "
                    f"nonzero {_metric(summary['nonzero_advantage_fraction'], '.1%')}\n"
                    f"  Policy loss {_metric(summary['policy_loss'])} · "
                    f"difference loss {_metric(summary['difference_loss'])} · "
                    f"rollouts {_metric(summary['capture_seconds'], '.1f')}s · "
                    f"update {_metric(summary['update_seconds'], '.1f')}s{rates}",
                    markup=False, highlight=False,
                )
            case "rloo_evaluation_started":
                self._show(progress, f"{self._round_label(event)} · Evaluating · {event['attempts']} runs")
            case "rloo_evaluation":
                progress.stop()
                progress.console.print(
                    f"{self._round_label(event)} evaluation · "
                    f"{event['verified_terminal_runs']}/{event['attempts']} verified · wins {event['wins']} · "
                    f"mean progress {_metric(event['mean_remaining_progress'])}",
                    markup=False, highlight=False,
                )
