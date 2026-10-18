"""Bounded, observational training progress shared by the terminal and saved status."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autospire.monitoring.terminal import TrainingUI


class TrainingProgress:
    def __init__(self, output: Path, ui: TrainingUI | None = None) -> None:
        self.path = output / "progress.json"
        self.ui = ui
        self.started = time.monotonic()
        self.last_write = float("-inf")
        self.values: dict[str, Any] = {"stage": "training", "status": "running"}
        self.details: dict[str, object] = {}

    def stage(self, label: str, *, total: int | None = None, **values: Any) -> None:
        self.values.update(phase=label, completed=0, total=total, **values)
        # Live lane positions are meaningful only within the phase that produced them.
        self.values.pop("sessions", None)
        self.values.pop("phase_completed_games", None)
        self.details["当前游戏"] = "—"
        if self.ui:
            self.ui.stage(label, total=total)
            self.ui.summary(self.details)
        self.save(force=True)

    def record(self, *, force: bool = False, **values: Any) -> None:
        self.values.update(values)
        self.save(force=force)

    def summary(self, values: dict[str, object]) -> None:
        self.details.update(values)
        if self.ui:
            self.ui.summary(self.details)

    def log(self, message: str) -> None:
        if self.ui:
            self.ui.log(message)

    def sampling(self, snapshot: dict[str, Any]) -> None:
        self._advance(snapshot, snapshot["actions"])

    def evaluation(self, snapshot: dict[str, Any]) -> None:
        self._advance(snapshot, snapshot["completed_games"])

    def _advance(self, snapshot: dict[str, Any], completed: int) -> None:
        # Do not retain episode histories in a live snapshot; durable reports own those.
        sessions = snapshot["sessions"]
        self.values.update(completed=completed, sessions=sessions,
                           phase_completed_games=snapshot["completed_games"])
        if self.ui:
            self.ui.update(completed=completed)
            lanes = [f"{row['character']} 幕{row['act']}/层{row['floor']}"
                     f" · {row['actions']}动作" for row in sessions if row["active"]]
            if len(lanes) > 8:
                lanes = lanes[:8] + [f"另有 {len(lanes) - 8} 个引擎"]
            self.summary({"当前游戏": "；".join(lanes) or "暂无活动游戏"})
        self.save()

    def finish(self, status: str, **values: Any) -> None:
        self.values.update(status=status, **values)
        if self.ui:
            label = {"budget_complete": "训练完成", "stopped": "已保存并停止",
                     "interrupted": "已中断", "failed": "训练失败"}.get(status, status)
            self.ui.stage(label)
            self.summary({"当前游戏": "—"})
        self.save(force=True)

    def save(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_write < 1:
            return
        self.values.update(updated_at=datetime.now(timezone.utc).isoformat(),
                           elapsed_seconds=now - self.started)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.values, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(self.path)
        self.last_write = now
