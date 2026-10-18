"""Read-only training summaries, without loading Torch, models, or game engines."""

import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _metric(value: Any, *, percent: bool = False) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "暂无结果"
    return f"{value:.1%}" if percent else f"{value:.4f}"


def report(output: Path) -> str:
    metrics = _read(output / "bootstrap-metrics.json")
    epochs = metrics.get("epochs", [])
    latest = epochs[-1] if isinstance(epochs, list) and epochs else {}
    if not isinstance(latest, dict):
        latest = {}
    validation = latest.get("validation", {})
    scenes = validation.get("by_scene", {})
    actions = sum(row.get("actions", 0) for row in scenes.values())
    correct = sum(row.get("correct", 0) for row in scenes.values())
    accuracy = correct / actions if actions else None
    checkpoint_path = output / "checkpoints" / "trace-latest.pt"
    checkpoint = str(checkpoint_path) if checkpoint_path.is_file() else "未记录"
    return (f"训练目录：{output}\n"
            f"已完成 epoch：{latest.get('epoch', '暂无结果')}\n"
            f"训练损失：{_metric(latest.get('loss'))}\n"
            f"验证损失：{_metric(validation.get('loss'))}\n"
            f"完整游戏动作准确率：{_metric(accuracy, percent=True)}\n"
            f"最近完整检查点：{checkpoint}\n"
            "这里只读取已保存结果，不据此判断进程是否仍在运行。")
