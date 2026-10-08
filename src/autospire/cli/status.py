"""Read-only training summaries, without loading Torch, models, or game engines."""

import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from autospire.training.rl.report import report as rl_report


def resolve_output(stage: str, config: Path | None, output: Path | None) -> Path:
    if output is not None:
        return output
    path = config or Path("configs/rl/local.yaml" if stage == "ppo" else "configs/train/muon.yaml")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("配置必须是 mapping")
    if stage == "ppo":
        value = raw.get("output", ".local/rl/first")
    else:
        target = raw.get("output", {})
        data = raw.get("data", {})
        if not isinstance(target, dict) or not isinstance(data, dict):
            raise ValueError("output 和 data 配置必须是 mapping")
        value = target.get("directory") or data.get("dataset")
    if not isinstance(value, str) or not value:
        raise ValueError("配置没有实验输出目录，请指定 --output")
    return Path(value)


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


def report(stage: str, output: Path) -> str:
    if stage == "ppo":
        progress = _read(output / "progress.json")
        live = ""
        if progress:
            live = (f"最近状态快照（不代表进程仍存活）：{progress.get('updated_at', '未知')}\n"
                    f"阶段：{progress.get('phase', '未知')}；状态：{progress.get('status', '未知')}；"
                    f"进度：{progress.get('completed', 0)}/{progress.get('total') or '未知'}\n"
                    f"最近完整检查点：第 {progress.get('checkpoint_round', '未知')} 轮\n\n")
        return live + rl_report(output)
    metrics = _read(output / "bootstrap-metrics.json")
    epochs = metrics.get("epochs", [])
    latest = epochs[-1] if isinstance(epochs, list) and epochs else {}
    validation = latest.get("validation", metrics.get("initial_validation", {}))
    checkpoints = sorted((output / "checkpoints").glob("step-*-epoch-*.pt"))
    checkpoint = str(checkpoints[-1]) if checkpoints else "未记录"
    return (f"模仿训练：{output}\n"
            f"已记录完成 epoch：{latest.get('epoch', '暂无结果')}\n"
            f"训练损失：{_metric(latest.get('train_token_ce'))}\n"
            f"验证损失：{_metric(validation.get('token_ce'))}\n"
            f"完整游戏动作准确率：{_metric(validation.get('exact_action_accuracy'), percent=True)}\n"
            f"最近完整检查点：{checkpoint}\n"
            "这里只读取已保存结果，不据此判断进程是否仍在运行。")
