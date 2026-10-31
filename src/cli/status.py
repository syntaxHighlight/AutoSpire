"""Read-only training summaries, without loading model runtimes or game engines."""

from pathlib import Path

from monitoring.tracking import read_json


def _metric(value: object, *, percent: bool = False, count: bool = False) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "暂无结果"
    return f"{value:.1%}" if percent else f"{value:.0f}" if count else f"{value:.4f}"


def report(output: Path) -> str:
    metrics = read_json(output / "bootstrap-metrics.json")
    status = read_json(output / "training-status.json")
    epochs = metrics.get("epochs", [])
    latest = epochs[-1] if isinstance(epochs, list) and epochs else {}
    if not isinstance(latest, dict):
        latest = {}
    native_checkpoint = output / 'checkpoints' / 'flow-iql-latest.safetensors'
    checkpoint_path = native_checkpoint if native_checkpoint.is_file() else output / 'checkpoints' / 'trace-latest.pt'
    checkpoint = str(checkpoint_path) if checkpoint_path.is_file() else "未记录"
    lines = [f"训练目录：{output}"]
    progress = read_json(output / 'flow-iql-progress.json')
    flow = read_json(output / 'flow-iql-report.json')
    if progress or flow:
        lines.extend([f"训练阶段：{progress.get('stage', 'complete' if flow else '未记录')}",
                      f"工作流状态：{progress.get('phase', 'complete' if flow else '未记录')}",
                      f"已提交更新：{progress.get('global_updates', flow.get('global_updates', 0))}"])
        latest_update = progress.get('latest_update')
        if not isinstance(latest_update, dict):
            updates = flow.get('updates')
            latest_update = updates[-1] if isinstance(updates, list) and updates else {}
        if isinstance(latest_update, dict):
            for key, label in (('flow_loss', 'Flow loss'), ('q_loss', 'Q loss'), ('v_loss', 'V loss'),
                               ('decisions', '决策数'), ('trace_positions', 'Trace 位置'),
                               ('trajectories', '轨迹数'), ('candidate_states', '候选状态数')):
                if key in latest_update:
                    lines.append(f"{label}：{_metric(latest_update[key])}")
        independent = read_json(output / 'checkpoint-games-evaluation.json')
        if not independent:
            independent = read_json(output / 'checkpoint-evaluation.json')
        game_evaluation = independent.get('games') if independent else None
        if not isinstance(game_evaluation, dict):
            game_evaluation = read_json(output / 'flow-iql-evaluation.json')
        if game_evaluation:
            epochs = [dict(epoch=game_evaluation.get('epoch'), autonomous_evaluation=game_evaluation)]
    if status:
        lines.extend([f"最后记录阶段：{status.get('stage', '未记录')}",
                      f"状态更新时间：{status.get('updated_at', '未记录')}",
                      f"阶段进度：{status.get('completed', '?')}/{status.get('total', '?')}"])
        metadata = status.get("metadata")
        if isinstance(metadata, dict):
            for key, label in (("experiment", "实验"), ("device", "设备"),
                               ("parameters", "参数量"), ("dashboard", "Trackio")):
                if key in metadata:
                    lines.append(f"{label}：{metadata[key]}")
        latest_metrics = status.get("metrics")
        if isinstance(latest_metrics, dict):
            lines.extend(f"{key}：{value}" for key, value in latest_metrics.items())
    if not (progress or flow):
        lines.append(
                f"已完成 epoch：{latest.get('epoch', '暂无结果')}\n"
                f"训练损失：{_metric(latest.get('loss'))}")
    # An evaluation cadence may leave the latest completed epoch without games.
    for row in reversed(epochs if isinstance(epochs, list) else []):
        if not isinstance(row, dict):
            continue
        evaluation = row.get("autonomous_evaluation")
        if not isinstance(evaluation, dict) or not isinstance(evaluation.get("metrics"), dict):
            continue
        lines.extend([
            f"真实游戏评估 epoch：{row.get('epoch', '未记录')}",
            f"评估轮次：{evaluation.get('round', '未记录')}",
            f"评估对应更新：{evaluation.get('global_step', '未记录')}",
            f"评估完成：{'是' if evaluation.get('complete') is True else '否'}",
        ])
        members = evaluation.get("evaluations")
        if not isinstance(members, list):
            members = [evaluation]
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("metrics"), dict):
                continue
            games = member["metrics"]
            if "ascension" in member:
                lines.append(f"评估难度：A{member['ascension']}")
            lines.extend([
                f"评估局数：{games.get('games', '暂无结果')}",
                f"角色等权胜率：{_metric(games.get('macro_win_rate'), percent=True)}",
                f"平均累计到达层数：{_metric(games.get('mean_floor_reached'))}",
                f"平均击败 Boss 数：{_metric(games.get('mean_bosses_defeated'))}",
                "胜 / 负 / 超时 / 引擎错误：" + " / ".join(
                    str(games.get(key, '暂无结果'))
                    for key in ('victory', 'death', 'timeout', 'engine_error')),
            ])
            lines.extend(["角色 | 局数 | 胜率 | 平均累计到达层数 | 平均击败 Boss 数",
                          "--- | --- | --- | --- | ---"])
            for key, value in games.items():
                if isinstance(key, str) and key.endswith('/win_rate'):
                    character = key.removesuffix('/win_rate')
                    lines.append(' | '.join((character.upper(),
                                             _metric(games.get(character + '/games'), count=True),
                                             _metric(value, percent=True),
                                             _metric(games.get(character + '/mean_floor_reached')),
                                             _metric(games.get(character + '/mean_bosses_defeated')))))
        break
    else:
        lines.append("真实游戏评估：暂无结果")
    lines.extend([f"最近完整检查点：{checkpoint}",
                  "这里只读取已保存结果，不据此判断进程是否仍在运行。"])
    return "\n".join(lines)
