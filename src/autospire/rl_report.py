"""Small, read-only explanations of saved PPO experiment diagnostics."""

import json
import math
import statistics
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _fmt(value: Any, digits: int = 3) -> str:
    number = _number(value)
    return f"{number:.{digits}f}" if number is not None else "未记录"


def _round(path: Path) -> int:
    try:
        return int(path.stem.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _evaluations(output: Path) -> list[tuple[int, dict[str, Any]]]:
    return sorted((_round(path), data) for path in output.glob("evaluation-*.json")
                  if (data := _mapping(_read(path))) and _round(path) >= 0)


def _wins(evaluation: dict[str, Any]) -> str:
    episodes = _rows(evaluation.get("episodes"))
    if not episodes:
        return "未记录"
    wins = sum(row.get("victory") is True for row in episodes)
    return f"{wins}/{len(episodes)}"


def _effect(output: Path, evaluations: list[tuple[int, dict[str, Any]]]) -> tuple[str, int]:
    by_round = dict(evaluations)
    for path in sorted(output.glob("comparison-*.json"), key=_round, reverse=True):
        comparison = _mapping(_read(path))
        round_number = _round(path)
        candidate = by_round.get(round_number, {})
        if not comparison or (candidate and candidate.get("complete") is not True):
            continue
        floors = _mapping(_mapping(comparison.get("macro")).get("floors"))
        interval = floors.get("interval")
        bounds = (f"[{_fmt(interval[0], 2)}, {_fmt(interval[1], 2)}]"
                  if isinstance(interval, list) and len(interval) == 2 else "未记录")
        characters = _mapping(comparison.get("characters"))
        samples = "、".join(f"{name} {_fmt(_mapping(row).get('games'), 0)}"
                           for name, row in characters.items()) or "未记录"
        verdicts = {
            "improved": "检测到提升", "character_regression": "检测到角色退步",
            "insufficient_evidence": "样本不足，不能确认提升",
            "no_demonstrated_improvement": "尚未证明提升",
            "incomplete_episodes": "存在预算截断局，不能确认提升",
        }
        verdict = verdicts.get(str(comparison.get("verdict")), "判定未记录")
        baseline = _mapping(_read(output / "baseline.json"))
        truncated = _mapping(comparison.get("truncated_games"))
        text = (f"效果：最近完整比较为第 {round_number} 轮\n- 平均推进楼层 "
                f"{_fmt(floors.get('baseline'), 2)} → {_fmt(floors.get('candidate'), 2)}，"
                f"差值 {_fmt(floors.get('delta'), 2)}，配对区间 {bounds}。"
                f"\n- 通关：初始 {_wins(baseline)}，当前 {_wins(candidate)}。"
                f"预算截断：初始 {_fmt(truncated.get('baseline'), 0)}，"
                f"当前 {_fmt(truncated.get('candidate'), 0)} 局。"
                f"\n- 每角色样本：{samples}；判定最低要求 "
                f"{_fmt(comparison.get('minimum_games'), 0)} 局/角色。{verdict}。")
        if isinstance(interval, list) and len(interval) == 2:
            low, high = _number(interval[0]), _number(interval[1])
            if low is not None and high is not None and low <= 0 <= high:
                text += " 楼层差区间包含零。"
        return text, round_number
    return "效果：尚无完整配对比较；部分评估结果不能用于判断相对初始策略的提升。", -1


def _smith_tail(game: dict[str, Any]) -> tuple[int, int, str] | None:
    """Recognize only a verified rest-site SMITH entry followed by empty cancellation."""
    response = _mapping(game.get("last_response"))
    autospire = _mapping(response.get("autospire"))
    state = _mapping(autospire.get("state")) or response
    if state.get("decision") != "rest_site":
        return None
    refs = {choice.get("ref") for choice in _rows(autospire.get("choices"))
            if choice.get("kind") == "SMITH" and choice.get("action") == "choose_option"
            and choice.get("context") == "rest_site" and isinstance(choice.get("ref"), str)}
    actions = game.get("actions")
    if not isinstance(actions, list):
        return None
    count = 0
    for index in range(len(actions) - 2, -1, -2):
        entry, cancel = actions[index:index + 2]
        if (not isinstance(entry, list) or len(entry) != 2 or entry[0] != "choose_option"
                or entry[1] not in refs or cancel != ["select_cards", "finish"]):
            break
        count += 2
    if count < 4:
        return None
    context = _mapping(state.get("context"))
    position = f"第 {_fmt(context.get('act'), 0)} 幕/第 {_fmt(context.get('floor'), 0)} 层"
    return count, len(actions), position


def _counters(rows: list[dict[str, Any]]) -> str:
    # Completed episode rows come first; a lane may still contain that same game.
    unique = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        character, seed = row.get("character"), row.get("seed")
        if isinstance(character, str) and character and isinstance(seed, str) and seed:
            game_key = (character, seed)
            if game_key in seen:
                continue
            seen.add(game_key)
        unique.append(row)
    rows = unique
    parts = []
    for key, name in (("smith_cancellations", "升级取消"),
                      ("smith_reentry_blocks", "再次进入升级被屏蔽")):
        numbers = [_number(row.get(key)) for row in rows]
        known = [value for value in numbers if value is not None]
        if known:
            parts.append(f"{name} {sum(known):.0f} 次"
                         + (f"（{len(known)}/{len(rows)} 局有记录）" if len(known) < len(rows) else ""))
        else:
            parts.append(f"{name}次数未记录")
    return "；".join(parts)


def _stuck(evaluations: list[tuple[int, dict[str, Any]]], comparison_round: int) -> str:
    if not evaluations:
        return "卡住：尚无候选评估记录；升级取消与再次进入被屏蔽次数未记录。"
    round_number, evaluation = evaluations[-1]
    episodes = _rows(evaluation.get("episodes"))
    total = len(evaluation.get("jobs", [])) if isinstance(evaluation.get("jobs"), list) else None
    complete = evaluation.get("complete") is True
    text = (f"卡住：第 {round_number} 轮评估{'已完成' if complete else '未完成'}，"
            f"已结束 {len(episodes)}/{total if total is not None else '未知'} 局；"
            f"其中预算截断 {sum(row.get('truncated') is True for row in episodes)} 局"
            "（非正常死亡）。")
    if not complete and round_number > comparison_round:
        text += "\n- 这批部分结果不与上面的完整比较混用。"
    games = [game for error in _rows(evaluation.get("errors"))
             for game in _rows(error.get("games"))]
    loops = [(game, tail) for game in games if (tail := _smith_tail(game)) is not None]
    if loops:
        consumed = sum(tail[0] for _, tail in loops)
        actions = sum(tail[1] for _, tail in loops)
        text += (f"\n- 已确认 {len(loops)} 局尾部“升级—空选择取消”重复："
                 f"{consumed}/{actions} 个动作（{consumed / actions:.1%}，"
                 "分母仅为这些故障局）。")
        for game, (count, _, position) in loops[:8]:
            text += (f"\n  {game.get('character', '未知角色')} / {game.get('seed', '未知种子')}，"
                     f"{position}：{count // 2} 次进入后取消、{count} 个动作。")
        if len(loops) > 8:
            text += f" 另有 {len(loops) - 8} 局未逐一列出。"
    else:
        text += "\n- 已确认的尾部升级取消循环未记录；没有完整状态轨迹时不能推断其他循环。"
    text += "\n- " + _counters(episodes + games) + "。"
    return text


def _range(values: list[float]) -> str:
    return f"{min(values):.4f}–{max(values):.4f}" if values else "未记录"


def _updates(history: list[dict[str, Any]], config: dict[str, Any]) -> str:
    recent = history[-10:]
    if not recent:
        return "更新：尚无已完成训练轮次的诊断数据。"
    ppo = _mapping(config.get("ppo"))
    epochs, minibatch = _number(ppo.get("epochs")), _number(ppo.get("minibatch_size"))
    target = _number(ppo.get("target_kl"))
    early = [_number(row.get("kl_early_stop")) for row in recent]
    known_early = [value for value in early if value is not None]
    stops = sum(value > 0 for value in known_early)
    text = (f"更新：最近 {len(recent)} 轮；KL 提前停止 "
            + (f"{stops}/{len(known_early)} 轮（{stops / len(known_early):.0%}）"
               if known_early else "未记录") + "。")
    actual = planned = paired = 0
    for index in range(max(0, len(history) - 10), len(history)):
        row = history[index]
        actions = _number(row.get("actions"))
        previous = _number(history[index - 1].get("actions")) if index else 0.0
        updates = _number(row.get("minibatch_updates"))
        if (actions is not None and previous is not None and actions > previous
                and updates is not None and epochs is not None and epochs > 0
                and minibatch is not None and minibatch > 0):
            actual += int(updates)
            planned += int(epochs) * math.ceil((actions - previous) / minibatch)
            paired += 1
    text += (f"\n- 实际/计划 minibatch 更新 {actual}/{planned}（{actual / planned:.1%}，"
             f"覆盖 {paired} 轮；计划=epochs×ceil(本轮动作数/minibatch_size)）。"
             if planned else "\n- 实际/计划更新比例未记录，缺少配置或本轮动作增量。")
    stopping = [value for row in recent if (value := _number(row.get("stopping_kl")))
                is not None and (_number(row.get("kl_early_stop")) or 0) > 0]
    accepted = [value for row in recent if (value := _number(row.get("approximate_kl")))
                is not None and row.get("minibatch_updates") != 0]
    text += (f"\n- 触发停止的 minibatch KL 范围 {_range(stopping)}；"
             f"停止门槛 1.5×target_kl={_fmt(1.5 * target if target is not None else None, 4)}。"
             f"\n- 已接受更新的平均 approximate KL 范围 {_range(accepted)}；"
             "它不包含触发停止而被拒绝的 minibatch。")
    explained = [value for row in recent if row.get("explained_variance_defined") != 0
                 and (value := _number(row.get("explained_variance"))) is not None]
    undefined = sum(row.get("explained_variance_defined") == 0 for row in recent)
    text += (f"\n- 更新前价值解释率均值 "
             f"{_fmt(statistics.mean(explained) if explained else None)}"
             f"（{len(explained)} 轮有定义，{undefined} 轮明确不可定义）。")
    ratios = []
    zero = 0
    for row in recent:
        rmse, std = _number(row.get("value_error_rmse")), _number(row.get("returns_std"))
        # Match PPO's definition: return variance must exceed 1e-12.
        if std is not None and 0 <= std <= 1e-6:
            zero += 1
        elif rmse is not None and std is not None and std > 0:
            ratios.append(rmse / std)
    text += (f"\n- 价值误差 RMSE/回报标准差均值 "
             f"{_fmt(statistics.mean(ratios) if ratios else None)}"
             f"（{len(ratios)} 轮有记录"
             + (f"；{zero} 轮回报标准差为零或近零，比例不可定义" if zero else "") + "）。")
    return text


def report(output: Path) -> str:
    """Read saved JSON only; never load a model, connect to an engine or modify a run."""
    history = _rows(_read(output / "metrics.json"))
    latest = history[-1] if history else {}
    config = _mapping(_read(output / "resolved-config.json"))
    if not config:
        config = _mapping(_mapping(_read(output / "manifest.json")).get("signature"))
    progress = (f"进度：{output}；已完成 {_fmt(latest.get('round'), 0)} 轮，"
                f"{_fmt(latest.get('actions'), 0)} 个完整游戏动作，"
                f"{_fmt(latest.get('episodes'), 0)} 局训练游戏。")
    evaluations = _evaluations(output)
    effect, comparison_round = _effect(output, evaluations)
    updates = _updates(history, config)
    updates += "\n- 历史未记录完整奖励跳过率，不能据此判断强制拿牌是否有益。"
    return "\n\n".join((progress, effect, _stuck(evaluations, comparison_round), updates))
