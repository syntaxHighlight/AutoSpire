"""Compare V5 architecture runs on identical openings and fixed inputs."""

from collections.abc import Mapping
from pathlib import Path
from statistics import fmean

from autospire.bench.online import Row, _gpu_window, _read
from autospire.config import flag, integer, real, string
from autospire.json_types import json_object, write_json

_STAGES = ("actor", "critic", "learner")
_RATES = ("committed_policy_decisions_per_second", "capture_decisions_per_second", "update_decisions_per_second")


def _architecture(model: Row) -> str:
    shape = f"L{len(string(model, 'sceneLayers'))} D{integer(model, 'width')} H{integer(model, 'heads')}"
    return shape + (" MoE" if model.get("characterExperts") or model.get("sceneExperts") else " Dense")


def _micro(root: Path) -> Row:
    data = _read(root / "micro.json")
    batches = []
    for row in data["batches"]:
        width = integer(row, "batch")
        batch: Row = {"batch": width}
        for stage in _STAGES:
            ms = real(row, f"{stage}_ms")
            if ms == 0:
                raise ValueError(f"{stage}_ms must be positive")
            batch[f"{stage}_ms"] = ms
            batch[f"{stage}_decisions_per_second"] = 1000 * width / ms
        batches.append(batch)
    widths = {b["batch"] for b in batches}
    if not widths or len(widths) != len(batches):
        raise ValueError("缺少批宽或批宽重复")
    model = json_object(data["model"], "micro.model")
    return {
        "architecture": _architecture(model),
        "parameter_count": integer(data, "parameter_count"), "active_parameter_count": integer(data, "active_parameter_count"),
        "input_sha256": string(data, "input_sha256"), "batches": sorted(batches, key=lambda b: b["batch"]),
        "model": model,
        "timing": {key: data[key] for key in ("device", "seed", "warmup", "repeats", "timer")},
    }


def _online(root: Path) -> Row:
    bench = _read(root / "benchmark.json")
    setup = _read(root / "setup.json")
    gpu = _read(root / "gpu-summary.json")
    window = _gpu_window(bench, gpu)
    config = json_object(bench["configuration"], "configuration")
    warmup = integer(bench, "warmup_rounds", minimum=0)
    measured = integer(bench, "measured_rounds")
    drain = integer(bench, "drain_rounds", minimum=0)
    start = integer(config, "completed_rounds", minimum=0)
    if warmup + measured + drain != len(bench["rounds"]) or integer(config, "rounds") != start + len(bench["rounds"]):
        raise ValueError("测量窗口与轮数不符")
    rows = bench["rounds"][warmup:warmup + measured]
    steps = integer(config, "ppo_epochs") * integer(config, "update_minibatches")
    issues = []
    if any(flag(row, "kl_early_stop", None) for row in rows):
        issues.append("KL 提前停止")
    for key in ("optimizer_steps_performed", "actor_steps_performed"):
        if any(integer(row, key, minimum=0) != steps for row in rows):
            issues.append(f"{key} 每轮应为 {steps}")
    cpu = [real(row, "cpu_utilization") for row in rows if row.get("cpu_utilization") is not None]
    actor = bench["actor"]
    count = integer(actor, "batches", minimum=0)
    replays = integer(actor, "graph_replays", minimum=0)
    if real(bench, _RATES[0]) == 0:
        issues.append("未提交策略决策")
    model = json_object(setup["model"], "setup.model")
    telemetry = {"window": json_object(window, "GPU window")}
    for key in ("updates", "collection"):
        if key in gpu:
            telemetry[key] = json_object(gpu[key], key)
    return {
        "issues": issues,
        "architecture": _architecture(model),
        "opening_sha256": string(bench, "opening_sha256"),
        "window": gpu["measurement"], "completed_rounds": start,
        "groups_per_round": integer(config, "groups_per_round"), "group_size": integer(config, "group_size", minimum=2),
        "steps_per_round": steps, "training": setup["training"], "environment": json_object(setup["environment"], "environment"),
        "model": setup["model"], "parameter_count": integer(config, "parameter_count"),
        "active_parameter_count": integer(config, "active_parameter_count"),
        **{key: real(bench, key) for key in (*_RATES, "commit_interval_seconds", "capture_seconds", "update_seconds")},
        "qualification_seconds": sum(real(row, "qualification_seconds") for row in rows),
        "round_peak_active_bytes": integer(bench["memory"], "round_peak_active_bytes", minimum=0),
        "process_peak_rss_bytes": integer(bench, "process_peak_rss_bytes", minimum=0),
        "cpu_utilization": fmean(cpu) if cpu else None,
        "gpu": telemetry,
        "graph_replays": replays, "graph_replay_fraction": replays / count if count else None,
        "graph_fill_fraction": real(actor, "graph_fill_fraction") if actor["graph_fill_fraction"] is not None else None,
        "resident_eager_batches": integer(actor, "resident_eager_batches", minimum=0),
        "mean_batch_width": real(actor, "mean_batch_width"),
    }


def _case(path: Path, micro_only: bool, *, failed_stage: str | None = None) -> Row:
    issues: list[str] = []
    profiles = [f"{path.name}/profile/{tool}" for tool in ("torch", "nsys", "ncu") if (path / "profile" / tool).is_dir()]
    result: Row = {"issues": issues, "profiles": profiles}
    for part, reader in (("online", _online), ("micro", _micro)):
        if micro_only and part == "online":
            continue
        try:
            result[part] = reader(path / part)
        except FileNotFoundError as error:
            if failed_stage == part:
                issues.append(f"{part} 失败")
            else:
                issues.append(f"缺少 {part}/{Path(error.filename).name}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append(f"{part} 不完整 ({error})")
    if issues:
        result["status"] = "incomplete"
    elif micro_only:
        result["status"] = "micro_only"
    else:
        issues.extend(result["online"].pop("issues"))
        if result["micro"]["model"] != result["online"]["model"]:
            issues.append("在线与固定输入的模型不一致")
        result["status"] = "incomparable" if issues else "ok"
    return result


def _compare(result: Row, base: Row) -> None:
    micro = result["micro"]
    issues = result["issues"]
    if "online" in result:
        for key in ("opening_sha256", "window", "completed_rounds", "groups_per_round", "group_size",
                    "steps_per_round", "training", "environment"):
            if result["online"][key] != base["online"][key]:
                issues.append(f"{key} 不一致")
    for key in ("input_sha256", "timing"):
        if micro[key] != base["micro"][key]:
            issues.append(f"{key} 不一致")
    batches, reference = micro["batches"], base["micro"]["batches"]
    if [b["batch"] for b in batches] != [b["batch"] for b in reference]:
        issues.append("批宽不一致")
    if issues:
        result["status"] = "incomparable"
        return
    result["vs_a"] = {
        "batches": [
            {"batch": row["batch"], **{f"{stage}_decisions_per_second": ref[f"{stage}_ms"] / row[f"{stage}_ms"] for stage in _STAGES}}
            for row, ref in zip(batches, reference, strict=True)
        ],
    }
    if "online" in result:
        for key in _RATES:
            rate = base["online"][key]
            result["vs_a"][key] = result["online"][key] / rate if rate else None


def _summary(
    root: Path, cases: list[str], *, micro_only: bool | None = None, failed: Mapping[str, str] | None = None,
) -> Row:
    failed_map = failed or {}
    if micro_only is None:
        has_online_attempt = any(
            (root / name / "online").exists()
            or failed_map.get(name) == "online"
            or any((root / name).glob(".online-*"))
            or any((root / name).glob(".incomplete-online-*"))
            for name in cases
        )
        micro_only = not has_online_attempt
    results = {name: _case(root / name, micro_only, failed_stage=failed_map.get(name)) for name in sorted(cases)}
    base = results.get("A")
    profiles = []
    for row in results.values():
        if row["status"] not in ("ok", "micro_only"):
            continue
        if base is None or base["status"] != row["status"]:
            row["issues"].append("缺少可用的 A 基准")
            row["status"] = "incomparable"
        else:
            _compare(row, base)
    if base is not None and base["status"] == "ok":
        profiles.append("A")
        matched = [name for name, row in results.items() if name != "A" and row["status"] == "ok"]
        if matched:
            profiles.append(max(matched, key=lambda name: results[name]["online"][_RATES[0]]))
    return {"cases": results, "profile_cases": profiles}


def select_profiles(root: Path, cases: list[str]) -> list[str]:
    return _summary(root, cases)["profile_cases"]


def _fmt(value: float | None, spec: str = ".1f", suffix: str = "") -> str:
    return f"{value:{spec}}{suffix}" if value is not None else "—"


def _online_tables(results: Row) -> list[str]:
    lines: list[str] = []
    lines.extend([
        "", "## 在线训练", "",
        "端到端和更新均用已提交策略决策数，分别除以提交间隔总和与更新总耗时。采样用实质决策数除以采样总耗时，含资格校验。"
        "同开局下轨迹可不同。测量轮出现 KL 提前停止、更新步数不足或输入和配置不匹配时不计算倍率。",
        "",
        "| 架构 | 端到端 决策/s | 相对 A | 采样 决策/s | 相对 A | 更新 决策/s | 相对 A | 提交间隔 s | 采样 s | 其中校验 s | 更新 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in results.items():
        if "online" in row:
            o = row["online"]
            ratios = row.get("vs_a", {})
            rates = " | ".join(f"{o[k]:.1f} | {_fmt(ratios.get(k), '.2f', '×')}" for k in _RATES)
            lines.append(f"| {name} | {rates} | {o['commit_interval_seconds']:.2f} | {o['capture_seconds']:.2f} "
                         f"| {o['qualification_seconds']:.2f} | {o['update_seconds']:.2f} |")
    lines.extend([
        "", "## 设备与 Actor 静态图", "",
        "显存峰值取测量轮 CUDA 分配峰值，RSS 为进程全程峰值。GPU 为窗口采样均值，CPU 为按配额归一的进程利用率逐轮均值。"
        "图覆盖率按回放批数占比，填充率按回放桶有效行数占容量计算。",
        "",
        "| 架构 | 峰值显存 GiB | 平均显存 MiB | RSS GiB | GPU 整体 | GPU 采样 | GPU 更新 | CPU | 平均批宽 | 回放批 | 回退批 | 覆盖率 | 填充率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in results.items():
        if "online" in row:
            o = row["online"]
            gpu = o["gpu"]
            util = " | ".join(_fmt(gpu.get(k, {}).get("utilization.gpu"), ".1f", "%") for k in ("window", "collection", "updates"))
            lines.append(f"| {name} | {o['round_peak_active_bytes'] / 2**30:.2f} | {_fmt(gpu['window'].get('memory.used'))} "
                         f"| {o['process_peak_rss_bytes'] / 2**30:.2f} | {util} | {_fmt(o['cpu_utilization'], '.1f', '%')} "
                         f"| {o['mean_batch_width']:.1f} | {o['graph_replays']} | {o['resident_eager_batches']} "
                         f"| {_fmt(o['graph_replay_fraction'], '.1%')} | {_fmt(o['graph_fill_fraction'], '.1%')} |")
    return lines


def _markdown(summary: Row) -> str:
    results = summary["cases"]
    selected = "、".join(summary["profile_cases"])
    recommendation = f"建议剖析 {selected}。" if selected else "暂无可用于选择剖析对象的在线对照。"
    lines = [
        "# V5 架构对照",
        "",
        recommendation + "倍率为同项决策吞吐除以 A，越高越快。表中的横线表示缺测或不可比。",
        "",
        "| 架构 | 层数 / 宽度 / 头数 | 总参数 | 单路激活参数 | 对照状态 | 剖析目录 |",
        "|---|---|---:|---:|---|---|",
    ]
    for name, row in results.items():
        online = row.get("online", row.get("micro", {}))
        status = {"ok": "可比", "micro_only": "仅固定输入", "incomplete": "不完整", "incomparable": "不可比"}[row["status"]]
        if row["issues"]:
            status += " · " + "，".join(row["issues"])
        profiles = " ".join(f"[{Path(p).name}]({p}/)" for p in row["profiles"]) or "—"
        lines.append(f"| {name} | {online.get('architecture', '—')} | {_fmt(online.get('parameter_count'), ',d')} "
                     f"| {_fmt(online.get('active_parameter_count'), ',d')} | {status} | {profiles} |")
    base = results.get("A", {})
    if "online" in base:
        a = base["online"]
        w = a["window"]
        lines.extend(["", f"A 使用 {a['environment'].get('accelerator', '—')}，每轮 {a['groups_per_round']} 组 × "
                      f"{a['group_size']} 局，每轮 {a['steps_per_round']} 步。预热 {w['warmup_rounds']} 轮，"
                      f"测量 {w['measured_rounds']} 轮，排空 {w['drain_rounds']} 轮。开局 `{a['opening_sha256']}`。"])
    if any("online" in row for row in results.values()):
        lines.extend(_online_tables(results))
    lines.extend(["", "## 固定输入", ""])
    if "micro" in base:
        m = base["micro"]
        t = m["timing"]
        lines.extend([f"A 输入 `{m['input_sha256']}`，{t['device']} ({t['timer']}) 预热 {t['warmup']} 次，测量 {t['repeats']} 次。", ""])
    lines.extend([
        "各阶段取预热后单批毫秒中位数，决策/s 为批宽除以单批秒数。Actor 为 eager 前向至动作对数概率，"
        "Critic 复用冻结 Actor 输出估值，Learner 为联合前向及合成 NLL 和 BCE 反向。均排除模拟、预打包、抽样与优化器更新。",
        "",
        "| 架构 | 批宽 | 阶段 | 毫秒 | 决策/s | 相对 A |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for name, row in results.items():
        for i, batch in enumerate(row.get("micro", {}).get("batches", [])):
            ratios = row["vs_a"]["batches"][i] if "vs_a" in row else {}
            for stage in _STAGES:
                key = f"{stage}_decisions_per_second"
                lines.append(f"| {name} | {batch['batch']} | {stage.title()} | {batch[stage + '_ms']:.3f} "
                             f"| {batch[key]:.1f} | {_fmt(ratios.get(key), '.2f', '×')} |")
    return "\n".join(lines) + "\n"


def write_report(
    root: Path, cases: list[str], *, micro_only: bool | None = None, failed: Mapping[str, str] | None = None,
) -> None:
    summary = _summary(root, cases, micro_only=micro_only, failed=failed)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "summary.json", summary, overwrite=True)
    (root / "summary.md").write_text(_markdown(summary), encoding="utf-8")
