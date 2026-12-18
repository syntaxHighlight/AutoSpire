---
id: perf-097
title: L4 端到端验收、收口判定、报告落盘与 GPU 强制释放
status: done
depends_on: [perf-094, perf-095, perf-096]
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 3 轮规格](../specs/v9-perf-round3-20261219.md) S4，在新申请的单台 Colab L4 上完成全套数值守卫、同口径性能验收、默认值收敛、报告落盘与 GPU 强制释放。

## 验收条件

1. Cargo 测试、`uv run ruff check .`、`uv run ty check`、`uv run pytest -q`、L4 CUDA 回归与 L4 `--debug-validation` 全绿（最大 logP 误差 `< 0.005`、0 Graph 回退 / 0 `resident_eager_batches`、0 OOM / 分配重试）。
2. 完成与第 2 轮同口径（`32×4`、`differenceWeight=1.0`、`seed=20261205`、无临时环境变量覆盖）的稳定窗口实机验收，相对第 2 轮（`1,846.60 dec/s` / GPU `65.07%`）取得清晰净提升（达标 `≥ 2,100 dec/s` & `≥ 70%` GPU，或确认进入 `< 5%` 边际平台期后果断收口）。
3. 落盘 `reports/v9-perf-round3-20261219.md` 与 `reports/v9-perf-round3-20261219.json`，更新 `perf-094..097` 与规格状态。
4. 退出前执行 `colab stop --all` 并通过 `colab sessions` 与 `colab usage` 双重核实 `0` 活动会话。

## 验证证据

1. Cargo 6 + 52 项、Ruff、ty 通过。本机 pytest 863 通过、166 跳过、59 未选中。L4 CUDA 578 项及慢测 5 项通过。`--debug-validation` 共 3 轮，最大 logP 误差 0.000351。调试与正式窗口的 Graph 回退、`resident_eager_batches`、OOM 和分配重试均为 0。
2. 最终默认值第 74–128 轮 1,883.20 dec/s、GPU 66.88%，较第 2 轮吞吐 +1.98%，GPU +1.80 个百分点。未达 2,100 dec/s 和 70%。按平台期规则收口，重复同机采集和冻结估值降幅的情景约 4.36%，独立的发射等待情景约 4.21%。
3. 已更新规格与四张工单。代码默认启用有效优化，12 逻辑 CPU 仍为 8 / 10 / 2，等待 4 ms。正式运行无临时调参。
4. 已执行 `colab stop --all`。`colab sessions` 和 `colab usage` 双核验活动会话与分配均为 0。

见 [L4 验收报告](../reports/v9-perf-round3-20261219.md) 和 [逐轮数据及对照](../reports/v9-perf-round3-20261219.json)。
