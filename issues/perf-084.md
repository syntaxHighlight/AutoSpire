---
id: perf-084
title: 第 2 轮 Learner 优化 L4 配对 A/B 验收与报告
status: done
priority: p0
labels: [perf, benchmark, verification]
depends_on: [perf-082, perf-083]
spec: specs/learner-kernels-and-cohort-packing-20261218.md
---

## 目标

在既有长持 L4 会话 `asp-l4-overnight`（**禁止停止或新建并行会话**）上完成 `8cdc9a50` 基线与第 2 轮改动的配对 A/B 验收，并输出结构化报告。

## 验收标准

- 10 轮交替 RLOO+GAE 混合基准：GAE 平均 `update_seconds <= 5.10s`，整体吞吐 `>= 1,640 dec/s`（目标 `>= 1,750 dec/s`）。
- `bench_learner` 梯度余弦 `>= 0.9995`；4 轮 `--debug-validation` max abs logP `<= 0.005`；`peak_vram_alloc <= 18.5 GiB`；`alloc_retries == 0`。
- 本地 `ruff check` / `ty check` / `pytest` 与 L4 CUDA `pytest` 全绿。
- 产出 `reports/learner-kernels-cohort-20261218.md` 与 `reports/learner-kernels-cohort-20261218.json`，并更新 `perf-082..084` 状态为 `done`。

## 验收证据

2026-12-18 在 `asp-l4-overnight` 完成隔离基线与候选版的 10 轮混合对照、两模式同样本 Learner 对照和各 4 轮调试。GAE 更新 6.366 → 4.986 秒，混合吞吐 1,474.4 → 1,675.1 dec/s。性能硬门槛通过，尚未达到 4.50 秒和 1,750 dec/s 的目标。数值、显存、重试和测试门槛全部通过。见[报告](../reports/learner-kernels-cohort-20261218.md)与[逐轮 JSON](../reports/learner-kernels-cohort-20261218.json)。
