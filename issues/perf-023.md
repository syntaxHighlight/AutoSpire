---
id: perf-023
title: 本机执行配置调优、前后配对性能验收与文档同步
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - perf-019
  - perf-020
  - perf-021
  - perf-022
parent: null
---

已发布 · 已授权实施 · 2026-12-06

在完成 `perf-019` 至 `perf-022` 后，于 Apple M4 Pro（24 GiB）上验证全套优化的配对性能与内存水位，评估并调整 [rloo-all-characters.yaml](../configs/training/rloo-all-characters.yaml) 中不影响 `experiment_id` 的执行期参数（如 `rolloutBatchSize`、`rolloutBatchWaitMilliseconds`、`onlineMaximumInFlight`、`mlxCacheLimitMiB`、`trainingMemoryBudgetMiB`），确保在不令 macOS 内存逼近上限产生卡顿的前提下最大化吞吐，并沉淀实验结论。[规格 A5](../specs/local-training-performance-20261206.md#5-测试与验收)

- [x] 全量 `tests/autospire` 与 `tests/kernels` 全部通过（851 passed, 30 skipped）；实机 32 局 `--debug-validation` 行为审计通过（最大 logP 误差 `0.002799`）。
- [x] 完成优化前后同第 267 轮检查点的配对实测：64 局在线配置对比 `24/8/16/2ms`（299.8 决策/s、RSS 5.65 GiB、MLX 5.19 GiB）→ `24/12/24/4ms`（318.5 决策/s、RSS 6.31 GiB、MLX 5.21 GiB）→ `28/16/28/4ms`（**320.8 决策/s**、单轮最高 341.2 决策/s、RSS 6.39 GiB、MLX 5.26 GiB），24 GiB 主机预留约 10 GiB 安全余量，无卡顿压力。
- [x] 已将 [rloo-all-characters.yaml](../configs/training/rloo-all-characters.yaml) 更新为 `28/16/28/4ms` 并核实 `experiment_id`（`1c10c406…`）与第 267 轮检查点完全一致；实测结论已同步至 [本地实验历史结论](../reports/local-experiment-conclusions-20261201.md#12-月-6-日-apple-silicon-批规划并发评估与构图优化)，全部工单与规格已关闭。

2026-12-06 完成。
