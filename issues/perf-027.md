---
id: perf-027
title: 本机执行配置调优、配对压测与验收记录
status: done
depends_on: [perf-024, perf-025, perf-026]
category: enhancement
---

# 本机执行配置调优、配对压测与验收记录

关联规格：[v8 本地训练采集与更新吞吐优化](../specs/local-v8-throughput-optimization-20261207.md)

## 背景与问题

在采集去阻塞（`perf-024`）、在线推理提速（`perf-025`）和 Learner 瘦身（`perf-026`）落地后，原执行配置（`rolloutBatchSize=16`、`rolloutBatchWaitMilliseconds=4`、`mlxCacheLimitMiB=2048`）可能不再最优——尤其是 `mlxCacheLimitMiB=2048` 低于单批次峰值 `3.5–4.15 GiB`，且事件循环去阻塞后在线批宽具备打到 `20–28` 的条件。

## 交付范围

- 修改边界：`configs/training/rloo-all-characters.yaml`、`reports/local-experiment-conclusions-20261201.md`（追加本轮实测记录）、必要时更新 `docs/engine.md`。
- 具体工作：
  1. 在 24 GiB M4 Pro 上做受控 A/B 实测：对比 `mlxCacheLimitMiB`（`2048 / 4096 / 6144`）与 `rolloutBatchSize`（`16 / 24 / 28`）及 `rolloutBatchWaitMilliseconds`（`2 / 4`）。
  2. 以最优配置运行完整 64 局配对 `autospire profile`（`lag=1` 1+3 轮、`lag=0` 1+3 轮及 1+1 `--device-memory`），核实峰值 GPU 与主机总内存安全水位。
  3. 运行全量 `pytest`、`ruff check` 及 5 角色 `--debug-validation` 审计，核实 `experiment_id` 稳定。
  4. 将前后对照数据写入 `reports/local-experiment-conclusions-20261201.md` 并清理临时基准文件。

## 验收条件

- [x] 受控 A/B 确认最优配置 `rolloutBatchSize=16, rolloutBatchWaitMilliseconds=2, mlxCacheLimitMiB=2048`（Arm E：`572.82 dec/s`，相对 `401.34 dec/s` 基线 **`+42.7%`**，单轮最高 `597.77 dec/s`，峰值 `4.09 GiB`）；并记录完整 `lag=0`（`426.63 dec/s`，`+24.9%`）与 `--device-memory`（`330.21 dec/s`，`+20.1%`）数据。
- [x] 全量 `tests/autospire` + `tests/kernels`（835 passed, 30 skipped）、`ruff check`、`experiment_id` 不变性及 5 角色 `--debug-validation`（最大误差 `0.000107 / 0.000139`）全部通过。
- [x] 实测结论已同步至 `reports/local-experiment-conclusions-20261201.md`，`/tmp` 临时运行目录已清理。
