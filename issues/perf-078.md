---
id: perf-078
title: GAE 续局历史批量预热、快速 bootstrap_values、热路径低开销化与 ActorGraphs 双缓冲
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

对应 [第 1 轮优化规格](../specs/gae-capture-and-actor-graph-opt-20261217.md) 的 A 部分。

## 改造范围

1. **续局 32 步历史批量预热（`segments.py`、`recipe_runtime.py`、`actor_graph.py`、`history.py`）**：
   - GAE 轮次开始前批量编码所有暂停槽的 `history_prefix` 并写入 `HistoryPool` 状态与 readout，登记 `_histories[run_id] = (len(prefix), None)`，使续局首步 `len(unsettled) == 0` 直接命中 CUDA Graph。
2. **加速 `_segment_objectives` / `bootstrap_values`（`online.py`、`recipe_policy.py`）**：
   - 并行准备截断边界决策，并复用同权重 `actor.model`（已开启 `frozen_cache`）或单批 `frozen_weights()` 计算 `bootstrap_values`。
3. **降低 GAE 热路径调度开销与批碎片化（`segments.py`、`native_pool.py`、`rust_session.py`、`recipe_runtime.py`、`actor_graph.py`）**：
   - 消除 GAE 热路径逐决策多次 asyncio 往返、`asyncio.Lock` 与临时 ctypes 对象分配，保持暂停局跨轮存活、预算耗尽与异常取消释放语义。
   - 优化高并发凑批阈值（避免 `_DEFAULT_MIN_BATCH=16` 过早发射半满批）并实现 `ActorGraphs` 双缓冲/异步重放流水线，降低批间 GPU 空泡。

## 验收条件

- [x] 续局 GAE 首步不再因 32 步前缀触发 eager fallback，且 `--debug-validation` 行为 logP 最大误差 `<= 0.005`。
- [x] 96 槽 GAE 端到端 `capture_seconds` 均值相对基线 `8.19s` 降低 ≥ 25%（`<= 6.1s`）。
- [x] 所有有效参数收敛为代码默认值，补充/更新单元与集成回归测试。

## 2026-12-18 验收

96 槽 GAE 五轮采集均值 5.742 秒，相对 8.19 秒下降 29.89%。四轮审计中第三轮有 45 条完整 32 步前缀，最大绝对 logP 误差 0.000187 以内。续局预热、槽位取消与释放、两次重放先于首次回读、默认批宽和并行自举均已纳入回归。详见[验收报告](../reports/gae-capture-actor-graph-20261217.md)。
