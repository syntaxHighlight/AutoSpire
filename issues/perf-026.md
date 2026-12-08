---
id: perf-026
title: Learner 批合并、构图/规划瘦身与训练编译评估
status: done
depends_on: []
category: enhancement
---

# Learner 批合并、构图/规划瘦身与训练编译评估

关联规格：[v8 本地训练采集与更新吞吐优化](../specs/local-v8-throughput-optimization-20261207.md)

## 背景与问题

`2223a121` 后优化 `--device-memory` 同步剖面（Round 2，3,794 决策，更新 `7.03 s`）显示：
- `gradient_batch`：`4.598 s`（65.4%），且 `learnerSceneCompile.traces=0`（训练主干完全未编译）；
- `history_forward_graph`：`0.311 s`（慢于其自身求值 `0.233 s`），合计 `history` 占 `1.152 s`（16.4%）；
- `critic_gradient_batch`：`0.805 s`（11.5%），被 `_CRITIC_DISPATCH_COST=8192` 拆成 `14` 个仅 `1.05–1.35 GiB` 的小批；
- `batch_planning`：`0.286 s`（4.1%），因 cohort 变大后 DP 区间增长而回升。

## 交付范围

- 修改边界：`src/autospire/mlx_model/recipe_batching.py`、`src/autospire/training/rloo.py`、`src/autospire/mlx_model/recipe_policy.py`（训练构图 / `_prepare_settled_vectors` / 训练 `packed_stack` 编译评估）及对应测试。
- 具体工作：
  1. 调整 `_CRITIC_DISPATCH_COST` 使 Critic 合并至每 cohort 约 1 批（`~14 -> ~6` 批），验证内存峰值与速度变化。
  2. 剖析并优化 `_prepare_settled_vectors`（压低 `history_forward_graph`）与 `plan_scenes`/`plan_critic`（压低大 cohort `batch_planning`）。
  3. 实证测试训练侧 `packed_stack`（或 block）在 `value_and_grad` 下启用 `mx.compile` 的数值等价性、峰值显存、Metal 稳定性与端到端速度：有稳定净收益则落地，否则保留证据并说明不采纳原因。

## 验收条件

- [x] `_CRITIC_DISPATCH_COST` 调至 `65536` 后 Critic 批数由 `14–16` 降至 `6–8`（与 cohort 相当），峰值显存 `3.72 GiB` 无异常，`test_critic_planning_fast_path_boundaries` 同步覆盖新交叉点 `16384/16385`。
- [x] 优化 `_combine_offsets`/`_combine_coefficients` 与 `plan_scenes` 早停阈值后，`plan_critic` 降至 `0.5 ms`，同步剖析 `critic_gradient_batch_graph` 降 `39.3%/dec`、`history_forward_graph` 降 `24.1%/dec`、`gradient_batch_graph` 降 `20.9%/dec`（`--device-memory` 总吞吐 `275.0 → 330.2 dec/s`）。
- [x] 训练侧 `packed_stack` `mx.compile` 实测 `223.8 vs 222.0 ms/batch`（梯度误差 `0.00e+00`，峰值 `2.52 GiB`），无净加速故保留 eager 路径并写入报告。
- [x] `test_rloo.py`、`test_recipe_batching.py`、`test_recipe_policy.py` 及全量 835 passed + `ruff check` 全通过。
