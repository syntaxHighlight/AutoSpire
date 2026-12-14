---
id: perf-056
title: 深化训练路径 SceneEncoder 与 Actor 历史编码核融合（收口 perf-048 与 perf-051）
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-053]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第二轮收敛规格2026-12-13-审查与深度归因)

## 背景与现状

第一轮虽然落地了 `perf-048` 与 `perf-051` 的核心部分，但两项细碎发射指标均差最后一步未达标：

1. **Learner 策略微批细碎核仍偏多（`perf-048` 缺口）**：单策略微批 Kineto CUDA 活动从 2,757 降至 **1,794（-34.9%，未达 -40%）**，其中仍有 **1,108 个 < 5 μs 的微小核**。`src/kernels/_triton_actor.py` 的 `SceneEncoder` 融合核目前仅用于推理（`torch.inference_mode`），Learner 训练路径仍走逐算子 Eager 发射。
2. **Actor 历史推进几乎未提速（`perf-051` 缺口）**：`bench_root.py` 非主干宿主耗时从 ~11.7 ms 降至 **7.51 ms（未达 ≤ 4.5 ms）**，其中历史推进仅从 3.41 ms 降至 **3.26 ms**。原因是 `advance_interleaved` 只替换了 MinGRU 递归步的 ~10 个算子，而 `recipe_policy.py:1402-1449`（`_encode_settled_vectors`）与 `history.py:135-154, 240-264`（`encode_steps` / `_advance_recurrent_tensor`）仍发射 ~50 个细碎 Eager 算子。

## 改造范围

- **训练路径 `SceneEncoder` Triton 核融合（收口 `perf-048`）**：
  - 为 `fold_input`、`scatter_silu`、`relations`、`norm` 补齐自定义 `torch.autograd.Function` 与 Triton 反向核（保证无竞态数值精度），在 Learner 训练路径（策略 + Critic）启用，显著压降单策略微批中 < 5 μs 的细碎核。
- **Actor 历史推进全链路融合/向量化（收口 `perf-051`）**：
  - 融合或向量化 `_encode_settled_vectors`（`history_before`/`history_after`、`index_add`、`tanh`、pick/control 累加）与 `HistoryEncoder.encode_steps` / `extend_recurrent_packed` 的多步小算子与 `torch.cat`/`unbind` 发射，将历史推进宿主耗时从 3.26 ms 压至 ≤ 1.5 ms，带动 `bench_root.py` 非主干总耗时降至 ≤ 4.5 ms。
- **非目标**：不改变 Metal/CPU 参考实现，不引入冷启动远超收益的静态编译。

## 验收条件

- [x] 新增/扩展 `tests/kernels/test_actor_fusion.py` 反向梯度一致性测试（对照 eager 参考实现的 forward 与 backward 梯度），CUDA 上全通过且 CPU/Metal 路径无回归。
- [x] L4 单策略微批 Kineto 追踪中，CUDA 活动数降至 **≤ 1,500**（较 2,757 降幅 **≥ 45%**，正式收口 `perf-048`）。
- [ ] L4 `scripts/bench_root.py` 实测中，历史推进耗时降至 **≤ 1.5 ms**，非主干 `_sample` 宿主耗时合计降至 **≤ 4.5 ms**（正式收口 `perf-051`），采样动作一致且最大 logP 误差 ≤ 0.005。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过。

## 第二轮实施与验证（2026-12-13）

场景核的逐参数梯度、重复端点和混合状态历史推进对照通过。策略微批 1,500 个 CUDA 活动，Actor 历史 2.23 ms，非主干合计 6.06 ms。8 个真实根批采样一致，最大 logP 差 0.000069。 按本次确认的验收口径，性能目标作为预估值保留。未达到的数字不勾选，实施和验证已完成。 [第二轮同机实测](../reports/cuda-end-to-end-training-round2-20261213.md)
