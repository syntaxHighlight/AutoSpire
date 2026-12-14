---
id: perf-055
title: 补齐 Learner 全阶段计时并压降历史编码与 Critic Pass 1（攻克 2.68 s 主瓶颈）
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-053]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第二轮收敛规格2026-12-13-审查与深度归因)

## 背景与现状

核对第一轮固定轨迹基准（[cuda-end-to-end-training-20261213.json](../reports/cuda-end-to-end-training-20261213.json) `trial-07` 与 `trial-09`）与 `scripts/bench_learner.py` 发现：

- `trial-07`（`scale=8` 独立更新）总耗时 **4.559 s**，但 6 个已计时阶段之和仅 **3.452 s**，有 **1.107 s（24.3%）** 处于计时盲区——主要来自 `rloo.py:1039` 的 `adjoint.backward_history()`（重跑全轮 ~3,600 步 `encode_prepared_history` + `contraction.backward()`）及末段 `metrics_batches`/`critic_batches`/`pcgrad_batches` 同步、`advance_scene_ema` 与 `trim_device_cache`。
- `trial-09`（同步审计）证明 Critic Pass 2 本身已压至 **0.273 s**（非审计下 54 ms 宿主发射 + ~220 ms GPU 队列溢入首个策略微批），真正占去单轮近 **60%（~2.68 s）** 的是 **`targets`（1.569 s，含 `_CohortAdjoint.prepare` + 3 批 Critic Pass 1 8 层 Actor 主干 eager 前向）+ 未计时的 `adjoint.backward_history()` 及末段同步（1.107 s）**。
- 此外 `history.py:141` 每次 `encode_steps` 都会重建 `prepare_steps`（未缓存在 `_PreparedHistoryBatch`），导致 `backward_history()` 重复构建索引与 tile 表；当前峰值显存 5.46 GiB 距 8 GiB 预算仍有 ~2.5 GiB 余量可用于消除重复历史前向重算或扩大复用。

## 改造范围

- **消除 `scripts/bench_learner.py` 计时盲区**：
  - 拆分并独立计时：`_CohortAdjoint.prepare`（区分 `prepare_history_batch` CPU 打包 vs `encode_prepared_history` GPU 前向）、Critic Pass 1（`_prepare_critic_inputs` vs `_critic_from_prepared`）、`adjoint.backward_history`（前向重算 vs `contraction.backward()`）、末段指标读回同步、`advance_scene_ema` 与 `trim_device_cache`，使未计时间占比 < 5%。
- **Learner 历史编码与反传优化**：
  - 在 `_PreparedHistoryBatch` 中缓存 `PreparedHistory`（含 `prepare_steps` 索引与分段读出 tile 表），避免 `adjoint.backward_history()` 重复构建与传输。
  - 优化 `_encode_settled_vectors` 与 `HistoryEncoder.read_packed` 的细碎发射；在 8 GiB 显存预算约束内，评估并实施消除整轮历史双次前向重算（或按预算复用前向激活）的可行方案。
  - 向量化 `advance_scene_ema`（如 `torch._foreach_lerp_`），并核查 `rloo.py:1235` 的 `trim_device_cache`（仅在活跃/保留显存接近预算阈值时触发 `torch.cuda.empty_cache()`，避免每轮无条件同步清缓存）。
- **Critic Pass 1 提速**：
  - 消除 `_prepare_critic_inputs`（8 层 `no_grad` Actor 主干）的冗余发射（评估复用更低发射路径或分块图/融合算子），并向量化 `plan_critic_anchors` 与 `critic.prepare_batch` 的 Python 循环。
- **非目标**：不改变历史梯度数学、Critic HL-Gauss 目标定义或 8 GiB 显存预算上限。

## 验收条件

- [x] `scripts/bench_learner.py` 输出完整阶段拆解，各阶段之和与总墙钟偏差 < 5%（含可选同步分解模式以区分异步 GPU 溢出）。
- [x] L4 固定轨迹独立更新（`scale=8`）总耗时从 **4.559 s** 压至 **≤ 2.8 s**，其中 `targets + backward_history` 合计较 ~2.68 s 降幅 **≥ 45%**（≤ 1.45 s）。
- [x] CUDA 分配器活动峰值稳定在 8 GiB 预算内，单步梯度/损失/审计误差与原实现在容差内一致。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire/test_rloo.py tests/autospire/test_recipe_critic.py tests/autospire/test_recipe_policy.py` 及全量单测通过。

## 第二轮实施与验证（2026-12-13）

12 次固定回放最大未归类占比 0.153%。合批 8 独立复测 2.098 秒，目标与历史反传合计 0.752 秒，计入更新阶段额外的历史前向共 0.763 秒。固定回放峰值 5,388 MiB 以内。两轮 PPO 复用布局但重建梯度图的对照及预算不足回退测试通过。 [第二轮同机实测](../reports/cuda-end-to-end-training-round2-20261213.md)
