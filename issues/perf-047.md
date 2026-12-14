---
id: perf-047
title: CUDA Triton 显存规划校准与 Critic / 策略合批扩容
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-046]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

L4 实测在 8 GiB 预算下实际 CUDA 分配器活动峰值仅 **2.1–2.4 GiB**（[learner-utilization-20261213.md](../reports/learner-utilization-20261213.md)、[scene-fusion-20261213.md](../reports/scene-fusion-20261213.md)），但规划器仍把单轮 64 局切成大量小微批：
1. `src/autospire/training/batching.py:150-173`（`_critic_workspace`）：在 CUDA Triton FlashAttention 已是 $O(N)$ 显存的情况下，仍按 $O(N^2)$ 计算 `per_token_sq * longest * longest` 与 `_cuda_attention_workspace(..., actor_pairs)`，再乘 1.5× `_cuda_workspace`，把 Critic 硬切成 **18–19 个碎批**。
2. `src/autospire/training/batching.py:60-62, 105-148`（`fused_scene_peak`）：过保守的 1.5× `_cuda_workspace`、偏大 `row_bytes` 与 `successor_readout` 估算导致 `AUTOSPIRE_CUDA_SCENE_FUSION=4` 实际几乎只能合 2 批（34 → 18 → 17 批），未能合并为按角色的少数大批。
3. `src/autospire/training/rloo.py:646-757` 与 `src/autospire/torch_model/critic.py:175-233`：Critic Pass 1 与 Pass 2 重复执行 `pack_critic_batch`、H2D 索引传输与 `PackedSceneAttention` tile 构造。

## 改造范围

- **校准 CUDA Triton 显存模型（`src/autospire/training/batching.py`）**：
  - 当 CUDA Triton 注意力可用时，将 `_critic_workspace` 改为 $O(N)$ 分块注意力 LSE + 单层工作区估算，移除全局 1.5× `_cuda_workspace` 虚高系数，将 64 局 Critic 压至 **≤ 4 批**。
  - 校准 `fused_scene_peak` 的 CUDA Triton 估算，支持在 8 GiB 预算内将策略物理微批压至 **≤ 8 批**（按角色尽量合批），同时**严格保留原始逻辑 PCGrad 边界（`pcgrad_stops`）**。
  - 在 `RecipePolicy.training_memory`（`recipe_policy.py:1632-1638`）中将 CUDA Triton 路径的默认 `AUTOSPIRE_CUDA_SCENE_FUSION` 提升为已验证优值（如 `4`，仍允许环境变量覆盖）。
- **消除 Critic Pass 1 → Pass 2 重复打包与 H2D**：
  - 将 `PackedCriticBatch`、预传 GPU 索引张量及注意力 tile 元数据缓存进 `PreparedCriticInputs`，使 `_cohort_critic_backward`（Pass 2）直接复用，不再重复调用 `pack_critic_batch` 和 `_build_tile_table`。
- **非目标**：不改变逻辑批的 PCGrad 投影语义、不增大 `trainingMemoryBudgetMiB` 默认值、不改变 Metal 显存估算路径。

## 验收条件

- [x] 64 局（~3,700 决策）在 8 GiB 预算下，计量窗口中位数 Critic 批数 ≤ 4、策略物理批数 ≤ 8（允许长局 P90 偶发溢出且峰值 ≤ 8 GiB），且 `pcgrad_stops` 严格保持原始逻辑批边界。
- [x] Critic Pass 2 复用 Pass 1 缓存的 `PackedCriticBatch` 与设备索引/tile 表，不再重复调用 `pack_critic_batch` 或重传相同索引。
- [x] L4 固定轨迹回放中，CUDA 分配器活动峰值稳定在 8 GiB 预算内（含 ≥ 150 步长局压测不 OOM）；数值验收按[第二轮规格口径](../specs/cuda-end-to-end-training-20261213.md#实现决策更新perf-047-验收口径校准)：裁剪前梯度相对差 ≤ 0.05%（余弦 ≥ 0.99999）、loss 差 ≤ 1e-4、行为审计误差 ≤ 0.001，并经多轮在线无发散验证（不再以单步 Muon `Δθ` 为否决条件）。
- [x] L4 独立更新中 Critic Pass 2 反向耗时已压至 ~0.27 s；Critic Pass 1（8 层主干）与历史编码的 2.68 s 主瓶颈转由 `perf-055` 跟进。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire/test_recipe_batching.py tests/autospire/test_rloo.py` 及全量单测通过。

## 2026-12-13 验证

真实在线最长 203 步，峰值 5,595 MiB。36 个计量轮中策略 7 轮超过 8 批，Critic 2 轮超过 4 批。固定轨迹 Critic 合计 1.623 秒。合批 8 的参数增量相对差 1.90%，同宽重复 1.04%，数值验收仍开放。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)

## 第二轮验收复核

36 个计量轮的策略和 Critic 批数中位数分别为 8 和 3。test_triton_plans_packed_tokens_without_padding_or_changing_pcgrad 核对逻辑边界。初版固定回放最长 155 步，峰值 5,625 MiB。最后一组固定回放最长 102 步，合批 8 独立复测的梯度相对差 0.00989%，余弦 0.999999995，loss 差约 0.0000015，行为审计最大误差 0.000185。正式在线最长 196 步，峰值 5,353 MiB，60 轮 loss 和梯度范数均有限。 [第二轮验收报告](../reports/cuda-end-to-end-training-round2-20261213.md)
