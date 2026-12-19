---
id: perf-065
title: 合并 Critic 单遍前向反传并落地物理合并 QKV/FFN 权重与轮级 BF16 计算副本
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-064]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-3-轮phase-3perf-065perf-066-learner-深度融合与高显存吃满)

## 背景与现状

R4 `r4-learner` 剖析显示，单个 8× 融合策略微批仍有 **1,500 个 CUDA 活动（802 个 < 5 µs）**，其中包含 **`146×` FP32↔BF16 cast** 与 **`67×` `torch.cat`**；根源在于 [layers.py](../src/autospire/torch_model/layers.py) 每层每微批（7 批 × 8 层 = 56 次/轮）都重复执行 `fused_qkv_weight`（`torch.cat` + `.to(bf16)`）和 `fused_ffn_parameters`（3× `cat` + 4× `.to(bf16)`），反向再把梯度切分和 cast 回 FP32。同时 [rloo.py](../src/autospire/training/rloo.py) 在 `updateEpochs == 1` 下仍分别执行 Critic Pass 1（`no_grad`）与 Pass 2（`grad`）两遍完全相同的 3 层 Critic 前向。

## 改造范围

1. **单遍合并 Critic Pass 1/2（严格零数学变化）**：
   - 当 `updateEpochs == 1` 且显存预算允许时，Pass 1 直接开启 `grad` 跑 3 层 Critic（`packed_visible` 保持 detached，`leaves` 保持 `requires_grad=True`），读回 `V(s)` 计算 `advantages` 与 `td_targets` 后原地立即对 Critic 反传并释放 Critic 激活（不与 Policy 激活峰值重叠），彻底消除第二遍 Critic 前向与多 cohort 重复 History 编码。
   - `updateEpochs > 1` 时保留常规多轮 Critic 路径。
2. **物理合并 QKV/FFN 权重布局与轮级 BF16 计算副本（B4-BF16 主线化）**：
   - 将 `PackedMultiHeadAttention` 的 Q/K/V 权重物理合并为单张 `(3W, W)` 参数，在 [optimizing.py](../src/autospire/training/optimizing.py) 的 `MoonlightMuon.step()` 中按 3 个 `(W, W)` 切片各自独立执行 5 步 Newton-Schulz（保持 Muon 数学 100% 等价）；优化专家/共享 FFN 的权重合并与访存。
   - 维护每轮更新后批量刷新一次的 BF16 计算权重副本（优化器保留 FP32 主副本），消除训练微批内 146 次重复 FP32↔BF16 cast 与 67 次 `torch.cat`。
   - 按 [AGENTS.md](../AGENTS.md#开发阶段的兼容策略) 直接更新现行检查点、权重加载与单元测试契约，不保留旧权重布局兼容分支。

## 验收条件

- [x] 单遍合并 Critic 与原两遍路径在固定轨迹上梯度、loss 与 `critic_explained_variance` 数值一致（容差内）。
- [x] 物理合并 QKV 的 `MoonlightMuon` 步进与原独立 Q/K/V 矩阵步进数学等价（单测验证）；训练微批内不再出现逐层重复 `torch.cat` 与权重 `FP32→BF16` cast。
- [x] 非有限更新原子回滚、检查点保存/恢复（含 `scripts/check_batch_restore.py`）、`ruff`、`ty`、`pytest` 全通过。

## 第 3 轮实测 · 2026-12-14

本单三项专项通过。固定三层 Critic 对拍覆盖全参数梯度、loss、解释方差和 History 梯度；多 epoch 和预算分批保留两遍路径。合并 QKV 的 Muon 权重与动量逐位一致。共享／专家 FFN 在 BF16 计算副本中合并，连续微批未观察到投影主参数重复转换或拼接。v3 检查点续训、非有限更新和 BF16 副本溢出回滚通过。前置 [perf-064](perf-064.md) 仍未通过，保留 blocked。

本机 952 通过、94 跳过，Metal 两进程续训、五角色评估和恢复通过。L4 专项复测 233 通过、30 跳过，权重专项文件 8 通过。已停机并核实无活动会话。[报告](../reports/native-rollout-round3-20261214.md) · [逐轮数据](../reports/native-rollout-round3-20261214.json)

2026-12-19：自身专项验收已通过；因上游性能门槛 `perf-064` 取消且旧路线已被后续演进取代，按维护者确认随同取消。
