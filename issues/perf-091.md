---
id: perf-091
title: 17 层层间残差流与重型投影 BF16 化并消除 PCGrad 同步停顿
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 2 轮规格](../specs/v9-perf-round2-20261218.md) R3，降低 Learner HBM 带宽压力、消除 749 次 FP32 `ampere_sgemm`（`265 ms` CUDA）及 `_PCGradSplitBackward` `425.5 ms` Self CPU 停顿。

## 验收条件

1. 17 层 Transformer 层间残差流（`X`、`Residual`）在 CUDA BF16 模式下以 BF16 存储（`_add_norm` / `_add_norm_bwd` 内部仍 FP32 累加与 `rsqrt`，消除同 dtype `DX/DB` 重复写回）；保留 FP32 主权重、FP32 优化器状态、最终 logit / HL-Gauss / loss / PCGrad 归约 FP32。
2. `SceneEncoder`（学生 + EMA 教师）、`EntityRecipeEncoder` 投影、`CriticHead` 投影/读出隐藏层、`ActionHead` 交互头、`HistoryEncoder` 线性投影在 CUDA 上切至 BF16 Tensor Core，显著消除 FP32 `ampere_sgemm` 调用。
3. 移除 `pcgrad()` 反向内同步 pageable `to_device(starts)` 造成的流排空停顿，并将 `critic_trunk_grad_cos/ratio` 的 3 次整张量点积融合进 `_pcgrad_tiles` Triton 核。
4. L4 CUDA 数值回归与 `--debug-validation` 通过（最大 logP 误差 `< 0.005`）。

## 验证证据

BF16 模式的层间残差按 BF16 保存，同 dtype 的两个输入共用反向梯度。归一化、注意力累加、最终打分和训练归约使用 FP32。冻结投影在权重发布时刷新。单组 PCGrad 使用标量范围，多组边界在前向准备，Critic 统计并入首轮归约。[数值回归](../tests/autospire/test_bf16_projections.py)覆盖教师、在线历史、图重放和 FP32 递推状态。[融合核测试](../tests/kernels/test_learner_fusion.py)对照梯度、统计量与边界传输。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。最终独立剖析为 14,037 个决策。PCGrad 反向 11 次共 4.01 ms Self CPU，整次更新无 aten::dot。FP32 ampere_sgemm 剩 50 次、4.07 ms。旧探针微批数不同。L4 调试最大 logP 误差 0.000365496，861 批全部重放。
