---
id: perf-086
title: Learner 联合前反向、冻结 Critic 流水化与底层算子优化
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化规格](../specs/v9-low-level-perf-20261218.md) P2，压缩 Learner `6,978.4 ms/轮`（联合前反向 `5,928.5 ms` + 冻结 Critic `880.4 ms` / GPU 仅 `45.6%`），充分利用 4.2 GiB 闲置显存余量。

## 验收条件

1. 将 `_ProjectionCopy.bind()` 从 `training_scene_spans` tile 内循环提到 microbatch 外层；在 L4 重标 tile 行数阈值、`MemoryCalibrator` 与历史图保留 `headroom`，减少每轮联合微批数与内核发射次数，且 0 OOM / 分配重试。
2. 流水化 `_frozen_credit` 的 CPU 打包预取与单次末尾同步，显著降低冻结 Critic 耗时并提升其 GPU 利用率（基线 `45.6%`）。
3. `MoonlightMuon` Newton-Schulz 5 步正交化在 CUDA 上使用 BF16 Tensor Core；按实测压测 `triton_grouped_linear` 与 `head_dim=32` 注意力反向，仅保留有清晰端到端净收益且过 `--debug-validation` 的改动。

## 验证证据

2026-12-18 已实现跨 tile 绑定和 FP32 梯度累积、冻结 Critic 批次预取、限额保留历史计算图及 CUDA 对齐矩阵的 BF16 Newton–Schulz。投影、历史梯度、预取顺序和显存压力保护的本地回归通过。

- [测量报告](../reports/v9-perf-round1-20261218.md)记录旧版 14,336 / 28,672 / 49,152 行和不切块对照、281 个联合微批的显存预测回放、grouped linear 与注意力反向测量。保留原 Triton 配置，联合估计器先验权重 0.25、最低裕量 1.06，保留历史图的额外预算上限为 1/16。
- 新版 L4 第 3–6 轮短窗对照，14,336、28,672、49,152 行和不切块分别为 1,465.05、1,428.06、1,420.44 和 1,400.64 dec/s，保留 14,336 行。L4 数值回归覆盖对齐矩阵的五步 BF16 参考、QKV 分组、动量和融合核前反向。
- [第 74–128 轮](../reports/v9-perf-round1-20261218.json)联合微批 763 → 725，更新从 6,978.42 降至 6,835.44 ms/轮。每千决策更新耗时下降 4.82%，五个连续 11 轮分段均降低。冻结段 880.43 → 669.15 ms/轮，GPU 45.59% → 67.26%，低于规格期望的 75%。活跃分配峰值 17.397 GiB，OOM、分配重试与显存压力事件均为 0。
- L4 单独捕获投影梯度归约。2 / 6 个 tile 下普通层的 CUDA 内核节点分别从 10 / 42 减至 8 / 32，专家层从 22 / 86 减至 12 / 36。相同 BF16 上游梯度下，四组 FP32 主参数梯度最大绝对误差均为 0。计数范围仅为此反向子图。
