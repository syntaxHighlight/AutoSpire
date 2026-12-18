---
id: perf-092
title: 放宽历史图动态保留、History BF16 化与新显存曲线下微批重标
status: done
depends_on: [perf-091]
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 2 轮规格](../specs/v9-perf-round2-20261218.md) R4，压缩 `adjoint.backward_history()`（`697 ms/轮`）二次重算与 Learner 微批/内核发射开销。

## 验收条件

1. 利用 BF16 残差流省出的显存余量，放宽历史图动态保留 `headroom` 配额（解除 `budget // 16` 过紧限制），显著减少历史前向二次重算；History MinGRU 扫描/投影在 CUDA 上切至 BF16。
2. 在 BF16 残差流新显存曲线下重标联合微批与 `training_scene_spans` 切块策略，减少 `aten::add_` 与总内核发射次数，并按 L4 实测评估 FFN+SwiGLU epilogue 融合（仅合入端到端净收益项）。
3. 0 OOM / 0 分配重试，对应单测与 L4 `--debug-validation` 通过。

## 验证证据

MinGRU 用 BF16 投影和层间序列，保留 FP32 递推状态与反向所需的前态。显存模型按融合路径的残差字节计费，历史图仅在有校准观测、没有分配压力且必要阶段仍可容纳时保留。[规划回归](../tests/autospire/test_recipe_batching.py)和[场景切块回归](../tests/kernels/test_torch_scene_attention.py)覆盖预算边界、压力保护和整场景切块。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。历史上限取 1/5，保留 147/398 组。28,672 行整场景切块，采用 L4 实测有收益的 FFN 正反向融合。联合微批 745 个，更新每千决策减少 14.99%。新剖析 aten::add_ 为 5,326 次，设备内核事件 32,535 个，不含拷贝和清零。无 OOM、重试或压力事件。L4 调试最大 logP 误差 0.000365496，861 批全部重放。学生和教师的稀疏多跳地图只传播端点，[梯度回归](../tests/autospire/test_scene_encoder.py)覆盖共享端点与混合跳数。
