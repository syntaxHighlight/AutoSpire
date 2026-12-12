---
id: perf-029
title: 为在线固定桶 Transformer 前向接入 CUDA Graph 消除碎算子发射
status: done
parent: sim-000
category: enhancement
depends_on:
  - perf-028
---

# 背景

A100 53M 剖析显示，在线 `TransformerStack.packed` 10 层耗时约 `17 ms/批`，其中 Triton varlen 自注意力仅 `~3.5 ms`，其余 `~13.5 ms` 全部消耗在 2.2 GHz Xeon CPU 上逐层发射 ~150 个 eager PyTorch / cuBLAS / `grouped_mm` 小算子。

由于我们已具备粗粒度静态场景分桶（`32/64/128/192/256/384/512/...`，在线命中率 >99%），且在线推理使用冻结缓存权重（`enable_frozen_cache()`），固定桶尺寸下的前向计算图形状稳定，非常适合直接用 CUDA Graph 捕获并在在线批次中一次 replay（无 Dynamo 重编译风险）。

# 目标

1. 为 CUDA 冻结推理模式下的 `TransformerStack.packed`（固定桶 token 长度、静态输入/输出缓冲区、支持 Triton varlen tile 表与 `grouped_mm` 偏移原位更新）设计并实现 CUDA Graph 捕获与缓存池。
2. 保留环境变量开关（如 `AUTOSPIRE_CUDA_GRAPH=0`）以便成对消融与回退；策略权重更新刷新冻结缓存时安全复用同一份静态权重地址（原位 `copy_` 更新缓存权重，无需重录图）。

# 验收条件

- [ ] CUDA Graph 捕获与 replay 在变长场景、多角色混批（含部分角色缺席）及策略权重刷新后与 eager 路径输出数值一致（`maxBehaviorLogProbabilityError < 0.005`）。
- [ ] 显存开销受控（按需缓存常用桶，设置上限避免 23 GiB L4 OOM）。
- [ ] 在 L4 / A100 53M `32×4` 成对实测中，`dev_ms_b` 显著下降且无冷启动重编译风暴；全量 CUDA `pytest` 通过。

# 验证方式

- CUDA 单元测试（graph vs eager 数值与多角色切换对齐）+ 2 轮 `--debug-validation` 审计 + L4/A100 成对 `32×4` 基准。
