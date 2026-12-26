---
id: task-022
title: 移除多角色反传和策略输入的冗余操作
status: done
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 移除多角色反传和策略输入的冗余操作

混合角色分段切片分别产生整批反向张量。冻结推理存在 BF16 往返，训练动作头重新构造决策对象和候选数。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 连续角色段和尾部填充使用一次分段，结果、输入与参数梯度对齐，保留缺席专家语义。
- [x] 静态图以 BF16 拼接和取行，保留 FP32 归约。训练直接使用批量动作概率、熵与段偏移，采样行为不变。

## 验证

算子对照、动作头、策略损失与静态图测试。

`test_perf_layers.py`、`test_recipe_policy.py` 对照 FP32 与 BF16 多角色和尾部填充的输出与梯度。20 行三段样本的切片反向算子从 3 次降至 0 次。缺席专家不产生梯度。`test_cuda_graph.py` 的 CPU 替身确认前向以 BF16 取行并返回 FP32 上下文。实际 CUDA 数值与耗时未在本机测量。
