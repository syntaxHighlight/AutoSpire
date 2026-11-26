---
id: model-010
title: 给在线策略接入实际合批并融合模型输出端
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-009]
---

让多个已就绪决策共用输入准备和场景前向，合并合法根打分、选择结果回读与差分监督读写。[规格 B3／A4](../specs/grpo-runtime-io-20261122.md#b3-在线合批与输出端融合)

- [x] `chooseBatch` 在有并发请求时实际共享计算。批次上限与等待可配，请求次序、独立策略随机流和单项失败可核对。记录批宽、等待和回读。
- [x] 以独立段归一化合法根和组合前缀，完整动作概率与记录一致。有限候选、组合、有序多选、空提交和非法域有定向回归。
- [x] 批量 gather 覆盖的差分行，使用现行标签编码、停止梯度和 FP32 归约。对照决策级损失与训练权重，量到输出端稳态收益。

正式 BF16 两轮处理 1,570 个策略请求，合计 1,519 次批调用，其中 51 个双行批。1529 次读回包含根分布和分支波次。批量根打分与差分分别按决策归一化或归约。组合解码保留逐行前缀计算，同一波次共用设备求值和回读。Swift 测试覆盖两条同时进行的组合、随机流、非法行隔离、差分覆盖和对数概率。真实 2 并发的凑批率仍低。[批次与行为概率](../.local/grpo-runtime-io.BPCEyA/qualified-throughput.json) · [Swift 验证](../.local/grpo-runtime-io.BPCEyA/swift-final-validation.log)
