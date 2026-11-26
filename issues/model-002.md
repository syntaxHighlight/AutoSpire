---
id: model-002
title: 将每个结算步编码为一个因果历史 token
status: done
category: enhancement
triage: needs-triage
depends_on: [model-001]
---

Swift／MLX 历史编码用共享的 `K` 个查询汇聚动作和实际差分，拼接后经 MLP 生成单个步向量，再由因果 Transformer 按步处理。 [模型规格 B2／A2](../specs/scene-policy-20261120.md#b2-定长汇聚与因果历史) · [实现](../swift/Sources/AutoSpireModel/HistoryTransformer.swift)

- [x] 空差分和不同数量的变长记录均生成一个同宽 token。开局和结算后的读出均为 `K` 个向量。
- [x] 未来事件和其他局的填充与内容不影响当前读出。各步汇聚可独立准备，训练按局批量计算。
- [x] 完整前缀、不同长度打包和逐步追加的读出一致。在线保存已编码步向量，历史 Transformer 基线重新读取完整前缀。

`swift test --package-path swift --filter TransformerTests` 覆盖开局、变长汇聚、因果隔离及跨局批次。实录 64 次决策的 Swift／MLX 回放中，整段和逐步完整动作对数概率最大误差为 `2.38e-7`。[测试](../swift/Tests/AutoSpireModelTests/TransformerTests.swift)
