---
id: model-001
title: 构造可共享的场景实体动作记录和真实差分标签
status: done
category: enhancement
triage: needs-triage
depends_on: [swift-002, swift-003]
---

用 Swift 的真实决策与规范动作、通用结构差分和记录嵌入，交付场景实体布局、已结算历史内容和实体位置标签。后续动作和差分前向共用这套基础表示。 [模型规格 B1／A1](../specs/scene-policy-20261120.md#b1-实体与已结算记录)

- [x] 组装空值、未知、公开有序记录和有类型的对象引用。历史动作按其原决策解析来源、目标、选中项和顺序。
- [x] 从同一真实步的前后记录生成稀疏实际差分。普通实体可对齐原值、后态或删除，场景或容器可对齐新增、`IDLE` 或已声明的效果。
- [x] 分配预测位置只用前态、完整动作与规则。缺少连续性、覆盖或已声明容量时屏蔽相应标签。后继已公开的真实随机结果可以进入之后的历史。

用 [实体字段布局](../specs/scene-action-schema-20261117/entity-layout-draft.ts)、[差分覆盖证据](../specs/scene-action-schema-20261117/model-change-draft.md#共用的记录更新语义) 及 [归档回放样例](../tests/schema/cli-live-run.mjs#L199) 验证。

场景引用、真实轨迹差分、确定性覆盖、增删及随机结果隔离由 Swift 测试验证。[差分测试](../swift/Tests/AutoSpireModelTests/TransitionRecordsTests.swift)
