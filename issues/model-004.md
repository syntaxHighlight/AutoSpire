---
id: model-004
title: 在共享场景主干末层对齐差分标签
status: done
category: enhancement
triage: needs-triage
depends_on: [model-003]
---

使用前置工单的场景主干、原始实体地址和真实差分标签。差分输入加入完整动作，末层实体和场景位置匹配一个已编码实体或特殊符号。 [模型规格 B4／A4](../specs/scene-policy-20261120.md#b4-末层实体差分监督)

- [x] 差分前向的实体位置可读取已选动作。改变该条件或真实后继的探针证明动作前向只读其公开当前场景与历史。
- [x] 核对原实体、改变后的实体、新增、`DELETE` 和 `IDLE` 的目标向量。屏蔽槽不贡献损失。查询位置独立于实际后继的行号、数目及随机结果。
- [x] 按本模型选定的距离、标签侧更新策略和归约验证差分梯度能到达共享主干。小样本应能区分原实体与不同真实后态标签。

复用 [真实候选变化](../specs/scene-action-schema-20261117/model-change-draft.md#输出规模)。该工单先验收表示与损失，新增容量和特殊效果按已取得的证据定范围。

定向测试覆盖动作条件、原实体和变更实体、场景新增、`DELETE`、`IDLE`、屏蔽及共享主干梯度。[策略测试](../swift/Tests/AutoSpireModelTests/ScenePolicyTests.swift)
