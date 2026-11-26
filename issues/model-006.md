---
id: model-006
title: 为带状态的标量使用统一字段编码
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-001]
---

把已声明的带状态标量编码为一个字段表示。此前 JSON 展开会让包装对象、状态和值各自进入池化。复用基础字段编码，使场景、动作对象、历史和差分标签的值语义一致。[字段契约 B1／A1](../specs/scene-relations-and-action-readouts-20261121.md#b1-带状态的标量编码)

- [x] 保留已知 `0`、`false`、已知 `null`、未知、不适用、未提供和可选字段缺席的语义。一个已声明标量只产生一个字段表示。
- [x] 交换两个字段的取值时保留字段归属。对照相同实体在场景、动作引用、整组历史变化和差分标签中的基础表示。
- [x] 测试覆盖标量包装、未见的特殊状态、复合顺序和字段归属。特殊状态跨字段共享，数值使用共享的 `asinh` 投影。

实际 MLX CPU 的三项标量定向测试和最终 Swift 套件均通过。整组历史回归同时检查敌人 HP、Power 数值与公开所有者的绑定。[标量测试](../swift/Tests/AutoSpireModelTests/EntityTokenEncoderTests.swift) · [历史测试](../swift/Tests/AutoSpireModelTests/ScenePolicyTests.swift)
