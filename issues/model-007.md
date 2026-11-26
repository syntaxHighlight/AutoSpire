---
id: model-007
title: 让场景注意力读取 Power 归属和已选动作关系
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-001, model-004]
---

公开 Power 保留独立行。场景组装用已有引用建立双向归属偏置，差分前向用动作角色边表达当步选择。保留公开语义位置，通用行号用来定位关系端点。[关系契约 B2／A2](../specs/scene-relations-and-action-readouts-20261121.md#b2-场景位置power-和关系偏置)

- [x] 场景 Power 行只携自己的基础字段，所有者能在主干读取效果。不同所有者的相同效果、空效果区和多效果区都按实际归属构造关系。
- [x] 改名和行重排后关系跟随对象。同内容敌人被分别选为目标时，实际差分前向的输出跟随所选实体。非法绑定按现行入口报错，公开槽位和牌组顺序保留。
- [x] 受控注意力验证偏置落点、去重、片段隔离和非零梯度。实际前向每次处理一个场景，跨局填充由既有历史测试覆盖。[场景引用测试](../swift/Tests/AutoSpireModelTests/SceneReferenceTests.swift) · [Transformer 测试](../swift/Tests/AutoSpireModelTests/TransformerTests.swift)

CPU 受控前向使用 98 个场景行，其中 96 个是 Power，产生 192 条有向关系。加上历史和三个读出槽后共 104 行，两个注意力头的稠密 FP32 偏置张量为 86,528 字节。Metal 实录训练结果见 [model-008](model-008.md)。该探针覆盖较多效果的前向，实际后期吞吐待测。
