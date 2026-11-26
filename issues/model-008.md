---
id: model-008
title: 用三个场景读出槽联合打分合法动作
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-003]
---

以三个可学习 token 的场景末层输出提供操作和两项参数的 query。合法完整动作和多选入口共用根分布。最多选一张的有限展开按现行公开域和规范路由验收。[动作契约 B3／A3](../specs/scene-relations-and-action-readouts-20261121.md#b3-动作读出与合法完整动作概率)

- [x] 用无参数、单对象及来源和目标联合候选验证读出。动作前向只取得历史、当前场景和公开合法域，同内容实例仍各自合法可选。
- [x] 穷举小型混合域，核对完整概率和、唯一路径、空提交、取消及独立子决策。可控权重验证同一目标的分数随来源和参数 query 改变。
- [x] 有限候选直接得到完整动作，多选使用合法前缀并复用同次场景末层输出。在实录回放中对照采样日志与同权重重算。[策略测试](../swift/Tests/AutoSpireModelTests/ScenePolicyTests.swift) · [训练回放入口](../swift/Sources/AutoSpireModelCLI/Train.swift)

Swift 套件 112 项通过。`autospire-model train-step` 复用 [此前双通道归档](swift-005.md) 的两条复用进程轨迹，在 Metal 上对 104 个实质决策完成一次有限梯度的更新。整段与逐步完整动作对数概率最大误差为 `2.38e-7`。该命令单次运行的进程峰值 RSS 约 345 MiB，包含归档解析、训练和回放。完整吞吐与设备显存峰值待单独测量。
