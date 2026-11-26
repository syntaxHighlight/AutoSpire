---
id: model-012
title: 将输入布局与打包拆成纯 CPU 契约
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

当前字段、合法域和历史打包调用持有 MLX 的模型模块。在线和训练共同使用现行模型 schema，提取可跨任务的不可变词表、布局和主机列。 [交接契约 B1](../specs/grpo-cpu-gpu-pipeline-20261122.md#b1-cpugpu-交接和资源所有权)

- [x] 把场景、动作与差分、关系和历史的无权重准备统一到纯 CPU 接口。输出记录位置、队列归属和资源规模，保留版本、词表和计划身份。
- [x] 同一份场景和已结算步可交给在线 GPU 和训练准备使用。GPU 消费端从绑定的列构造设备输入，保持参数及梯度归属。
- [x] 用固定公开观察、差分、复杂动作和历史核对新旧主机布局，以无 Metal 检查验证并发/乱序、初始化和错误映射。给归档流水线和设备调度提供类型边界。

`ScenePolicyHostPreparer` 不需要模型或设备即可生成列、偏移和路由。三个主机回归均通过，覆盖字段掩码、目录和标签索引、组合动作、关系、差分、已结算历史及跨任务归属。 [实现](../swift/Sources/AutoSpireModel/ScenePolicy.swift) · [测试](../swift/Tests/AutoSpireModelTests/ScenePolicyHostPreparerTests.swift)
