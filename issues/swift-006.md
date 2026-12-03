---
id: swift-006
title: 将正式采集与回放入口切换到 Swift
status: done
category: enhancement
triage: needs-triage
depends_on: [swift-005]
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

正式采集、可信回放与项目门禁使用 Swift。[迁移规格 B6／A6](../specs/node-to-swift-20261120.md#b6-切换与兼容性) · [运行边界 ADR](../docs/adr/0004-csharp-engine-swift-training.md)

- [x] README、引擎文档和项目验证入口指向 Swift。采集从新输出目录启动，回放使用可信清单摘要和合格局 ID。 [运行命令](../docs/engine.md#在线策略与采集)
- [x] 正式 Swift 入口直接驱动 C# 得到 82 个可信后继，其中 64 个是实质决策。原生败北已确认，Swift 冷读通过并执行一次 MLX 更新。
- [x] 双通道采集和 Swift 冷读均在 `PATH=/usr/bin:/bin` 下运行。原 Node 测量脚本曾存放在 `tests/schema/`，用于审计与迁移对照。项目验证命令覆盖 Swift 的动作、会话、采集、归档及模型行为。[运行证据](swift-005.md) · [项目验证配置](../.gnosis/project.json)

依据 [项目兼容策略](../AGENTS.md#开发阶段的兼容策略) 收尾。通用结构差分和嵌入原型由 [swift-003](swift-003.md) 替换，首版正式采集用诊断策略完成验收。
