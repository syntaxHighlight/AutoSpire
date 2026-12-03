---
id: swift-001
title: 用 Swift 读取原生协议并投影公开决策
status: done
category: enhancement
triage: needs-triage
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

交付 Swift 包中的协议消费入口，用一份 v5 原生帧构造类型化公开场景、当步合法动作 IR 和绑定身份，供会话及采集共用。以已交付的首版观察范围和 v5 发布为基准。 [迁移规格 B1／A1](../specs/node-to-swift-20261120.md#b1-公开协议观察和动作域) · [首版观察清单](schema-017.md#当前读口)

- [x] Swift 读取现行发布、目录、披露及推进结果。代表性帧的公开值、已知零与缺失、列表顺序和合法域匹配参考输出。
- [x] 缺关键公开证据、重复或非法合法行、错误实例引用及来源不符能在创建可提交决策前定位。目录和共享资料的比较使用现行身份规则。
- [x] 记录可复现的 Swift 确认命令，CPU 读帧和投影可以独立验收。

迁移时用同一批录制帧、局部夹具和参考输出对照，优先核对可用性、重复商店条目、公开牌堆、联合目标和非法发布。Node 的参考用例包括观察（`tests/schema/cli-observation.mjs`）、动作绑定（`tests/schema/cli-actions.mjs`）和发布（`tests/schema/cli-publication.mjs`）。

Swift 投影与 Node 对照覆盖 93 个观察样本及保存的原生 v5 开局帧。目录、披露和自动推进通过发布测试。`autospire inspect-frame` 提供 CPU 验证入口。
