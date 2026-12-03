---
id: swift-002
title: 在 Swift 会话完成合法动作采样和策略历史
status: done
category: enhancement
triage: needs-triage
depends_on: [swift-001]
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

使用前置任务给出的类型化决策，交付接收打分器和原生命令通道的单局策略会话。当前 Node 会话与动作规格给出执行契约。 [迁移规格 B2／A2](../specs/node-to-swift-20261120.md#b2-合法前缀原生提交和历史边界) · [动作编码](../specs/scene-action-schema-20261117/action-encoding.md)

- [x] 对照有限域、目标与源联合约束、有序或无序多选、空提交与取消，核对合法下一项、完整动作往返和实际 C# 命令。组合选择按需枚举可补全的下一项。
- [x] 固定 logits 及可控抽样输入时，完整动作对数概率等于合法前缀上的实际条件概率之和。唯一路径跳过打分及采样。
- [x] 同请求同载荷仅提交一次。过期或冲突请求在本地结束，结果不明或引擎故障后会话停止写入。自动推进批次中已确认的前缀仍可读取。
- [x] 执行账本保留自动步骤，策略来源只包含当步真实观察与此前已提交的实质动作。禁止未来观察进入当前策略输入。

迁移时参考了 Node 的动作 codec（`tests/schema/action-codec.mjs`）、原生路由（`tests/schema/cli-actions.mjs`）、会话反例（`tests/schema/cli-session.mjs`）、历史（`tests/schema/cli-history.mjs`）和固定 logits（`tests/schema/online-policy.mjs`）。本票验收 CPU 策略来源和诊断打分，给在线采集提供模型无关的会话入口。

合法域与原生命令对照通过 58 个样本。会话覆盖并发重试、原生中断、可信终局和自动推进折叠。诊断策略的完整动作概率由采集器测试验证。
