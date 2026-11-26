---
id: bridge-012
title: 结算自伤致死出牌并诊断真正的引擎超时
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

`BREAKTHROUGH` 和 `BLOOD_WALL` 在自伤刚好致死时已完成原生出牌并记录死亡。`DetectDecisionPoint` 继续等待旧回合任务，触发 10 秒 `result_unconfirmed` 并使整组失去 GRPO 资格。原生诊断探针在 `Reset(true)` 后得到可信失败终局。 [复现、行为和验收 A1](../specs/grpo-engine-lifecycle-20261122.md#b1-结算已确认的死亡)

- [x] 已有稳定结算证据时通过现有回执发布唯一终局。旧回合任务的原生重置及取消证明留到续开清场。终局发布保留动作披露、终局进度和旧局所有权。
- [x] 两种致死出牌、复活、敌方致死、胜利及注入的真实故障通过 `Operations.Checks` 生命周期测试。实际 JSONL 和 Swift 会话均核对了最终回执。
- [x] 真正的未确认执行在有界等待内返回具体阶段、动作和任务状态。诊断只在失败时构造，原生动作只提交一次。

真实 CLI 两张牌分别在约 24 ms、2 ms 返回原生败北。两种注入的真正阻塞仍在约 10 秒后返回未确认。部分自动推进保留已执行前缀和真实错误分类。 [原生回执](../.local/grpo-engine-verify.isYLUH/native-terminal-protocol.log) · [Swift 会话验证](../.local/grpo-engine-verify.isYLUH/swift-native-terminal.log) · [分项检查](../.local/grpo-engine-verify.isYLUH/native-terminal-results.txt)
