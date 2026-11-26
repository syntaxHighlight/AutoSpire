---
id: perf-018
title: 复用检查点写入端已生成的身份和元数据
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-013
---

已验收 · 2026-11-26。

检查点写入生成策略和优化器 ID 后，把刚构造的清单交给冷读验证器再次序列化并计算身份。由写入流程直接形成返回元数据，分离真实持久化输入的校验职责。保持事务、身份和数值提交门槛。 [B5 与 A5](../specs/release-path-cleanup-20261126.md#a5-写入端复用身份) · [写入与冷读入口](../src/autospire/checkpoint.py#L292)

- [x] 写入只生成一次每类身份，返回元数据与随后冷读结果一致，磁盘格式和可恢复的身份不变。
- [x] 冷读仍拒绝损坏或不匹配的落盘清单及权重。非有限候选、保存失败和并发冲突不会发布部分状态。

## 验证证据

写入模型和优化器各产生一次文件摘要，策略和优化器 ID 各计算一次。落盘冷读独立验真，返回元数据一致。清单与权重损坏、非有限更新、保存失败及并发发布回归通过。候选正式 round 1 已恢复。 [身份回归](../tests/autospire/test_checkpoint.py#L78) · [GRPO 提交回归](../tests/autospire/test_grpo.py) · [恢复事件](../.local/release-path-implementation-20261126/restore.jsonl)
