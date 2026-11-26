---
id: perf-009
title: 实验原生跨帧清单与字符串缓存
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**先做实验。** 在当前原生 Release 上分项看生物列表构造、模型 ID 字符串归一及监听者遍历成本。可把帧内去重后的结果用作第二基线。优先通过现有 API 减少调用。 [规格 A8](../specs/engine-model-throughput-20261124.md#5-验收条件) · [上游公开补丁与池化存根](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/068953d3f62278ab36cac62850b437f33a5ad3b3/engine/Sts2Headless/PerfPatches.cs#L31-L102)

- [x] 每项测调用计数、局部分配和时间，使用召唤、死亡、退场、监听者增删和顺序变更检查失效。原版回放核对公开读数、规则结果和 RNG。记录可测分配及实际采集影响。
- [x] 给出采用或延后依据。监听者池化需要可验证的顺序及失效语义和可用实现来源。对方发版中的空壳只能作为设计记录。

25 次固定回放的公开后继、规则结果和 run/player RNG 摘要一致。只读快照减少约 19% 动作分配和 7% 观察分配，墙钟测量范围重叠，留待生产基线复核。可变列表有实际反例，字符串缓存和监听者池化暂缓。实验未接生产及整局采集。 [原生实验](../reports/engine-native-cache-20261124.md)
