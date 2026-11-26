---
id: bridge-016
title: 复用同一决策内的原生观察查询
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 扩展 C# 现有 `CombatObservationProjection`，统一经过核实的同参关键词、可攻击性和意图读数。缓存按稳定原生决策、活对象、原生模式和有效目标归属，已有的 detached 预览和异常路径继续用于原生参考。 [规格 B4、A3](../specs/engine-model-throughput-20261124.md#b4-原生热路径与强制结算) · [本地缓存证据](bridge-007.md)

- [x] 用 `Projection.Checks` 和真实战斗决策对照读数、合法目标和调用次数。覆盖多目标、附魔或动态费用、意图更换、目标退场与下一修订刷新，核对观察期间原生状态和 RNG。
- [x] 记录同输入的分配与帧构造成本，将命中结果纳入实局计时。跨帧或全局补丁归入 [原生缓存实验](perf-009.md)。

`Projection.Checks combat_reads`、`advance` 和六组 `Observation.Checks` 通过。双敌固定帧内关键词调用 25→19，可命中性 12→2，目标校验 20→12，重复攻击标记 2→0。结构观察中位 118,332→103,280 B/帧，79.59→63.52 µs。配对实局的 53 个发布帧和合法命令顺序摘要一致，整局 1.96→2.14 秒。 [固定夹具](../vendor/sts2-cli/tests/Projection.Checks/CombatReadChecks.cs) · [本机逐项结果](/private/tmp/autospire-bridge016.C6UTpP)
