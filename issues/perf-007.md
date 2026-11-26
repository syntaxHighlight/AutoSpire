---
id: perf-007
title: 实验分布等价抽样与开局生成复用
status: done
category: enhancement
triage: ready-for-agent
depends_on: [bridge-015]
parent: perf-006
---

已发布 · 2026-11-24

**先做实验。** 第一组测重复开局生成和未消费的预生成队列，验证按组共享不可变生成结果。以可观察的重复工作有量为前提，再分项评估语义随机流、单候选空抽、惰性未知牌尾或固定池索引。 [规格 B1、A7](../specs/engine-model-throughput-20261124.md#b1-精确-rng-与分布等价-rng) · [上游按语义取样实现](https://github.com/iRyougi/sts2-sim/blob/5ca9c4b12be6433eb1a0e6990d039327400ccdc9/src/Sts2Sim.Core/Runs/RunRngSet.cs#L184-L211)

- [x] 每项先给等价性依据及适用条件，再用固定状态和分层随机样本覆盖已知牌位、无放回、动态几率、跨幕约束和组内共同开局。基线使用精确模式。结果附统计范围、未覆盖分支及首个差异。
- [x] 对照实际生成与初始化工作、分配和吞吐，给各候选采用或退后的结论。进入生产的候选要绑定分布实现版本，确定支持范围，在原生留出评估和恢复入口验证。

固定原版和快照原型各 12 次暖开，房间队列、UpFront RNG、公开地图与游标隔离通过。生成或恢复从 0.280→0.057 ms、79,952→5,184 B，整体暖开 33.21→34.13 ms，范围重叠。其他候选用小状态穷举验证条件与反例。保留精确模式，暂缓训练接入。 [测量与候选适用范围](../reports/engine-rng-generation-20261124.md)
