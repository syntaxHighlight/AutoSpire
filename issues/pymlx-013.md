---
id: pymlx-013
title: 按就绪期限发批并提前交付完成动作
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: perf-006
---

已发布 · 2026-11-24

**直接实施。** 将批期限绑定最早就绪请求。已经完成的有限动作与组合行可独立提交给原槽，深分支继续计算。沿用冻结权重、现行抽样语义和各槽身份。 [规格 B3、A5](../specs/engine-model-throughput-20261124.md#b3-只准备一次结果就绪即交付) · [现行发批](../src/autospire/mlx_model/online.py) · [采样回读](../src/autospire/mlx_model/policy.py)

- [x] 用可控就绪顺序验证最早请求已等过窗口时及时发出、较慢组合行与普通行同行时普通行先归还。检查取消、错修订、单槽缓存、等待预算、公平性和组资格。
- [x] 固定权重核对完整动作 logP、独立策略随机流与原槽结果。采集队龄、实际批宽、设备分项和早交付行的引擎空等。高级拆队列和抽样实现留给 [模型交互实验](perf-008.md)。

定向 Metal 测试覆盖已超时的就绪请求立即发批、混合批内先交付有限动作、原槽修订、取消，以及固定权重完整 logP 和各槽随机流一致。固定回放的混合批对照中，有限行在 0.26–0.28 ms 交付，长组合行在 14.32 ms 完成。 [在线回归](../tests/autospire/test_online.py) · [固定设备分项](../reports/engine-model-perf-008-20261124.md)

48 槽就绪队龄 p95 9.35 ms，实际批宽 1–6。430 行在批次结束前交付，累计领先 43.46 ms。原生槽等待策略的总时长 143.48→72.04 秒。另用两个原生引擎构造固定混合批，有限动作观察到的发令等待 11.69→6.06 ms，并在组合批完成前 9.31 ms 发令。两侧路线、可信后继及完整 logP 一致。 [集成分项](../reports/engine-model-throughput-20261124.md#本轮分项) · [混合批现场计时](../.local/engine-model-throughput.IJ4X9a/mixed-live-dispatch.log)
