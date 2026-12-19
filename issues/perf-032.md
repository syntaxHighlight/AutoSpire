---
id: perf-032
title: 训练流水线与资源上限
status: cancelled
depends_on: [perf-030, perf-031]
---

[Phase 1 规格](../specs/training-performance-20261212.md)

- [x] 验证同步和流水线聚合、错误路径与有效吞吐，结合原生与设备测量提交本机报告。
- [ ] 参考单卡稳态复验。

验证见[分层基准报告](../reports/training-performance-20261212.md)。

L4 已完成默认同步和修复后的 Lag 1。G4 和 A100 各两次申请超时，参考机验收保留。额外无图对照的失败单独跟踪于 [perf-033](perf-033.md)。

2026-12-19：12-12 Phase 1 历史目标已被后续多轮 L4 实测与架构迭代取代，按维护者确认取消。
