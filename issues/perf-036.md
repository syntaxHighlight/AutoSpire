---
id: perf-036
title: 有界 Rust 采集池与计划内持续补位
status: done
depends_on: [perf-034]
---

已发布，承接 [Phase 2 规格 C](../specs/native-collection-pool-20261213.md)。验证入口和共同口径见规格的测试与验收。

用 A 的单局接口调度多个实例。可用受控消费者驱动，独立于具体列布局。

- [x] 按 C 验证乱序完成、补位、满批和尾批、过期及错局回交，保留原计划和随机流。
- [x] 通过 test_recipe_actor、test_recipe_collection 和原生并发测试验证资源上限、恢复、取消及关闭。

1/2 线程与 4 实例测试通过，覆盖补位、跨局拒绝、延迟释放、取消和关闭。原生测试验证压力释放恢复。生产冻结采集在途峰值 16，保留帧峰值约 103 MiB。详见[验收报告](../reports/native-collection-pool-20261213.md)。
