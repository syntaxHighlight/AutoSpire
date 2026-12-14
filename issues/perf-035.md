---
id: perf-035
title: 复用原生权威轨迹并批量准备模型输入
status: done
depends_on: [perf-034]
---

已发布，承接 [Phase 2 规格 B](../specs/native-collection-pool-20261213.md)。验证入口和共同口径见规格的测试与验收。

基于 A 发布的完整动作与后继，提供可由 Actor 和 Learner 分别消费的批量输入。可先用固定请求序列验证，无需等待池调度。

- [x] 按 B 核对重定位、公开性、连续性掩码、历史及联合概率。
- [x] 使用 test_native_batch、test_recipe_policy 和原生生命周期测试验证跨批复用、异步借用和编码次数。

重排、空段、历史、特权隔离、静态版本更新和路径概率测试通过。64 局 3975 决策对应 4039 个完整边界，另有 109 个前缀。详见[验收报告](../reports/native-collection-pool-20261213.md)。
