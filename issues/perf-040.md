---
id: perf-040
title: 用固定真实批次分离根前向发射、动态形状与更新竞争
status: done
depends_on: [perf-039]
---

位于 [Phase 3 第一轮](../reports/actor-pipeline-20261213.md)验收后、下一轮重构前。仅分析，不扩大扫参。

- [x] 同一批真实输入、角色顺序与冻结权重，比较独立采样与并行更新。
- [x] 分段测量实体与场景准备、主干、动作头和回读，验证 Graph 命中、回退以及追踪开销。
- [x] 排序瓶颈，明确证据限制和下一步试验。

[固定批次结果](../reports/root-forward-20261213.md)验证了两次 L4 和一次 Metal 对照。按[规格](../specs/training-performance-20261212.md)优先分离主干图重放与专家算子切换收益。
