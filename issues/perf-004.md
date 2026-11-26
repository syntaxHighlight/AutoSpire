---
id: perf-004
title: 建立优化开发构建与 GRPO 分阶段基线
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

旧 32×3 使用 Swift/Cmlx 未优化构建。正式分母是由采样到更新提交的墙钟，阶段计时须区分并发累计和临界路径。 [基线和指标](../specs/grpo-cpu-gpu-pipeline-20261122.md#1-目标与现有证据) · [构建与可观测性 B5](../specs/grpo-cpu-gpu-pipeline-20261122.md#b5-优化开发构建可观测性与自适应资源分配)

- [x] 建立保留调试信息和断言的可复现开发性能构建，保留有效 Swift/C/C++ 参数和依赖身份。
- [x] 分开计采样、核验、CPU 准备、GPU 队列和执行、反传、保存。用轻量指标测正常吞吐，额外同步剖析独立执行。
- [x] 得到现行调度在优化构建下的真实在线热轮基线。沿用同一模型、奖励与审计公差，保留计划、组资格和峰值内存证据。

优化开发构建的原调度对照完成 96 局、三个合格组和三次更新。第三轮有效决策 2,500，167.37 秒，14.94 决策/秒。采集及资格 81.25 秒、组尾准备 22.84 秒、更新 62.73 秒，MLX 活跃峰值 5.13 GB。比较以同一显式 `0.01` 行为审计容差运行。 [构建参数](../.local/swift-build-performance/provenance.RNMK80/toolchain.txt) · [提交事件](../.local/grpo-pipeline-baseline.Wi0FQB/events.jsonl)

候选另保存在线队列与设备服务统计、逐槽核验和准备的时间戳，以及四局固定输入回放和交替反传对照。 [实现与实测](../specs/grpo-cpu-gpu-pipeline-20261122.md#7-实现与实测)
