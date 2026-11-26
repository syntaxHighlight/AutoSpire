---
id: perf-013
title: 集成验收 Python GRPO 发布路径清理与字段计数优化
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-014, perf-015, perf-016, perf-017, perf-018]
---

已验收 · 2026-11-26。

整合[发布路径规格](../specs/release-path-cleanup-20261126.md)的五个切片，集中验收正常采集、训练提交和恢复。字段行数优化是主要的性能工作。各切片按自己的边界回归，最后一次正式验收覆盖交叉影响。

- [x] [A6](../specs/release-path-cleanup-20261126.md#a6-正式路径集成验收)。同初始模型与可比基线验证 24 引擎、4 ms、3 个局后 worker 的单组 256 槽完整更新。记录采集和局后准备、更新、提交吞吐、推理批宽、合格槽、决策数和实际内存峰值。
- [x] 确认局后计数收益在正式路径可复现，核对整轮时间、性能波动与内存取舍。区分减少实质工作和仅移动工作。保留一次提交后的恢复，有限样本单独验证 debug，按规格记录失败和未验证项。

## 验证证据

256 个槽全部合格，整轮 190.86 → 164.61 s，提交吞吐 77.36 → 89.71 决策/s，平均推理批宽 2.12 → 3.04。进程树 RSS 7.54 → 6.07 GiB，训练进程 RSS 3.85 → 4.19 GiB，MLX 活跃峰值约 1.277 GiB。固定回放的字段列、批和布局一致，单局计数线程 CPU 减少 70.3%。提交后的检查点冷读恢复到 round 1。独立 12 槽 debug 更新成功，最大行为 logP 误差 0.001798。 [综合实测](../.local/release-path-implementation-20261126/README.experiment.md)
