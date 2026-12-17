---
id: perf-083
title: 按历史长度排序打包 GAE Cohort、合并小微批并消除双遍冗余
status: done
depends_on: []
priority: p0
labels: [perf, learner, gae]
spec: specs/learner-kernels-and-cohort-packing-20261218.md
---

## 目标

消除 GAE Learner 中由 `history_length` 混排导致的 cohort 碎片化、小微批 GPU bubble 以及 Pass 1 / Pass 2 重复历史编码与 Critic 计算：

1. 在 GAE Learner 构建 cohort 前按 `history_length` 排序（确定性 tie-break），减少 padding 与 cohort 切分数。
2. 在 `peak_vram_alloc <= 18.5 GiB`、`alloc_retries == 0` 约束下合并过碎 microbatch，提升 GPU 利用率。
3. 审查并消除 Pass 1 与 Pass 2 之间安全可复用的重复历史编码 / Critic 前向开销，严格保持同步 on-policy GAE 数学语义不变。

## 验收标准

- 排序打包与微批合并后的样本 loss / advantage / 梯度与未排序基线数学等价（`bench_learner` 梯度余弦 `>= 0.9995`，4 轮 `--debug-validation` max abs logP `<= 0.005`）。
- L4 `peak_vram_alloc <= 18.5 GiB` 且 `alloc_retries == 0`。
- 相关单元测试补充覆盖并全部通过。

## 验收证据

2026-12-18 同机对照中，GAE 每轮历史 cohort 均值从 12.8 降到 4.6，Actor 微批从 19.2 降到 12.0。同样本 GAE 梯度余弦 0.9999999940，归一化优势最大绝对差 9.035e−6。4 轮调试最大 logP 绝对误差 0.000227，混合峰值 16.702 GiB，分配重试为零。已覆盖排序、专家分组、完整段单遍、分批回退及交替更新，见[验收报告](../reports/learner-kernels-cohort-20261218.md)。
