---
id: native-clean-004
title: 统一原生结算与整轮采集结果
status: todo
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 4 项。基线 `9d21cead`。

## 目标与边界

取消主线多段回执、无用传输字段、伪耗时、Python 逐槽重试及单值得分选择器，统一现行组命名与基准读者。原生捕获后按计划直接汇总。组事件只保存组级证据。评估按局释放完整轨迹。

## 验收

- [ ] 核对采集、终局、进度、取消、资格、词表与修订错误、强制链、评估和基准。保留独立连续性对照、原生重试与诊断单局采集，检查轮统计只写一次。
