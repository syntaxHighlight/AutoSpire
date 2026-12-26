---
id: task-023
title: 补齐原生 Actor 计时与填充率
status: todo
depends_on: []
parent: online-pipeline-performance
category: bug
---

# 补齐原生 Actor 计时与填充率

原生路径绕过部分旧计时。区分取批、准备、设备执行线程、等待回收和提交，以主机可见耗时标注口径。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [ ] 覆盖普通执行、静态图、回退与尾批，避免漏算、重复计数或把未测设备时间当成实测值。
- [ ] 按有效行与桶容量统计实际图回放填充率，基准按总量聚合，无额外逐批设备同步。

## 验证

Actor 模拟时钟、基准汇总以及性能分析说明。待执行。
