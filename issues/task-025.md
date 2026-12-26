---
id: task-025
title: 合并多角色留出评估的资源预算
status: todo
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 合并多角色留出评估的资源预算

每个角色独立开池导致线程和帧预算叠加、可用批宽降低。将待评估角色统一调度，保持按角色分账。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [ ] 六角色评估共用一次采集的并发、线程和帧预算，批宽不按角色分割。
- [ ] 角色和种子的顺序、随机流、统计、失败处理与中断恢复保持一致，已完成角色免重跑。

## 验证

留出评估、恢复与采集测试。待执行。
