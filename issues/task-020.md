---
id: task-020
title: 使 Critic 规划匹配真实打包并复用隐藏地图编码
status: todo
depends_on: []
parent: online-pipeline-performance
category: bug
---

# 使 Critic 规划匹配真实打包并复用隐藏地图编码

现有规划漏掉未显式列为未知房间的隐藏地图节点。冻结求值和联合更新还会逐决策编码相同配方。修改特权计数与批内编码，避免扫描或哈希整张地图的新增热路径。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [ ] 以真实战斗和非战斗样本比较每步规划与实际长度，未知房间不重复计数。
- [ ] 对相同配方只编码一次，恢复逐步顺序和独立位置。对照变化、空地图及重复样本的数值，保持特权隔离。

## 验证

原生打包、Critic、规划和分批测试。待执行。
