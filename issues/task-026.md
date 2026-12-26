---
id: task-026
title: 按采集尝试汇总训练证据
status: todo
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 按采集尝试汇总训练证据

默认每轮写 64 个目录和摘要，和轨迹回收竞争。将证据合为每次采集一份有序清单，同步更新消费者。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [ ] 每次采集的完整组清单只写一次，保留原始顺序、种子、槽位、失败和重试信息。
- [ ] 基准与训练指标引用新清单，缺失、乱序及不一致证据仍能被识别，写入失败向上传播。

## 验证

在线训练、采集与在线基准测试。待执行。
