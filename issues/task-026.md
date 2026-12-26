---
id: task-026
title: 按采集尝试汇总训练证据
status: done
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 按采集尝试汇总训练证据

默认每轮写 64 个目录和摘要，和轨迹回收竞争。将证据合为每次采集一份有序清单，同步更新消费者。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 每次采集的完整组清单只写一次，保留原始顺序、种子、槽位、失败和重试信息。
- [x] 基准与训练指标引用新清单，缺失、乱序及不一致证据仍能被识别，写入失败向上传播。

## 验证

在线训练、采集与在线基准测试。

`test_recipe_collection.py`、`test_ljf_ordering.py` 和 `test_online_training.py` 覆盖按计划顺序汇总、部分组中断、写入失败、六角色训练和恢复。`test_bench_online.py` 的 43 项检查通过，覆盖缺组、重复、不同种子、槽位与原生计数冲突以及重试原因不一致。基准默认组数测试已跟随基线的主力配置从 48 组更新为 64 组，仍保留显式指定 24 组的覆盖。默认 64 组的完整证据从 64 份摘要合为 1 份，不含独立指标文件。
