---
id: task-021
title: 使检查点快照独立并按推理用途加载
status: done
depends_on: []
parent: online-pipeline-performance
category: bug
---

# 使检查点快照独立并按推理用途加载

周期保存与下一次更新可并行，连续 CPU 张量可能别名，优化器和教师在原设备上多克隆一次。观战和远端评估不消费优化器。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 后台写盘期间更新模型和优化器不污染快照。直接复制到独立 CPU 存储并保留专家标记、教师状态和续训恢复。
- [x] 纯推理只加载必要权重和配置，远端仍筛选完整轮次，训练恢复仍包含优化器。

## 验证

检查点、镜像、观战与评估加载测试。

`test_checkpoint.py` 阻塞后台写入后更新模型和优化器，回读快照仍为保存时的值。`test_play_server.py`、`test_evaluate.py` 校验本地损坏的优化器不影响观战、远端按用途取件与完整续训。自动选轮仍检查三个文件齐全。远端使用替身，未访问真实存储。
