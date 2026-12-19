---
id: integrity-003
title: 统一远端评估恢复路径并隔离实验删除
status: todo
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 3 项。远端恢复的训练配置位于实验根目录。面板名称前缀无法证明归属。

## 验收条件

- [ ] CLI 评估和续训消费同一次恢复确定的配置与轮次，本地仍能评估。删除 R1 只清除自己的面板与实验，保留 R1--test、R10 及无法证明归属的面板。

## 验证入口

使用内存 S3 和 CLI 路径测试，不连接外部服务。
