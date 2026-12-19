---
id: integrity-008
title: 分离在线训练的发布与评估职责
status: todo
depends_on: [integrity-002, integrity-003]
category: enhancement
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 8 项。训练闭包重复维护课程、评估和存储状态，限流后中断可能漏传，评估两次准备同一目标。

## 验收条件

- [ ] 训练状态唯一承载课程和评估轮次，发布者分别跟踪本地与同步确认，中断补传被限流的版本。训练和独立评估共用调度，恢复已完成角色，异常或取消后还原 Actor，保持提交与设备顺序。

## 验证入口

在线训练、跨轮恢复、评估和中断集成测试。
