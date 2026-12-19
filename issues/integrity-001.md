---
id: integrity-001
title: 按原生里程碑结算训练进度
status: todo
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 1 项。Rust 结算以幕、楼层快照推断胜利，A10 首个 Boss 会漏记。用实际地图旅行和战斗胜利事实分幕计分，包含自动结算。

## 验收条件

- [ ] Boss 胜利不附送楼层，A10 第三幕首胜再败、连续两胜分别记 1、2 次，旅行与强制链各里程碑只计一次。

## 验证入口

Rust campaign、spire_native 结算测试和 Python 进度评分。
