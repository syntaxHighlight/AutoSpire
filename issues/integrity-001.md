---
id: integrity-001
title: 按原生里程碑结算训练进度
status: done
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 1 项。Rust 结算以幕、楼层快照推断胜利，A10 首个 Boss 会漏记。用实际地图旅行和战斗胜利事实分幕计分，包含自动结算。

## 验收条件

- [x] Boss 胜利不附送楼层，A10 第三幕首胜再败、连续两胜分别记 1、2 次，旅行与强制链各里程碑只计一次。

## 验证入口

Rust campaign、spire_native 结算测试和 Python 进度评分。

## 验证证据

`build_campaign.py --offline --test` 通过 campaign 10 项和 spire_native 60 项。固定种子下进入真实战斗，控制回合末生命值，确认 A10 第二个 Boss 两次复活均不计分，首胜再败与双胜分别记 1、2 次。覆盖跨幕古神入口、终局、强制链。`test_native_progress.py` 5 项通过，验证标准路线 153/191、156/191 和 186/191 及重复胜场拒绝。未额外重放整局。
