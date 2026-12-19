---
id: integrity-006
title: 收敛原生采集的结算协议
status: todo
depends_on: []
category: enhancement
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 6 项。主线 Rust 已在原生端完成强制结算，Python 仍维护多段回执状态。

## 验收条件

- [ ] 会话和批采集共享原生后继构造，主线移除旧分块续传及无生产者的探测。保留种子、预算、连续性、审计、错误、特权输入边界和独立 Oracle。

## 验证入口

原生会话、采集器、轨迹测试，迁移旧替身到现行结算语义。
