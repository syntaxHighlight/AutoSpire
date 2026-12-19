---
id: integrity-007
title: 统一训练内存规划的具名列布局
status: todo
depends_on: []
category: enhancement
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 7 项。Rust 记录、NumPy 展开和规划消费分散维护位置编号。

## 验收条件

- [ ] 单一具名布局供规划与 Critic 读写，保留连续批量处理和字段语义。跨语言样例逐列对齐，强制步、预算与切点保持。

## 验证入口

原生规划记录、批次规划及内存预算测试。
