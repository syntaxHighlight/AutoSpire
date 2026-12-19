---
id: native-clean-007
title: 使预算响应真实工作量并删去无消费列
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 7 项。基线 `9d21cead`。

## 目标与边界

对 CPU 填充历史 K/V 和候选动作计入相应的内存成本，核实原 17 列的消费者。同步精简剩余无消费统计、Rust 结算和 Python 规划布局，保留监督掩码和私有输入分离。

## 验收

- [ ] 用等行数不同最长池、不同动作数验证峰值和切点，跨语言核对列含义、策略及后继、Critic 和整轮预算。
