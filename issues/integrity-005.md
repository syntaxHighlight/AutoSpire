---
id: integrity-005
title: 校正梯度冲突投影和策略目标计数
status: todo
depends_on: []
category: bug
triage: ready-for-agent
---

## 目标

[在线训练正确性与职责边界](../specs/training-integrity-20261219.md) 第 5 项。固定分母偏置扭曲小梯度方向，任一阶段启用熵会让另一阶段零信号决策误入计数。

## 验收条件

- [ ] 有效组在不同量级下反向投影正确，零信号与相对范数上限保持。策略决策计数与逐阶段损失权重一致，含零优势和非对称熵。

## 验证入口

CPU 数值、RLOO 测试，维护 Triton 对照用例，有 CUDA 时执行。
