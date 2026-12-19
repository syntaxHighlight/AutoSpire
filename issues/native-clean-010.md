---
id: native-clean-010
title: 补齐特殊卡牌与稳健的策略归一化
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 10 项。基线 `9d21cead`。

## 目标与边界

特殊奖励带实际卡面与升级状态。处理 FP32 强偏好下尾部概率的舍入，保持采样和训练重算定义一致。

## 验收

- [ ] 对比不同特殊卡及混合奖励的引用、升级。用 64 个候选和高精度参考核对概率、梯度和重排，保留正常并列与单候选行为。
