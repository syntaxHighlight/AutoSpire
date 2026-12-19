---
id: native-clean-005
title: 恢复 Critic 的训练输入契约
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 5 项。基线 `9d21cead`。

## 目标与边界

按特权规格恢复抽牌升级、本幕遭遇前缀、真实下一招及可确定的眩晕后继、合法问号房预览。保持公开策略与随机流隔离。不可推演时保留未知，不伪造为当下招式或零等级。

## 验收

- [ ] 验证原生列与 Python 读取、缺失值及行号、不同升级与招式、问号房选择和无副作用。保留独立诊断。
