---
id: native-clean-006
title: 在检查点清理前验证完整训练状态
status: todo
category: bug
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 6 项。基线 `9d21cead`。

## 目标与边界

恢复前验证普通参数和已激活专家的优化器槽、形状、类型及完整 EMA。保留初始零步和未激活专家，失败不得触发旧轮清理。

## 验收

- [ ] 在内存或临时目录中验证缺组、坏张量、整组 EMA 缺失和正常续训一致性，复用现有步数与镜像测试。
