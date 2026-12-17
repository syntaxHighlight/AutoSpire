---
id: hybrid-003
title: 持续环境与可自举的固定长度采样
status: done
depends_on: []
parent: null
---

# 持续环境与可自举的固定长度采样

对应[同步混合训练规格](../specs/synchronous-rloo-gae-20261217.md)的 A3。每槽持续采集固定决策数，普通截断后保留游戏，切回 GAE 时按新权重重建最近 32 步历史。只有真实终局可令剩余价值归零。预算耗尽时自举后退役，发生采集异常时释放会话。

## 验收

- [x] 下一状态预测不执行动作，片段边界不重复取样。终局和预算退役都补局，恢复旧局不推进角色轮换。

## 证据

[原生采样](../tests/autospire/test_segments.py)核对动作、随机流和会话释放。[边界预测](../tests/autospire/test_bootstrap.py)与训练 Critic 对拍。[采集异常](../tests/autospire/test_recipe_collection.py)和[角色课程](../tests/autospire/test_curriculum.py)覆盖失败、补局、独立开局计数和存档恢复。联合验证结果见 [hybrid-004](hybrid-004.md)。
