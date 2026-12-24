---
id: task-013
title: Critic v2 条件分幕估值、宏步 GAE 与双时间尺度信用核心数学
status: todo
depends_on: []
category: enhancement
---

# 目标

按 [specs/critic-and-credit-v2.md](../specs/critic-and-credit-v2.md) 在 `critic_credit.py` 与 `trajectory.py` 实现 3 头条件分幕概率还原、`ActClearRates` 自适应权重与楼层退火、严格同构 `state_value` / `terminal_return`、宏步 GAE 目标与双时间尺度 Actor 优势 `policy_advantages_v2`。

# 修改边界

- `src/autospire/rollouts/trajectory.py`
- `src/autospire/training/critic_credit.py`
- `tests/autospire/test_critic_credit.py`

# 验收条件

- [ ] `CC-1`：边际概率单调性、`state_value` / `terminal_return` 同构性与 `ActClearRates` 序列化往返通过
- [ ] `CC-2`：`macro_step_gae_targets` 与 `policy_advantages_v2` 全部边界及退化性质测试通过
