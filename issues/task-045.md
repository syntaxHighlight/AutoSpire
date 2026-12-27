---
id: task-045
title: 升级 4 头 A10 平稳奖励与按角色进阶步数自适应 GAE
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: architecture-and-training-v3
---

# 升级 4 头 A10 平稳奖励与按角色进阶步数自适应 GAE

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)（US-3）。

## 目标与上下文

V2 的 3 头奖励未区分 A10 双三幕 Boss，`efficiency_penalty=0.03` 未计入 `state_value` 导致 Critic 系统性负偏差，`adaptive_value_weights` 随滑动胜率频繁漂移；固定 `0.985` GAE $\lambda$ 也难以同时匹配不同角色流派与进阶的真实步数长度。本工单将奖励与信用分配升级为平稳 4 头同构目标与严格因果的步数自适应 $\lambda$。

## 修改范围

- `src/autospire/training/critic_credit.py`
- `src/autospire/training/rloo_credit.py`
- `src/autospire/training/rloo_math.py`
- `src/autospire/training/online_outcomes.py`
- `src/autospire/training/adaptive_schedules.py`
- `tests/autospire/test_critic_credit.py`、`tests/autospire/test_credit_math.py`、`tests/autospire/test_adaptive_schedules.py`、`tests/autospire/test_rloo.py`

## 验收条件

- [x] `conditional_to_marginal_*`、`state_value_*`、`terminal_return`、`macro_step_gae_targets_numpy` 与 `_critic_value_report` 支持 3 头与 4 头（`(q1, q2, q3, q4)`，分别对应 Act1 Boss、Act2 Boss、Act3 第一 Boss、Victory）；A0–A9 下 `q4` 自动掩码，A10 四头全活跃且条件概率边际化单调一致。
- [x] 默认 `efficiency_penalty = 0.0`（保留仅对真超 `decisionBudget` 截断局的保护，正常终局 `V(s)` 与 `Y` 严格无偏同构）；以固定平稳权重 `milestone_value_weights(pure_victory=False)` 取代非平稳 `adaptive_value_weights`（常规 `(0.03, 0.07, 0.18, 0.72)` + `floor_scale=0.02`，`pure_victory=True` 时 `(0, 0, 0, 1)` + `floor_scale=0.0`）。
- [x] `AdaptiveScheduleState` 新增按 `(character, ascension)` 滚动 EMA 的单幕非战斗步数与单场战斗步数记录及严格因果只读推导方法：`effective_critic_lambda_for(char, asc)` 与 `effective_combat_lambda_for(char, asc)`（按 $0.5^{1/H}$ 钳制在 `[0.92, 0.995]`，若显式配置覆盖则以显式值为准），并支持 JSON 序列化/反序列化。
- [x] 补齐 4 头单调性、A0–A9 掩码 vs A10 双 Boss 阶梯、零 `efficiency_penalty` 同构性、`pureVictory` 模式及因果自适应 $\lambda$ 单元测试并全部通过。

## 验证入口

- `uv run ruff check src/autospire/training tests/autospire && uv run ty check src/autospire/training`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_critic_credit.py tests/autospire/test_credit_math.py tests/autospire/test_adaptive_schedules.py tests/autospire/test_credit_diagnostics.py tests/autospire/test_rloo.py`
