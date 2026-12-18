---
id: arch-002
title: 实现统一全流程 Route B 信用分配并删除双模式与 SegmentCollector
status: done
depends_on: [arch-001]
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A2，彻底移除 RLOO/GAE 双模式交替与 `SegmentCollector`，统一为全流程同种子组采集：局外决策用组内 RLOO、战斗决策用单场战斗 GAE、Critic 全步拟合无偏全流程 MC 剩余进度。

## 验收条件

1. 删除 `src/autospire/rollouts/segments.py` 及 `bootstrapRounds`、`rlooEveryRounds`、`gaeHorizon`、`betweenCombatLambda`、`HISTORY_PREFIX`、`bootstrap_value`、`CreditMode` 等全部旧路径。
2. `critic_credit.py` 与 `rloo_math.py` 精确实现：
   - 局外步使用组内 RLOO 优势；平局组局外优势为 0，但组内战斗步仍正常产生战斗 GAE 策略梯度（不跳过整组 Actor 前反向）。
   - 战斗步按同场 `battle` 递推 GAE，战斗出口使用战后步 Critic 估值 bootstrap 并截断递推，真实终局以终局分结算。
   - 全部步 Critic 目标为无偏全流程 MC 剩余进度 `clip(R - score_before, 0, 1)`，保留分阶段独立 RMS 归一化与 `balancedByPhase`。
3. 信用计算、平局组战斗步保留及在线训练相关单测全部通过。

## 验证证据

2026-12-18 本地通过。

- 训练、课程、配置、CLI、基准和面板统一使用同种子整局组。移除片段池、交替调度和专属测试。配置与运行代码检索未见旧模式入口。
- [信用公式](../tests/autospire/test_critic_credit.py)、[更新回归](../tests/autospire/test_rloo.py)、[归一化](../tests/autospire/test_credit_math.py)和[诊断](../tests/autospire/test_credit_diagnostics.py)合计 82 项通过，1 项需 CUDA。覆盖平局组保留战斗策略梯度、同场递推、战后强制步估值、跨战斗截断、真实终局、MC 裁剪及分阶段 RMS 和均衡权重。
- [在线训练回归](../tests/autospire/test_online_training.py)覆盖六角色、预算耗尽、课程与续训。最终 CPU 冒烟 4 局均合格，174 个战斗决策和 36 个局外决策均有价值监督。
