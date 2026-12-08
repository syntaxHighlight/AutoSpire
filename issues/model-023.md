---
id: model-023
title: 实施 HL-Gauss 分布 Critic、TD(λ) 价值目标与双时间尺度逐决策信用并移除 combat_survival
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [RL 算法 v2 规格](../specs/rl-algorithm-v2-20261208.md)。

- 将 `CriticHead` 从标量 MSE + `survival_readout` 改为 `[0, 1]` 上的 HL-Gauss 分类分布头（默认 `bins=51`，$\sigma=0.75\Delta$），移除 `combat_survival` 头、目标、收集字段（`battle_survived`）与统计项。
- 重写 `critic_credit.py`：非战斗区间改为逐决策 GAE（跨战斗 1 步宏观跃迁）、输出 $\text{TD}(\lambda)$ 价值目标，采用无偏凸混合 `(1 - w) * A_RLOO + w * A_GAE` 与可选分阶段保底 RMS 归一化（`advantageNormFloor`）。
- 同步更新 `preview.py`、`preview_parameters.py`、`recipe_collection.py`、`recipe_policy.py` 与对应单测。

验收：
- [x] HL-Gauss 分布目标、期望值、交叉熵与梯度单测通过（`test_recipe_critic.py`）。
- [x] 双时间尺度逐决策 GAE、$\text{TD}(\lambda)$ 目标与无偏凸混合单测通过（`test_critic_credit.py`、`test_rloo.py`）。
- [x] 全仓无 `combat_survival` / `survival_readout` / `battle_survived` 残留，模型预览与参数计数测试通过（`test_model_preview.py`）。
