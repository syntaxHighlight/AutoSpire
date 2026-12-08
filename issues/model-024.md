---
id: model-024
title: 实施分域熵正则、Logit Softcap、分域策略权重、PPO 双向裁剪与可配置多 Epoch
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-023]
---

规格见 [RL 算法 v2 规格](../specs/rl-algorithm-v2-20261208.md)。

- 在 `ModelConfig` 与 `RecipePolicy` 中加入 `logitSoftcap`，在根动作与多选前缀打分的 `log_softmax` 前对称生效，确保采样、评估与训练重评分完全一致。
- 在 `RecipePolicy._read_training_decisions` 与 `action_logp` 路径计算逐决策精确策略熵（含多选前缀），经 `training_batch_losses` 返回给 `rloo.py`。
- 在 `rloo.py` 实施分域策略规约（`episodeSum | perDecision | balancedByPhase`）、分域熵奖励（`combatEntropyWeight` / `betweenCombatEntropyWeight`）、PPO 双向比率裁剪（`ppoClipEpsilon`）、可配置 `updateEpochs`（默认 `1`），并统计分域熵、平均选择概率、`ppo_clip_fraction`、`approx_kl`。

验收：
- [x] `logitSoftcap` 在采样与训练审计下误差 `0.0001 < 0.005`（`test_recipe_policy.py` 与 5 角色 `--debug-validation` 实跑）。
- [x] 精确熵、分域熵权重与 `balancedByPhase` 梯度方向和缩放通过单测验证（`test_recipe_policy.py`、`test_rloo.py`）。
- [x] PPO 双向裁剪边界梯度与 `updateEpochs=2` 行为通过单测验证（`test_rloo.py`）。
