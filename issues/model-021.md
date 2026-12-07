---
id: model-021
title: 让 Critic 复用共享可见场景视图与关系编码并修复关系盲区
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-018]
parent: null
---

已发布 · 已授权实施 · 2026-12-07

改造 [critic.py](../src/autospire/mlx_model/critic.py) 与 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 中 Critic 的输入装配，让 Critic 共享与 Actor 同源的按场景可见域、叶子折叠与双向归属绑定表征（~30–40 token），修复现行 Critic 消费 150–210 个无关系原始行导致的归属盲区与 8–10× 算力浪费。[规格 A5](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- **共享可见场景视图与关系编码**：
  - Critic 不再消费未过 `scene_encoder` 的全部 150–210 行原始 `raw` 实体，也不再在内部做无拓扑 `mean(silu(map_nodes))`。
  - 改为通过 `SceneEncoder` 编码可见场景实体，并在 `scene_encoder` 出口对 Critic 分支做 `stop_gradient`（训练同批时复用基础查表，Critic 仅通过独立投影 + 2 层 Transformer + 历史读出训练，避免与策略在 `scene_encoder` 上竞争）。
  - Critic 仅接收可见场景的 ~30–40 个关系绑定 token + 归一化历史读出 + 特权 token，大幅缩减 Critic 2 层 Transformer 序列长度与显存峰值。
- **保持完整特权输入契约**：
  - `enemy_moves` 直接锚定可见场景中的 `enemies` 行位置（战斗中全部敌人均保留）。
  - `unknown_rooms` 若引用了在当前场景（战斗或非战斗短距离视野）被裁剪的远端 `map_nodes`，仅对 `unknown_rooms.map_node_row` 实际引用的少数 `?` 房间行按需通过 `EntityRecipeEncoder` 查表锚定，既保留 100% 特权问号房语义，又不把全图 60 个地图节点重新塞进 Critic。
  - `draw_order`、`normal_definition_indices`、`elite_definition_indices` 与 `availability` 保持原有契约不变。

### 验收条件

- [x] `test_recipe_critic.py`、`test_critic_credit.py` 与 `test_critic_replay.py` 更新并通过。
- [x] 单测验证（关系盲区修复）：构造含 2 个相同敌人各带不同 `power` 的战斗场景，仅互换归属边时 Critic 价值输出产生明确差异，且 `scene_encoder` 梯度严格截断为零。
- [x] 单测与实机探针验证（远端特权锚定）：战斗下隐藏 `map_nodes` 被 `unknown_rooms` 引用时按决策批查表锚定不越界；实机全步 Critic 输入均值从原始 `136.1` 降至 `20.3` token（`p95 = 40.2`）。
- [x] `training_parameter_groups` 参数组边界与独立 Critic 信用前向（`_cohort_credit`）单测全通过，无梯度泄漏或缺失。
