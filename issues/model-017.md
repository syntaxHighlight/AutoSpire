---
id: model-017
title: 按场景可见域裁剪与全场景统一叶子折叠并移除场景压缩配置
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

已发布 · 已授权实施 · 2026-12-07

重构 [scene_layout.py](../src/autospire/mlx_model/scene_layout.py)、[recipe_steps.py](../src/autospire/mlx_model/recipe_steps.py) 与 [config.py](../src/autospire/config.py)，以“按场景划分可见域 + 全场景统一叶子属性折叠”取代旧的 2 层场景压缩方案，并直接移除 `compression` 配置与 `target_piles` 契约（不保留旧格式兼容）。[规格 A1](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- 升级 `RECIPE_MODEL_ARCHITECTURE` 至 `recipe-swiglu-rmsnorm-mingru-visible-scene-v8`，从 `ModelConfig` 中移除 `SceneCompressionConfig` / `compression` 字段，新增可选整数 `noncombatMapDepth`（`≥ 0`，默认 `2`），将 `embeddingNormalization` 在默认模型配置中设为 `rmsnorm`。
- 全场景统一折叠纯叶子属性（`parameter`、`upgrade_preview`、`unupgraded_preview`、`transform_preview`、`enchantment`、`enchantment_preview`、`affliction`、`card_effects`、`intent`、`held_card`、`hover_card` 及其他非操作数低信息量附属行）到所属实体，修复现行非战斗下商店/奖励 `offer` 未折叠叶子导致 token 膨胀的问题；战斗 `target_damage`/`preview_target`/`target_highlight` 保持仅用于动作分支。
- 按场景裁剪无关区块：
  - 战斗（含 `combat` 区块，含战斗内选择）：隐藏 `map_nodes` 与永久 `deck`（保留 `hand`、`draw`、`discard`、`exhaust`、`enemies`、`player`、`combat`、`boss`、`relics`、`potions`、`powers`、`orbs` 等；合法动作若显式引用某行则按 `operands` 兜底保留）。
  - 地图选路（`operands ∩ map_nodes` 非空）：保留从当前位置沿 `map_child` 可达的全部 `map_nodes`（`origin is None` 时从入度为 0 的起始层出发）与完整 `deck`。
  - 其他非战斗场景（奖励、选牌、商店、篝火、事件）：保留完整 `deck`，仅保留沿 `map_child` 距离 `≤ noncombatMapDepth` 跳（默认 `2`、`0` 则完全隐藏）的短距离可达 `map_nodes`（`origin is None` 时取底层入度为 0 节点起对应层数，不倾倒全图 60 节点）。
- 移除 `SceneLayout`/`SceneEncoding` 中的 `piles`、`map_reads`、`CompressionWork`、`PILE_QUERIES`、`MAP_QUERIES`，移除 `RecipeStep.target_piles`；在 `SceneEncoding` 中显式记录保留实体的宿主-附属边、地图图边（含拓扑深度或反向传播顺序）供下游编码器与 Critic 复用。

### 验收条件

- [x] `config.py` 移除 `compression` 相关校验与序列化并升级架构 ID；`test_config.py` 更新并通过。
- [x] `test_scene_layout.py` 与 `test_recipe_choice_evidence.py` 覆盖战斗、战斗内选牌、地图选路（含 `origin is None`）、奖励、商店与事件六类场景：验证可见域裁剪、全场景叶子折叠、合法动作操作数/多选候选全可定位，以及 `target_piles` 与 `CompressionWork` 已彻底清理（含两级归属链 `player -> pet -> power` 与隐藏宿主孤儿行传播测试）。
- [x] 在实机多角色抽样帧上核实：战斗场景无 `map_nodes`/永久 `deck`，平均可见 token `17.9`（`p95 = 24.0`，原始均值 `144.0`）；非战斗其他场景均值 `20.5`（`p95 = 45.4`）；地图选路均值 `62.6`（`p95 = 78.0`）。
