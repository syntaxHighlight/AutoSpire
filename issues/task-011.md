---
id: task-011
title: 4 层 Critic 特权输入展开、隐藏地图节点与 3 头读出重构
status: done
depends_on: [task-009, task-010]
category: enhancement
---

# 目标

按 [specs/model-architecture-v2.md](../specs/model-architecture-v2.md) 取消 4 层 Critic 特权记录的 1-token mean-pool、逐条展开并接入剩余隐藏 `map_node` 行，将 `CriticHead.readout` 精简为 3 个条件分幕 Boss logits `[N, 3]` 并移除 HL-Gauss 与旧辅助头代码。

# 修改边界

- `vendor/spire-sim/spire_native/src/training/static_pack.rs`（`plan_critic_anchors_indices`）
- `vendor/spire-sim/spire_native/src/py_ext.rs`（`plan_critic_anchors_native`）
- `src/autospire/critic_inputs.py`、`src/autospire/representation/{packing.py,preview.py}`
- `src/autospire/torch_model/{critic.py,recipe_policy.py}`
- `src/autospire/config.py`（`CriticConfig` 清理）
- `configs/models/scene-l16-d384-a100.yaml`（移除 `hlGaussSigmaRatio`）
- `tests/autospire/{test_recipe_critic.py,test_model_preview.py,test_bf16_projections.py}`

# 验收条件

- [x] `MA-3`：特权记录与 `HIDDEN_MAP_NODE` 逐条展开，`CriticHead` 输出 `[N, 3]`，HL-Gauss 死代码已移除
- [x] 重建 `_spire_native.so` 且 `build_campaign.py --test` 全绿
