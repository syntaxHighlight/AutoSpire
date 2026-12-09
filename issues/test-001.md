---
id: test-001
title: 瘦身模型与 Critic 测试并把 plan_batches 边界测试移入默认必跑套件
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [测试套件清理、去耦合与覆盖缺口补齐规格](../specs/test-suite-slimming-20261209.md)（A1）。

## 独占可写范围

- `tests/autospire/test_recipe_policy.py`
- `tests/autospire/test_recipe_choice_evidence.py`（删除，合并进 `test_recipe_steps.py`）
- `tests/autospire/test_recipe_steps.py`（新建）
- `tests/autospire/test_recipe_critic.py`
- `tests/autospire/test_recipe_batching.py`
- `tests/autospire/test_batch_planning_z3.py`

不得修改范围外文件与任何 `src/` 文件。

## 实施内容

1. **清理 `test_recipe_policy.py` 冗余/白盒断言与手写旧 API helper**：
   - 删除 4 条完全重复或纯私有属性的白盒用例：`test_recipe_scene_reads_single_summary_and_independent_successor`（L218–232）、`test_mixed_scene_batch_combines_relations_without_changing_public_tokens`（L582–603）、`test_successor_ema_maps_visible_rows_with_unit_rms_normalization`（L1064–1091，将 `rms == 1` 断言补进 L1183 的 EMA 用例中）、`test_noncombat_and_combat_apply_scene_scoped_visibility`（L1094–1120）。
   - 删除 `L251-252` 对已删字段 `residuals` / `_packed_residuals` 的负向断言。
   - 删除手写的 7 层私有串联 helper `_predict_next_rows`（L167–179）及 4 处循环 MSE 自证（L449–451、L721–736、L822–830、L935–943），改为验证行为契约（差值损失有限、不同动作产生不同后继损失/输出、目标零梯度）；将 `test_successor_extends_residuals_with_actual_choice_and_reads_entity_outputs`（L1255–1296）改为经公开 `training_batch_losses` 验证选择顺序敏感性与无序等价性。
   - 清理过度白盒耦合：去重/去私有 `_swiglu_pair_score` 公式复述（L235–282）与 `_scene_forward_packed` monkeypatch（L388–401）；将 `L285-361` 的独特场景（重复操作数 + pending choice + bfloat16）合并进 `L1798` 公开 `training_batch_losses` 批量等价用例并移除直接调 `_read_training_decisions`；移除 `L796-820`、`L839-849`、`L967-979`、`L1595-1610` 的脆弱私有调用序 monkeypatch 与重复预算断言（完整保留 `L1615-1631` 分枝 VJP 数值等价）。
2. **按职责拆分 `test_recipe_policy.py`**：
   - 新建 `tests/autospire/test_recipe_steps.py`，合并 `test_recipe_choice_evidence.py`（随后删除）与 `test_recipe_policy.py:1741-1795`（`RecipeStep.observed` 逻辑行 diff）。
   - 将 `test_recipe_policy.py:1365-1435, 1669-1695`（`training_memory_work` 与预算规划）迁入 `test_recipe_batching.py`。
   - 将 `test_recipe_policy.py:1438-1529, 1634-1666`（Critic 截断 `scene_encoder` 梯度、隐藏房间锚点与冻结历史更新）迁入 `test_recipe_critic.py`。
3. **清理 `test_recipe_critic.py`**：删除 `test_critic_rejects_zero_layers`（L191–193）及 `L241` 的 `"survival_readout.weight" not in shapes` 废止断言。
4. **补齐 `batch_planning.plan_batches` 默认必跑覆盖**：
   - 将 `test_batch_planning_z3.py:76-127` 中已硬编码期望切点、完全不依赖 Z3 的 6 个 `plan_batches` 边界用例迁入 `test_recipe_batching.py`，并补充 1 个小规模（如 `n <= 10`）无 Z3 暴力枚举 DP oracle 对拍测试；`test_batch_planning_z3.py` 仅保留可选 Z3 随机对拍用例。

## 验收

- [x] `test_recipe_choice_evidence.py` 已删除，`test_recipe_steps.py` 已创建，`test_recipe_policy.py` 无 `_predict_next_rows` 及已列 4 条重复用例（净瘦身 615 行）。
- [x] `test_recipe_batching.py` 在不装 `z3` 的默认环境下直接运行 `plan_batches` 6 边界 + 160 组暴力枚举 oracle 全部通过。
- [x] 所有改动文件在 Metal 环境下运行 `pytest` 全绿（`96 passed in 2.18s`）。
