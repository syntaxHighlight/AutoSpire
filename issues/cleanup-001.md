---
id: cleanup-001
title: 收束模型与内核主线路径并修复 CUDA 编译缓存与显存估算
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

规格见 [主线训练收束、遗留清理与跨机轻量化规格](../specs/mainline-training-slimming-20261208.md)（P1 / A1）。

## 目标与范围

仅改造 `src/autospire/mlx_model/`、`src/kernels/`、`src/autospire/model_console.py`、`src/autospire/config.py`（模型配置与 `ModelConfig.critic` 必填约束）及相关单测（`tests/kernels/`、`tests/autospire/` 模型/内核测试），清除主训练分支外的模型与内核死路径，并修复两处 CUDA 侧设计问题。不改动 `training/` 在线训练循环（由 `cleanup-002` 承接，但若因 `separate_critic`/`include_critic`/`critic: None` 接口收缩牵动 `rloo.py` 最小调用点则保持测试可通）。

## 实施内容

1. **删除不可达的联合 Actor+Critic 同批训练路径**：
   - 移除 `recipe_policy.py` 的 `training_batch_critic_losses`、`_training_batch` 中的 `critic_inputs` 分支、`_critic_forward` 的 `reused_*` 双源拼装、`training_memory_work` 的 `include_critic` 参数，以及 `TrainingParameterGroups.joint`。
   - 移除 `recipe_batching.py` 中 `scene()` 的内嵌 `critic_count` 路径及 `plan_scenes()` 中非 `compact` 的联合 Critic DP 分支。
2. **删除向量化打包前的非打包旧前向路径与多余张量驻留**：
   - 删除 `critic.py` 的 `CriticHead.__call__` 与 `_anchors`（统一走 `forward_packed`）。
   - 删除 `recipe_policy.py` 的 `predict_next_rows`、`_successor_tokens`、`_successor_readout`、`_scene_pack`、`_successor_targets`、`_bound_action_tokens(..., scoring=False)` 以及 `RecipePolicyDecision._packed_residuals` / `.residuals`（消除在线多选期间整批主干残差驻留）。
   - 删除 `scene_encoder.py` 的 `EncodedScenes`、`SceneEncoder.__call__` 与 `recipe_policy.py` 的 `_scene_inputs`。
3. **收束模型结构与清理死代码**：
   - 将 `ModelConfig.critic` 设为必填，删除 `critic.layers == 0` 池化 Critic 分支（同步更新 `preview.py`、`preview_parameters.py`、`model_console.py`、`training/console.py`）；禁止 `sceneLayers` 竖线右侧复用主干块（移除 `_successor_uses_actor_blocks`）；保留 `precision: bfloat16 | float32`。
   - 删除 `layers.py` 的 `token_count` 与 `PolicyAttention`（`history.py` 直接使用 `nn.MultiHeadAttention`）；删除 `scene_layout.py` 的 `combat_row`；删除 `model_console.py` 的死参数 `optimizer` 与过时 docstring；内联 `config.default_feed_forward_width`。
   - 删除 `inputs.py` 的 `_FIELD_NAMES`、`FieldAddress`、`EntityVocabulary.fields`（及 `to_json()["fields"]`），并对照 C# 配方实际发射值裁剪 `_CLOSED_VALUES` 中的历史旧协议字符串（如 `victory-binary-v1`、`scene-action-live-run-v1`、`scene-action-change-v1`、`native_power_tooltip_v1`、`24724944`、`scene-action-v2`）。
   - 将 `RecipeStep.after` 改为必填 `DecisionRecipes`，删除 `RecipeTargets.sparse_after` 及 `recipe_steps.py` / `recipe_policy.py` 中的 `observed is None` / `synthetic` 分支。
   - 清理 `mlx_model/` 仅被单测调用的批量前单条封装（`RecipePolicySample`/`sample_roots`/`prefix_distribution`/`action_logp`/`training_losses`/`__call__`/`advance_history`/`commit_history`、`HistoryEncoder.read`/`read_all`/`read_prefix_batch`/`extend_cache`/`CausalCache.bytes`/`count`、`EntityRecipeEncoder.encode_batches`/`__call__`），相关测试改为走主路径或测试内局部 helper。
4. **内核简化与 CUDA 侧修复**：
   - 移除 `src/kernels/mlx_affine_scan.py`（Metal 内核与便携回退）中的 `reset` 与 `valid` 掩码参数及 `history.py` 中对应的全 0/全 1 数组分配。
   - 移除 `src/kernels/mlx_scene_attention.py` 中未使用的 GQA `native_readout` 回退与 `mx.float16` 分支。
   - 修复 CUDA 在线采样 `mx.compile` 缓存击穿：`recipe_policy.py` 不再把变长的 `attention._static_starts` 放入 64 槽 LRU 缓存键（仅 `metal_active()` 走 compile 缓存或按静态图形状缓存）。
   - 删除 `recipe_batching.py` 与 `recipe_policy.py` 中 4 个 `*_recipe_terms` 逐项计数，改为集中式 CUDA 显存安全边际并覆盖 Critic 分桶开销。

## 验收

- [x] 确认 `mlx_model/`、`kernels/`、`model_console.py` 中无上述已列死路径与遗留分支残留。
- [x] `uv run --project . --locked python -m pytest -q tests/kernels` 全部通过（`112 passed, 1 skipped`）。
- [x] `uv run --project . --locked python -m pytest -q tests/autospire` 全部通过（`688 passed, 29 skipped`，含修复 `test_recipe_policy.py` 后复跑 `64 passed`）。
- [x] `uv run --project . --locked autospire model-info` 与 `uv run --project . --locked autospire preview` 输出正常。
