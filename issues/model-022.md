---
id: model-022
title: 清理批规划与内存估算、校准默认配置、完成实机验收与 ADR 同步
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-019, model-020, model-021]
parent: null
---

已发布 · 已授权实施 · 2026-12-07

完成 v8 架构的集成收尾：清理 [recipe_batching.py](../src/autospire/mlx_model/recipe_batching.py) 与 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 中所有压缩残留统计与内存估算项，校准新架构（无压缩、交互动作头、独立薄后继头、轻量 Critic）的内存估算与默认配置，跑通全量测试与实机 `--debug-validation` 审计，复跑 GPU 诊断探针核验架构收益，并沉淀新 ADR 与文档同步。[规格 A6](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- **批规划与内存估算清理与校准**：
  - 从 `RecipeDecisionWork`、`RecipeTrainingMemory`、`plan_scenes` 与 `plan_critic` 中移除 `CompressionWork`、`compression_cost`、`scene_compression`、`teacher_compression`、`critic_map_rows` 等压缩旧项。
  - 更新 `training_memory` 与 `training_memory_work`：准确计入新上下文交互动作头、独立 1 层薄后继头（`differenceWeight == 0` 时工作量为 0）及轻量可见场景 Critic 的激活与显存峰值。
- **默认配置更新**：
  - 更新 [configs/models/scene-20m-mingru-critic.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/2223a121bbebad2a0bc199330b74196a654d73ac/configs/models/scene-20m-mingru-critic.yaml)：移除 `compression`，更新 `sceneLayers: "[A-L] | M"`，设置 `embeddingNormalization: rmsnorm` 与 `noncombatMapDepth: 2`。
  - 更新 [configs/training/rloo-all-characters.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/2223a121bbebad2a0bc199330b74196a654d73ac/configs/training/rloo-all-characters.yaml)：配置 `differenceGradCap: 0.2`（配合 PCGrad），核实 24 GiB Mac 下并发/批宽/内存预算安全水位。
- **实机验证与诊断复核**：
  - 全量 `uv run --project . --locked python -m pytest -q tests/autospire` 与 `tests/kernels` 回归通过。
  - 在 24 GiB Mac 上运行实机 `autospire train --debug-validation` 短期试训（全 5 角色），核实在线与训练重算行为 logP 误差 `< 0.005`、峰值内存与吞吐健康。
  - 运行结构诊断探针验证：① 消融主干非操作数实体（`player`、`combat`、`draw`/`deck`）能显著影响策略分布；② `difference_loss` 对 `scene.final_norm` 零干扰且非战斗 `player` MSE 占比回归正常；③ Critic token 数显著缩小且关系敏感。
- **文档与 ADR 同步**：
  - 新增 `docs/adr/0011-visible-scene-interactive-policy.md` 记录 v8 架构决策，并在 [docs/adr/0008-recipe-action-and-successor-passes.md](../docs/adr/0008-recipe-action-and-successor-passes.md) 标注替代关系；同步更新 [docs/engine.md](../docs/engine.md) 中受影响的配置与架构说明。

### 验收条件

- [x] `tests/autospire` 与 `tests/kernels` 全量回归通过（`834 passed, 30 skipped`），`ruff` 零警告，代码库无残留压缩配置或死分支，且通过独立 `reviewer` 代码审查并修复全部发现（含两级归属链 `owner_tag`、FP32 连续编码、隐藏 `unknown_rooms` 批查表等）。
- [x] 实机 5 角色 2 轮 `autospire train --debug-validation` 审计通过（10/10 有效局，`123.4 决策/秒`，单轮更新 `0.94 秒`，最大行为 logP 误差 `0.000176 < 0.005`，估算峰值显存 `3.78 GiB`）。
- [x] 实机 GPU 探针确认：战斗可见 token 均值 `17.9`（原 `144.0`）、Critic token 均值 `20.3`（原 `136.1`）、主干反转翻转率 `62.5%`（原 `1.74%`）、EMA 目标 RMS 恒定 `1.0000`、PCGrad 将 `9.11×` 原始梯度比稳定截断至 `0.2000`。
- [x] [docs/adr/0011-visible-scene-interactive-policy.md](../docs/adr/0011-visible-scene-interactive-policy.md) 已创建，[ADR-0008](../docs/adr/0008-recipe-action-and-successor-passes.md) 与 [docs/engine.md](../docs/engine.md) 引用同步完成。
