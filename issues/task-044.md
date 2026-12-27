---
id: task-044
title: 实现 V3 精悍架构（L8·D256·H4 + 4场景加性 MoE + 4套 ActionHead + 双域4头 Critic）
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-043, task-046]
parent: architecture-and-training-v3
---

# 实现 V3 精悍架构（L8·D256·H4 + 4场景加性 MoE + 4套 ActionHead + 双域4头 Critic）

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)（US-1）。

## 目标与上下文

V2 `L8·D384`（29.1M 活跃参）偏重且缺乏场景 MoE 与动作/价值输出头解耦。本工单实现 V3 `L8·D256·H4` 精悍高吞吐架构（活跃参 ~12.5M / 总参 ~36M），同时保持 V2 `L8·D384` 模型配置与权重可干净加载（供 `task-047` 加载冻结 V2 教师）。

## 修改范围

- `src/autospire/config.py`（`ModelConfig`, `SceneExpertsConfig`, `CriticConfig` 扩展）
- `src/autospire/torch_model/`（`layers.py`, `action_head.py`, `critic.py`, `sampling_policy.py`, `recipe_policy.py`, `actor_graph.py`, `static_backbone.py`, `recipe_runtime.py`, `preview.py`）
- `configs/models/scene-l8-d256-v3.yaml`（新增）
- `tests/autospire/test_v2_architecture.py`、`tests/autospire/test_recipe_policy.py`、`tests/autospire/test_recipe_critic.py`、`tests/autospire/test_cuda_graph.py`、`tests/autospire/test_model_preview.py`

## 验收条件

- [x] `ModelConfig` 支持可选 `sceneExperts`（4 场景：`combat`, `card_select`, `map`, `meta`）、`sceneActionHeads: bool`、可选无 `| I` 的 `sceneLayers`（无后继段时不构建 `SuccessorHead` 并在训练中零开销跳过），以及 `CriticConfig.actBossHeads`（3 或 4）与 `CriticConfig.domainReadouts`（`False` 或 `True`）。
- [x] `TransformerLayer` 在启用 `sceneExperts` 时执行三路加性 SwiGLU FFN（`Shared + CharacterExpert + SceneExpert`），支持训练与推理冻结权重路径及按 `(character, scene)` 切片分组计算（不产生 24 份乘积副本），并与 `actor_graph.py` 静态图路径兼容。
- [x] `sceneActionHeads=True` 时构建 4 套同构 `ActionHead`（`combat`, `card_select`, `map`, `meta`，每套含独立 `CrossActionAttention` 与评分层），按 `scene_kind` 精确分发评分，参数量仅比单头多 ~`2.0M` 且活跃参零增加。
- [x] `CriticHead` 复用共享主干并内置同构 3 层三路加性 MoE Transformer，支持 `actBossHeads=4` 与 `domainReadouts=True`（战斗 / 局外两套独立 readout，输出 `(N, 4)` 条件 Boss logits）。
- [x] 新增 `configs/models/scene-l8-d256-v3.yaml`（`L8·D256·H4`，活跃参 ~`12.5M`，总参 ~`36M`）；验证 V3 与 V2 `scene-l8-d384-v2.yaml` 均能正常构建、前反向、预览与单步/批采样，且 V2 检查点权重加载完全无回归。

## 验证入口

- `uv run ruff check src/autospire/torch_model src/autospire/config.py && uv run ty check src/autospire/torch_model src/autospire/config.py`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_v2_architecture.py tests/autospire/test_recipe_policy.py tests/autospire/test_recipe_critic.py tests/autospire/test_single_pass_critic.py tests/autospire/test_model_preview.py tests/autospire/test_cuda_graph.py`
