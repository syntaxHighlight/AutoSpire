---
id: task-046
title: 实现双环自适应 LR、动态熵地板、全专家优化器契约（含 task-033）与超参精简
status: todo
category: enhancement
triage: ready-for-agent
depends_on: []
parent: architecture-and-training-v3
---

# 实现双环自适应 LR、动态熵地板、全专家优化器契约（含 task-033）与超参精简

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)（US-4），同时合并落地挂起工单 [task-033.md](task-033.md)（`#05`）。

## 目标与上下文

V2 后期恒定学习率（`0.00075`）与固定高目标熵（`0.42/0.35`）导致贪心评估在平台期剧烈震荡；`optimizing.py` 仅按角色存单布尔活跃位会在单侧专家更新时阻断检查点恢复（`task-033`）；配置字段偏多。本工单统一实现双环自适应学习率、联动动态熵地板、按 `(branch, group, name)` 追踪的专家优化器状态，并精简训练配置面。

## 修改范围

- `src/autospire/training/adaptive_lr.py`（新增）
- `src/autospire/training/adaptive_entropy.py`
- `src/autospire/training/optimizing.py`
- `src/autospire/training/checkpoint.py`（`AdaptiveLrState` 等状态持久化）
- `src/autospire/config.py`（`TrainingConfig`, `OptimizerConfig`, `AdaptiveEntropyConfig`, `RLOOOptions`）
- `configs/training/base.yaml`、`configs/training/rloo-64x4-g4-v3.yaml`（新增）
- `tests/autospire/test_adaptive_entropy.py`、`tests/autospire/test_optimizing.py`、`tests/autospire/test_checkpoint.py`、`tests/autospire/test_config.py`

## 验收条件

- [ ] 新增 `AdaptiveLrState`（可 JSON 持久化进 `checkpoint.json`）：
  - 内环：按 `approx_kl` EMA 对比 `desired_kl`（默认 `0.004`，容忍带 `[0.5x, 2.0x]`）温和调节 `lr_scale`（`×0.90` / `×1.05`，受 `[min_ratio, lr_cap]` 约束）；
  - 外环：按留出评估综合胜率检测平台（默认 `patience=5`, `min_delta=0.005`），任一角色课程晋升时重置计数；触发平台时 `lr_cap *= 0.70`、`desired_kl *= 0.75`（下限 `0.15`）。
- [ ] `AdaptiveEntropyConfig` 与 `AdaptiveEntropyState` 支持范围目标（默认战斗 `(0.40, 0.22)`、局外 `(0.35, 0.20)`，亦兼容单浮点配置），按外环 `lr_cap` 进度平滑插值当前熵地板，并将 `COMBAT_ALPHA_MIN` / `BETWEEN_COMBAT_ALPHA_MIN` 放宽至 `1e-4` / `2e-4`。
- [ ] 合并完成 `task-033`：`MoonlightOptimizer` 按 `(branch, expert_group, expert_name)`（覆盖 Actor/Critic 下的 `character_experts` 与 `scene_experts`）保存和严格校验活跃状态与局部步数；新增跨轮单侧专家激活后保存恢复等价回归测试。
- [ ] `TrainingConfig` 支持 `adaptiveLr`、`pureVictory`、可选 `criticLambda`/`combatLambda`（省略时走步数自适应）；新增精简主力配置 `configs/training/rloo-64x4-g4-v3.yaml`（仅暴露 ~7 个核心算法旋钮，不改动既有 `rloo-64x4-g4-v2.yaml` 兼容性）。

## 验证入口

- `uv run ruff check src/autospire tests/autospire && uv run ty check src/autospire/config.py src/autospire/training/adaptive_lr.py src/autospire/training/adaptive_entropy.py src/autospire/training/optimizing.py src/autospire/training/checkpoint.py`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_adaptive_entropy.py tests/autospire/test_optimizing.py tests/autospire/test_checkpoint.py tests/autospire/test_config.py`
