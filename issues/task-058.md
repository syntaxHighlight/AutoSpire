---
id: task-058
title: 清除 V2 历史兼容、后继预测全链路与在线蒸馏代码
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-056, task-057]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的架构大扫除（US-1 / US-2），在 `task-056` 完成离线 Bootstrap 导出契约且 `task-057` 移除 Rust 连续性列之后，彻底清理全部历史兼容、停用后继链与在线双模型蒸馏，为 V4 洁净单栈腾出空间。

> **前置操作提醒**：进入本工单删旧代码前，确认已使用 `task-056` 导出器从需要复用的 V3/V2 检查点完成离线语料归档（如需冷启复用）。

## 必要上下文

- 当前代码库保留了大量 V3 已停用或仅服务历史 V2 教师的分支：
  - 后继链：`src/autospire/torch_model/successor.py`（420 行）、`PCGrad`、EMA Scene Teacher、`RecipeTargets`、`auxiliary` 轨迹收集、`batching.py` 显存回归 `w_succ` 列、`rloo_update.py` 差值与 PCGrad 归约、`sceneLayers` 的 `|` 分隔语法与 `differenceGradCap` 等配置项。
  - V2 兼容：`actBossHeads=3`、`domainReadouts=False`、`sceneActionHeads=False`、1D `scalar_weight`、`has_character_experts=False` / `has_scene_experts=False`、旧 V2 YAML 预设（`configs/models/*-v2.yaml`、`configs/training/*-v2.yaml`）。
  - 在线蒸馏：`src/autospire/training/distill.py`（2,074 行）、`autospire distill` CLI 入口、`configs/training/distill-v3.yaml` 与跨词表/跨招式教师投影代码。
  - 采集冗余：`native_steps.py` 非审计模式重复调用 `trajectory.logps` 复算与每步无条件调用 `sections_raw()`。

## 交付范围

- 删除 `src/autospire/torch_model/successor.py` 及全仓所有后继预测、PCGrad、EMA 场景教师、`RecipeTargets`、`auxiliary` 与 `differenceGradCap` / `differenceAnnealRounds` 等配置和指标分支。
- 删除 `src/autospire/training/distill.py`、旧 `autospire distill` CLI 绑定及 `configs/training/distill-v3.yaml`（由 `task-063` 以极简离线 Bootstrap 替代）。
- 清除配置、模型与训练入口中全部 V2 历史开关与旧 YAML 文件（仅保留单一现行 V4 契约：4 头 Critic、角色+场景专家、2D 角色条件标量、无后继头）。
- 升级检查点格式标识至 `autospire-checkpoint-v6`（移除旧版本探针与兼容分支，对齐 `AGENTS.md`）。
- 适配 `task-057` 移除列 8/9 后的 `native_frame.py` / `native_steps.py`：`DecisionRecipes.sections` 改惰性读取，非审计模式直接使用 `recorded_logps` 不再复算 `trajectory.logps`。

## 验收条件

- [x] `successor.py`、`distill.py` 与旧 V2 YAML 配置已彻底删除，全仓无残留 `SuccessorHead` / `PCGrad` / `difference_enabled` / `act_boss_heads == 3` / `scene_action_heads == False` 等死分支。
- [x] `config.py` 与 `checkpoint.py` 仅维护 `autospire-checkpoint-v6` 单一现行契约，拒绝旧检查点不走静默适配。
- [x] `native_frame.py` 与 `native_steps.py` 对齐 `task-057` 精简列布局与 `materialize_steps` 返回值，非审计模式不调用 `PyTrajectory::logps`、`sections_raw()` 按需惰性读取。
- [x] 受影响单元测试已同步清理/更新（移除已删特性测试，保留现行主线覆盖），公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire`。

## 验证证据

- `uv run --project . --locked ruff check`：All checks passed!
- `uv run --project . --locked ty check`：All checks passed!
- `uv run --project . --locked python -m pytest -q tests/autospire tests/kernels`：1,276 passed, 312 skipped, 1 deselected（0 failed）。
