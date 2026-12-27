---
id: task-060
title: V4 模型架构重构：统一 StaticMoEBranch、共享条件化 ActionHead 与精简 Critic 读出
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-058, task-059]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的核心 V4 模型结构减法（US-2）：消除 4 套 FFN 引擎、4 套独立 `ActionHead` 与双域重复 Critic MLP，彻底收口 Actor/Learner/Critic 共享实现并杜绝静默退化。

## 必要上下文

- `task-058` 已清理全部 V2/后继历史分支，`task-059` 已落地新算子栈与 CUDA Fail-Fast，且 `task-056` 已给出 `torch._grouped_mm` vs 统一 L2-hot 的实测选型。
- V3 模型层三大核心结构债：
  1. `layers.py`（1,386 行）将 `Shared(256)` 物理复制 6 份拼入角色专家，造成角色专家与场景专家双类分裂（`FrozenFFN`/`FrozenSceneFFN`）并维护 4 套平行 FFN 引擎；且 `CriticHead.plan_batch` 键序未按 `(char, scene)` 排序、Critic 第 3 层 `readout` 漏传 `scene_perm_plan`/`grouped_meta` 导致静默跌回 `_mixed_character_ffn`。
  2. `action_head.py`（843 行）实例化 4 套独立 `ActionHead`，导致 Actor 侧需要 `triton_grouped_linear_by_row` 且 `fill_static_action_scene_kinds` 填 `0` 浪费 55%–80% padding GEMM，Learner 侧则跑 4 路顺序循环与 44 次逐张量刷新。
  3. `critic.py` 为 `combat`/`between` 各建一套独立 readout MLP，混批时做 `select_rows` + 双路分支 + `index_copy` 拷贝。

## 交付范围

- **统一 `StaticMoEBranch`**：
  - 删除 `Shared+Char` 物理拼合（`_fuse_ffn_parameters`）、`FrozenFFN`/`FrozenSceneFFN` 分裂与 `_mixed_character_ffn` 静默降级分支；
  - `Shared` FFN 走单次整批标准 GEMM + SwiGLU；
  - 角色专家（6）与场景专家（4）共用同一 `StaticMoEBranch(num_experts, width, hidden)` 3D 权重抽象 `[E, ...]` 与单一静态路由执行引擎（按 `task-056` 结论选用 `torch._grouped_mm` 或统一 L2-hot）；
  - 修复 `CriticHead.plan_batch` 按 `(character, scene)` 规范排序，并使 Critic 全 3 层（含第 3 层 `readout`）走同一套 `StaticMoEBranch` + 层间融合残差，严禁退化。
- **共享条件化 `ActionHead`**：
  - 以 **1 套共享 `CrossActionAttention` + 场景条件调制（Scene Embedding / FiLM）+ 4 路轻量线性输出头（按 `scene_kind` 查权重/偏置做 FP32 点积 + `logitSoftcap`）** 替换 4 套完整独立 `ActionHead`；
  - 保留 2D 角色条件标量投影 `scalar_weight[role]` 与 FP64 采样 CDF；
  - 删除 `scene_buckets`、`FrozenSceneActionHeads`、`triton_grouped_linear_by_row`、`triton_grouped_linear_swiglu_by_row` 及 `fill_static_action_scene_kinds` 的尾部 `0` 填充浪费，收敛 Actor 静态图与 Learner 动作评分路径。
- **精简 Critic 读出**：
  - 将 `readout_blocks_combat` / `readout_blocks_between` 合并为 **1 套共享 readout MLP + 2 路轻量域输出头（`combat` / `between`，各输出 `6 角色 × 4 条件 Boss 头`）**，消除混批拆分与 `index_copy`。
- **配置与只读面板同步**：
  - 新增 `configs/models/scene-l8-d256-v4.yaml`（取代旧 `scene-l8-d256-v3.yaml`），更新 `autospire model-info`、`autospire preview` 与权重刷新逻辑。

## 验收条件

- [x] `layers.py` 中 `_fuse_ffn_parameters`、双类 `FrozenFFN`/`FrozenSceneFFN` 与 `_mixed_character_ffn` 已彻底移除；Actor、Learner 与 Critic 全 3 层（含 `readout`）统一经由 `Shared` + `StaticMoEBranch` 执行，静态路由不满足前提时 Fail-Fast 抛错。
- [x] `ActionHead` 已重构为共享 `CrossActionAttention` + 场景条件调制 + 4 路轻量线性输出头，Actor CUDA Graph 与 Learner 动作前向单测及逐决策数值对齐（`max_behavior_log_probability_error <= 0.005`）通过，且移除 `triton_grouped_linear_by_row` 与 `scene_buckets`。
- [x] Critic 读出已合并为单 MLP + 2 路域输出头，4 条件 Boss 头与 A0–A9 / A10 掩码语义保持不变。
- [x] `configs/models/scene-l8-d256-v4.yaml`、`autospire model-info` 与 `autospire preview` 工作正常，公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`。

## 验证证据

- `autospire model-info`：`configs/models/scene-l8-d256-v4.yaml` 总参数 `35,135,284`（激活/角色 `12,409,369`）。
- `MoonlightOptimizer` 完整适配 3D `StaticMoEBranch` 权重并保持稀疏专家局部步数与检查点校验一致。
- `ruff check`、`ty check` 与全仓 `pytest -q tests/autospire tests/kernels`（1,286 passed, 0 failed）全部通过。
