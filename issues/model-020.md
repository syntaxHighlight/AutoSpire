---
id: model-020
title: 解耦独立 1 层薄后继预测头并归一化 EMA 目标与可见监督行
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-018, model-019]
parent: null
---

已发布 · 已授权实施 · 2026-12-07

重构 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 与 [rloo.py](../src/autospire/training/rloo.py) 中的后继（差分）预测分支，消除现行共享 `I-L` 4 层与 `scene.final_norm` 导致的 75% 非战斗 `player` 范数失配与 Moonlight Muon 末层 40° 方向偏转，同时通过 1 层薄预测头强迫 12 层主干输出具备动力学因果结构。[规格 A4](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- **独立薄后继头与解耦输出**：
  - 默认调度改为 `sceneLayers: "[A-L] | M"`（12 层主干 `A-L` 全共享场景理解，后继使用独立 1 层薄块 `M`，不与策略共享末层权重）。
  - 为后继预测增加独立的 `successor_norm: nn.RMSNorm(width)` 与 `successor_out: nn.Linear(width, width)`，彻底停止复用策略的 `scene.final_norm`。
  - 后继前向以主干 `A-L` 输出的残差流为基础，追加实际执行的动作操作、带角色操作数（使用当前步上下文表征或对应编码）与选中实体标记，保持任意采样动作条件化与 `predict_next_rows` rollout 接口可用。
- **可见监督行过滤与去除 `target_piles`**：
  - 依据 `model-017` 的按场景可见域，过滤 `step.targets.before_rows` 与 `step.targets.removed_rows`，仅监督当前场景中保留的可见行（`scene.row_position(row) >= 0`），同步对齐对应 `target_rows` 并在 `after_scene` 仅构造这些目标行所需的子图编码，避免隐藏的 `map_nodes`/`deck` 触发断言失败。
- **归一化 EMA 目标与损失**：
  - EMA 编码器（`entities + scene_encoder`，无压缩 Transformer）在自动微分图外生成 detached 后继目标，并对目标向量（含 `removed` 符号）逐行做无参 `RMSNorm`（或等尺度单位 RMS 规范化），后继损失为 `successor_out` 与归一化目标之间的 MSE，彻底杜绝任何分区的范数上限失配。
- **主干出口 `H` 边界的非对称 PCGrad + 相对梯度范数上限截断**：
  - 在 [rloo.py](../src/autospire/training/rloo.py) 与 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 中使用 MLX 原生 `mx.vjp` 于 12 层主干出口 `H` 拆分为两阶段反传：先分别求动作头与 1 层薄后继头关于 `H` 的精确梯度 `g_pol` 与 `g_diff`（独立头 `M` 自身按原始 `L_diff` 满强度更新）；
  - 当 `⟨g_diff, g_pol⟩ < 0` 时仅对 `g_diff` 执行非对称 PCGrad 投影去除冲突分量，再按 `min(1, differenceGradCap * ||g_pol|| / (||g_diff^⊥|| + ε))` 截断上限（默认 `differenceGradCap: 0.2`；当微批无策略信号 `||g_pol|| == 0` 时仅更新独立头 `M`，不向主干回传），合成 `g_H` 后送入 12 层主干做唯一一次 `trunk_vjp`；
  - 当 `differenceGradCap == 0` 或 `differenceWeight == 0` 时，训练更新与批规划完全跳过后继前向、EMA 目标计算与 EMA 参数推进；每轮记录 `diff_grad_cos`、`diff_grad_conflict_frac`、`diff_grad_raw_ratio` 与 `diff_grad_eff_ratio` 供 Trackio 观测。

### 验收条件

- [x] `test_recipe_policy.py` 与 `test_rloo.py` 更新并通过。
- [x] 梯度隔离与 PCGrad 单测验证：`sceneLayers: "[A-L] | M"` 下纯 `difference_loss` 对 `scene.final_norm` 零梯度；`_pcgrad_split` 单次反传严格满足 `⟨g_eff, g_pol⟩ ≥ 0` 与 `||g_eff|| ≤ differenceGradCap * ||g_pol||`；无策略信号微批不向主干回传而独立头 `M` 正常更新；实机第 1 轮自动截断 `9.11×` 原始梯度比至 `0.2000` 并输出全部 4 项 PCGrad 遥测。
- [x] 单测与实机探针验证：可见行过滤在战斗（隐藏 `map_nodes`/`deck`）与跨场景切换时无断言失败；60 步实机 EMA 归一化目标 RMS 均值 `1.00000`（范围 `[0.99984, 1.00000]`）。
- [x] 单测验证：`differenceGradCap: 0.0`（或 `differenceWeight: 0.0`）时跳过后继前向、EMA 初始化与 EMA 参数推进，策略与历史更新正常完成。
