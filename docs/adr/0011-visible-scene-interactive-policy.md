---
id: ADR-0011
date: 2026-12-07
status: superseded
deciders: [项目维护者]
supersedes: [ADR-0008]
superseded_by: ADR-0013
---

# 按场景可见域、主干交互动作头、薄独立后继块与 Critic 共享视图（v8）

> [ADR-0013](0013-unified-route-b.md) 已取代本文的多选协议和 Critic 梯度边界。以下保留 v8 的历史决定。

## 背景与问题

在 `recipe-swiglu-rmsnorm-mingru-scene-encoder-v7`（[ADR-0008](0008-recipe-action-and-successor-passes.md)）的实机训练诊断（`round-1266`）中，发现四个结构性瓶颈：

1. **三槽预主干点积动作头引发主干读出坍缩**：动作评分和选择前缀仅读取 3 个固定全局查询并直接与编码器输出 `entity_keys` 做可加点积，导致 3 个查询跨帧余弦相似度达 `0.9239`，打乱全部 12 层主干实体输出仅翻转 `1.74%` 的战斗动作，且无法表达 `(source, target)` 之间的非可加交互。
2. **整场压缩同时制造信息瓶颈与多余计算**：原始 150–210 实体行中约 84% 来自叶子属性（`parameters`、`intents`、`upgrade_previews`）和当前场景无关的全局行（战斗中的 `map_nodes` 和永久 `deck`）；用 2 层压缩 Transformer 压缩牌堆和地图既压掉了手牌/牌堆与敌人细节，又额外消耗算力。
3. **无尺度关系聚合、共享 `final_norm` 与静态 `differenceWeight` 引发梯度冲突**：未归一化的关系求和推高非战斗 `player` 目标 RMS 至 `2.51`，撞上与策略头共享的 `scene.final_norm` 上界；静态加权后继梯度在共享主干末层与策略梯度形成约 40° 偏转（甚至在早期轮次达到策略梯度范数的 9 倍以上）。
4. **Critic 未共享场景关系结构且吃入 150+ 原始无边行**：Critic 直接读取原始无边实体行并平均池化全部地图节点，缺乏敌人-Buff、卡牌-参数与地图拓扑绑定。

## 决定与理由

1. **按场景可见域裁剪与全场景统一叶子折叠（替代 `compression`）**
   - 删除 2 层场景压缩 Transformer、`compression` 配置字段以及 `target_piles` / `map_reads`。
   - 战斗场景隐藏 `map_nodes` 与永久 `deck`，完整保留活牌堆（`hand`/`draw`/`discard`/`exhaust`）、敌人、能力、药水、遗物、充能球与宠物；地图旅行场景保留全部可达 `map_nodes`；其余非战斗场景保留永久 `deck` 与 `noncombatMapDepth`（默认 `2`，可设为 `0` 隐藏）跳前方可达地图节点。
   - 所有场景统一通过度归一化（`1 / sqrt(deg)`）和有界位置调制（`pos / (1 + pos)`）将单归属、非动作操作数的叶子属性（含 `intent`、`parameter`、`upgrade_preview` 等 10 类）自底向上折叠进宿主实体行；`power`/`orb`/`relic`/`potion`/`pet` 保持独立 token，通过确定性局部正弦 `owner_tag` + 双向度归一化 `_relate` 绑定归属，可见 `map_child` 子图执行多跳双向度归一化图传播，并在编码器出口统一接 `output_norm`（`RMSNorm`）。
   - `embeddingNormalization` 默认设为 `"rmsnorm"`。实机测量战斗可见 token 均值降至 ~18（`p95 = 24`），非战斗 ~21，地图旅行 ~63，彻底避免无损压缩瓶颈。

2. **单摘要槽 + 主干后 2 层 SwiGLU 交互动作头与历史出口归一化**
   - 场景首部从 3 个固定动作查询精简为 1 个 `scene_summary` 槽；`HistoryEncoder` 出口无条件执行 `RMSNorm + Linear` 投影。
   - 动作根与柯里化选择前缀均直接读取主干最终归一化输出 `H = scene.final_norm(base)` 上的实体上下文表征与 `h_summary`（仅战斗 `target_preview` 辅助行继续读取 `preview_keys`），经 2 层 SwiGLU MLP 评分；选择前缀引入专用 `choice_bounds: Linear(3, width, bias=False)` 编码 `(log1p(min), log1p(max), log1p(picked))`。
   - 强迫所有非操作数全局上下文（玩家血量/能量、意图、牌堆、遗物、Buff）经 12 层主干进入动作与选择决策，并支持非可加 `(source, target)` 交互。

3. **独立 1 层薄后继块、单位 RMS 目标归一化与主干边界非对称 PCGrad**
   - 默认调度更新为 `sceneLayers: "[A-L] | M"`：`M` 为独立 1 层 `successor_blocks`，配独立 `successor_norm` 和 `successor_out`，完全不共享 `scene.final_norm`。后继动作条件行严格读取主干输出 `base`（不绕过主干边界）。
   - `RecipeStep` 仅对前后态均可见的行计算后继监督，脱离梯度的 EMA 目标在计算 MSE 前做无参逐行单位 RMS 归一化（目标 RMS 恒为 `1.0`），彻底消除目标尺度漂移。
   - 在共享主干出口 `H` 处通过单次 `mx.value_and_grad` 内的 `@mx.custom_function` `_pcgrad_split` 实现 **非对称 PCGrad + 相对梯度范数截断**（`differenceGradCap`，默认 `0.2`）：保护主干及上游共享参数（`entities`/`scene_encoder`/`history`/`scene_summary`/`scene.blocks`）；若后继梯度与策略梯度内积为负，仅投影剔除后继梯度的冲突分量，并将有效辅助梯度范数限制在 `cap * ||g_pol||` 以内（无策略信号时辅助梯度不推动主干，仅更新独立后继头与共享动作符号嵌入）。`differenceGradCap: 0` 直接跳过后继前向与 EMA 推进。同步输出 `difference_grad_cos`、`difference_grad_conflict_fraction`、`difference_grad_raw_ratio` 与 `difference_grad_effective_ratio` 遥测。

4. **Critic 复用可见关系编码视图并截断梯度**
   - Critic 直接复用当前决策经 `SceneEncoder` 编码后的可见场景 token（在 `scene_encoder` 出口施加 `mx.stop_gradient`，防止价值回归扰动策略表征），输入 token 均值从 ~136 降至 ~20，同时获得完整的叶子折叠、双向归属绑定和地图图结构。
   - 保留全部特权列（真实抽牌顺序、普通/精英遭遇前缀、敌招、问号房）；战斗中被隐藏的 `unknown_rooms` 地图节点锚点按需查表 `EntityRecipeEncoder` 生成。

5. **契约与架构身份**
   - 架构身份升级为 `recipe-swiglu-rmsnorm-mingru-visible-scene-v8`。遵循当前开发阶段兼容策略，不保留 v7 压缩配置、适配层或旧检查点迁移分支。

## 考虑过的备选

- **保留压缩 Transformer 仅调大压缩宽度**：仍会在进入主干前截断手牌/敌人/Buff 与牌堆的细粒度交互，且继续承担额外的压缩前向与反传开销。
- **使用对称多任务平衡算法（GradNorm / FAMO / Uncertainty Weighting）替代非对称 PCGrad**：RL 策略损失非单调且方差大，对称方法会将辅助任务与策略任务等同视之甚至反向压制策略梯度；非对称 PCGrad + 相对范数截断天然以策略为主任务，保证零负内积干扰且开销为零额外主干反传。
- **将 `power`/`orb`/`relic`/`potion`/`pet` 全部折叠进宿主**：与 `intent`/`parameter` 等低信息叶子不同，能力/遗物/药水/充能球自身常有参数并参与全局组合逻辑，保留独立 token 并用 `owner_tag` + 双向归一化关系绑定在表达力与 token 预算之间取得更好平衡。

## 后果与代价

- 检查点架构身份变更（`v7` → `v8`），旧实验与检查点不可续训，需在新实验目录启动。
- 地图旅行决策的可见 token 数高于战斗场景（实机均值 ~63 vs ~18），但地图旅行仅占整局决策的极小比例（<5%），且总更新耗时与内存峰值反而显著低于带 2 层压缩器的 v7。

## 相关文档

- 规格：[visible-scene-interactive-policy-20261207.md](../../specs/visible-scene-interactive-policy-20261207.md)
- 模型实现：[recipe_policy.py](../../src/autospire/mlx_model/recipe_policy.py) · [scene_layout.py](../../src/autospire/representation/scene_layout.py) · [scene_encoder.py](../../src/autospire/mlx_model/scene_encoder.py) · [critic.py](../../src/autospire/mlx_model/critic.py)
- 默认配置：[scene-l12-d256.yaml](../../configs/models/scene-l12-d256.yaml)
