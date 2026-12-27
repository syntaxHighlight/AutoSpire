---
id: ADR-0002
date: 2026-12-24
status: accepted
deciders: [项目维护者]
---

# 无状态纯马尔可夫配方策略、Rust SSOT 场景策略与独立薄后继块

## 状态

已采纳（v1.0.0 主线契约）。

## 背景与问题

牌组构筑类 Roguelike 的原始公开状态包含大量低信息叶子属性（意图、参数、伤害预览）与后期膨胀的冷态牌堆（抽牌/弃牌/消耗堆与永久牌组）。若将全部实体平铺送入多层 Transformer，会在主干中引发严重的 $O(N^2)$ 注意力开销；若在策略侧引入跨步递归状态，则会耦合在线采样与离线重算的批次切分、增加显存规划与数值对齐复杂度。此外，直接将辅助后继监督与策略梯度静态加权，容易在共享主干出口产生梯度冲突并压制策略更新。

## 决定

1. **无状态纯马尔可夫公开表示**：将跨房间的确定性公开运行状态（生命、金币、遗物状态、全幕静态地图反向 DP 摘要 `map_summary` 与多选上下文等）直接作为每步观察特征发布。策略与 Critic 均基于当前步公开/特权状态直接前向，彻底消除跨步递归状态维护与在线/离线时序偏移。
2. **Rust SSOT 场景策略与冷态牌堆池化**：由 Rust Schema SSOT（[`spire_native`](../../vendor/spire-sim/spire_native/src/training/) 中的 `scene_policy`）统一声明战斗/非战斗隐藏区块与冷池分组，模型配置通过 `noncombatMapDepth`（默认 `5`）控制非战斗地图前瞻深度（历史 `sceneVisibility` 模型键已废除）。战斗中将 `draw_pile`/`discard_pile`/`exhaust_pile` 经 1 层 Cross-Attention 池化为每堆 4 个固定摘要槽（`cold_pool_slots = 4`），非战斗将 `run_memory` 折入 4 个冷池槽；任何被当前合法动作操作数引用的实体自动提升为 `hot` token 保留精确行地址。
3. **1 层叶子折叠 + 交互动作头 + 角色 MoE**：对 `effect`、`intent`、`parameter`、`previous_intent` 与 `target_damage` 做 1 层度归一化叶子折叠并辅以有向分类型关系绑定；主干采用 Pre-RMSNorm + SwiGLU 与后段角色 MoE；动作头读取主干归一化输出 `H` 与单槽 `scene_summary`，经 2 层 SwiGLU 与零初始化残差 `CrossActionAttention` 评分，采样采用 FP64 CDF。
4. **独立薄后继块与主干出口非对称 PCGrad**：通过 `sceneLayers`（如 `"[A-L] | M"`）将主干与独立 1 层薄后继块隔离，后继目标采用 EMA 场景编码器的逐行单位 RMS 归一化输出；在主干出口对后继梯度相对策略梯度施加非对称 PCGrad 与相对范数截断（`differenceGradCap = 0.2`）。

## 备选方案与拒绝理由

- **将全部原始实体直接送入主干**：后期冷态牌堆与叶子属性导致 token 数暴涨，显著拉低 CUDA Graph 吞吐与显存效率。
- **使用对称多任务平衡（如 GradNorm）协调后继与策略梯度**：RL 策略损失非单调且方差大，对称方法会反向压制主任务策略梯度；非对称 PCGrad 保证零负内积干扰且无额外主干反传。

## 影响与约束

- 无状态设计使单步采样天然适配固定容量 BF16 CUDA Graph 桶（`4..64`，按需 `128`），显著简化 Lag-1 流水线与显存预算规划。
- 策略依赖 Rust 发布的完整公开运行态；新增跨房公开机制时须同步纳入原生公开帧与 `SceneSchema`。
- **与后续 ADR 的演进关系**：[ADR-0004](0004-v3-scene-moe-and-distillation.md) 在本无状态马尔可夫表示与冷池压缩基础上叠加了三路场景 MoE 并将后继头设为默认关闭；[ADR-0005](0005-v4-simplified-architecture.md) 进一步彻底移除后继预测全链（`SuccessorHead` / `PCGrad` / EMA / Rust `Proof`），并将角色与场景 MoE 统一为 `StaticMoEBranch`、动作头收敛为共享条件化 `ActionHead`。
