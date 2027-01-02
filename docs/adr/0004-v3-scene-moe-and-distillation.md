---
id: ADR-0004
date: 2026-12-27
status: superseded
deciders: [项目维护者]
supersedes: [ADR-0003]
superseded_by: ADR-0005
---

# AutoSpire V3：精悍高吞吐场景 MoE、确定性后果特征、4 头 A10 自适应训练与独立蒸馏

## 状态

已采纳（V3 演进契约，承接并演进 [ADR-0002](0002-stateless-markov-recipe-policy.md) 与 [ADR-0003](0003-rloo-combat-gae-and-privileged-critic.md)）。

## 背景与问题

V2 主力模型（`L8·D384·H6`，活跃参数 ~29.2M / 总参 ~73.5M）在全 6 角色 A9 训练中暴露出五个限制高进阶突破与吞吐扩展的瓶颈：

1. **单模型过重限制有效决策吞吐**：全 6 角色共享训练预算时，高活跃参数量拉低单卡采样与更新吞吐，导致单角色累计决策量不足以支撑 A10 稳定高胜率。
2. **战斗与局外共用 FFN、动作头与 Critic 读出**：约四分之三的战斗算术梯度与四分之一的局外构筑/选路/经济梯度持续竞争同一角色专家与同一输出头容量。
3. **策略被迫心算确定性游戏后果**：模型需要从牌面文本、Buff 与意图自行心算伤害、破甲、击杀与结束回合承伤，浪费有限主干深度。
4. **A10 双 Boss 奖励盲区、非平稳漂移与固定 GAE 尺度**：3 头 Critic 未区分 A10 三幕第一与第二首领；未进入 `state_value` 的 `efficiency_penalty` 引入系统性价值偏差；随滑动通关率漂移的动态权重破坏回报平稳性；固定 $\lambda = 0.985$ 无法同时适配不同角色与进阶的单幕/单战步数尺度。
5. **后期超参僵化与架构迁移冷启动成本**：恒定学习率与固定高目标熵在评估平台期造成贪心胜率抖动；切换新模型架构若从零冷启动需耗费大量采样轮次重新跨越基础关卡。

## 决定

1. **精悍高吞吐 `L8·D256·H4` 架构与三路加性 MoE**（`configs/models/scene-l8-d256-v3.yaml`，已于 V4 退役）：
   - 主干收紧至 `width = 256, heads = 4`（每头 64 维匹配 Triton `BLOCK_D = 64`），8 层 Actor Transformer + 3 层共享主干特权 Critic Transformer（总参 ~38.9M、活跃参 ~13.6M，较 V2 活跃参缩小约 `2.1×`）。
   - 全层 Actor（8 层）与 Critic（3 层）FFN 采用三路加性 MoE：`Shared(256) + Character(384 × 6) + Scene(256 × 4)`（活跃前馈宽 `896`），由引擎确定性路由 4 类场景：`0=combat`（含战内选牌）、`1=card_select`（局外抓牌/删牌/升级/变换/水晶球选牌）、`2=map`、`3=meta`（商店/篝火/事件/非选牌奖励确认）。
   - **4 套同构 `ActionHead`**（`sceneActionHeads: true`）与 4 类场景一一对应，各含独立 `CrossActionAttention`、评分层及按操作数角色独立的 2D 标量投影 `scalar_weight[role]`（解决同一动作上多标量确定性后果的求和塌缩；V2 `sceneActionHeads: false` 保留 1D 标量权重仅作冻结教师只读兼容）；Critic 启用**双域读出头**（`domainReadouts: true`，区分 `combat` / `between_combat`）。
   - `sceneLayers` 的 `| <layers>` 后继预测段变为可选，V3 默认关闭（`"[A-H]"`，零额外开销），同时保留 `SuccessorHead` 实现供无教师冷启场景显式开启。
2. **公开引擎确定性后果特征与特权 Critic 精简**：
   - Rust `spire-sim` 在每步原生帧确定性发布 `scene_kind`（4 类）、`PLAY_CARD` 候选动作精确后果（伤害/破甲/击杀/AOE/格挡/回费/抽牌/自伤回血）、`END_TURN` 承伤与致死预览以及局外牌库/路径摘要；实机 Bridge 缺失字段平滑按 `Absent` 退化，不泄露任何隐藏信息。
   - 特权 Critic 将 `hidden_map` 裁剪为本幕剩余可达节点，补充抽牌堆下回合必抽标记（`next_turn_draw`）与问号房事件定义 ID（`event_definition_index`），并透出 A10 双 Boss 4 元终局结果。
3. **4 头 A10 平稳奖励与严格因果步数自适应 GAE**：
   - Critic 与回报升级为 **4 条件 Boss 通关概率头 `(q1, q2, q3, q4)`**（`critic.actBossHeads: 4`）：A0–A9 自动掩码 `q4`；A10 区分三幕第一 Boss（`q3`）与第二 Boss/通关（`q4`）。训练入口仅允许 4 头模型（历史 3 头模型仅保留只读推理与冻结教师加载）。
   - 移除主线 `efficiency_penalty`（默认 `0.0`）与非平稳动态通关率重加权（彻底删除 `act_clear_rates` 与 `floor_anneal_threshold`），改用平稳里程碑权重（A0–A9 有效前 3 头 `(0.03, 0.07, 0.90)`，A10 为 `(0.03, 0.07, 0.18, 0.72)`，`floor_scale = 0.02`），保证 `state_value` 在终局与 `terminal_return` 严格同构；启用 `pureVictory: true`（`floor_scale = 0.0`）时全过程与终局完全无偏。
   - 省略 `criticLambda` / `combatLambda` 时默认固定 `0.985`，显式数值配置原样生效；显式设为 `null` 时，按 `(character, ascension)` 滚动维护已完成幕非战斗步数 EMA（`actMacroStepsEma`）与单场战斗步数 EMA（`battleStepsEma`），在提交侧（Phase A）严格使用第 $r-1$ 轮已提交冻结值因果计算 $\lambda_{\text{critic}} = \operatorname{clip}(0.5^{1/\max(H_{\text{act}}, 1)}, 0.92, 0.995)$ 与 $\lambda_{\text{combat}} = \operatorname{clip}(0.5^{1/\max(2 H_{\text{battle}}, 1)}, 0.92, 0.995)$。
4. **双环自适应学习率、联动动态熵地板与多专家优化器状态**：
   - **内环（KL 稳态）**：跟踪 `approx_kl` EMA（默认 `desiredKl = 0.004`），在超出 `[0.5, 2.0] × desiredKl` 带宽时按 `scaleUp = 1.05` / `scaleDown = 0.90` 动态调整 `lr_scale`（夹紧在 `[minLrRatio, min(lrCap, maxLrRatio)]`）。
   - **外环（评估平台降温）**：跟踪留出评估平均胜率，连续 `plateauPatience = 5` 次未超出 `plateauMinDelta = 0.005` 时同步衰减 `lr_cap *= 0.70` 与 `desired_kl *= 0.75`；触发课程晋升（`promoted = True`）时自动重置平台计数与最佳基准。
   - **联动动态熵地板**：`adaptiveEntropy` 支持 `[start, min]` 区间（默认战斗 `[0.40, 0.22]`、非战斗 `[0.35, 0.20]`），随外环 `cooldown_progress` 从探索地板平滑滑向精调地板，并放松最小对偶系数下限。
   - **多专家优化器检查点契约**：按 `(branch, expert_group, expert_name)` 精确保存、恢复与校验角色专家与场景专家的活跃优化器状态与局部步数（关闭 `task-033`），消除稀疏激活场景下的校验漂移。
5. **独立在线蒸馏（`autospire distill`）与无损 RL 接力（`--init-from`）**：
   - 独立命令 `autospire distill` 仅以只读方式加载冻结教师的 `checkpoint.json` + `model.pt`（不读 `optimizer.pt`），支持跨词表、跨动作角色与跨架构投影（如 V2 `L8·D384` 教师蒸馏至 V3 `L8·D256` 学生），在同一批原生帧上免二次模拟产出软标签。
   - 训练分两阶段：默认蒸馏课程上限为 `A9`（A0–A9 下 V2 `q3` 与 V3 `q3` 均表示整局胜利、事件严格等价）；前 `teacher_rollout_rounds`（默认 32 轮）由冻结教师采集（`teacher_rollout`），随后切换为学生 DAgger（`student_dagger`），联合优化按 `combatPolicyShare` 均衡的 Forward-KL 策略损失与按幕掩码的 Critic 软 BCE（3 头教师遇 A10 步自动同时屏蔽 `q3` 与 `q4`，杜绝跨事件监督），复用 RL 原子提交与原生帧解包原语，保存继承教师进阶（清空评估历史与采样计数器、标注 `experimentKind: "distill"`）的标准 `autospire-checkpoint-v5`。
   - 后续 RL 实验通过 `autospire train <exp> --init-from <distilled>` 载入学生权重与课程状态，以全新 RL 优化器从第 0 轮启动。

## 备选方案与拒绝理由

- **在 V2 上继续加宽加深（如 `L12·D512`）**：单步计算开销过大，限制单位 GPU 小时内的决策样本量，且无法缓解战斗/局外梯度互挤。
- **使用学习型 Soft-Router MoE 替代确定性场景路由**：角色与 4 类场景在引擎边界天然已知且无歧义，确定性路由零负载不均、零路由抖动，并可直接编译进静态分桶与 CUDA Graph。
- **在 RL 训练循环内混入在线教师正则项（KL-to-Teacher）**：同时常驻教师与学生并耦合优化器超参会拖累长期 RL 吞吐且难以复用同一蒸馏基座；拆分为独立 `distill` 实验 + `--init-from` 接力使蒸馏产物一次生成、多次 RL 实验复用。

## 影响与约束

- **兼容边界**：V3 现行 RL 检查点按 `(branch, expert_group, expert_name)` 严格校验多专家优化器状态，不兼容旧版 `optimizer.pt`；但显式保留只读加载 V2 `checkpoint.json` + `model.pt` 作为 `autospire distill` 冻结教师的能力（通过干净的配置字段默认值实现）。
- **观测与面板**：`run_metrics.py` 与 `configs/dashboard.json` 同步收录自适应学习率（`opt/lr_scale`、`opt/lr_cap`、`opt/desired_kl`）、动态熵目标（`signal/combat_entropy_target`、`signal/between_combat_entropy_target`）、A10 第四头 Critic（`critic/critic_q4_*`）、有效战斗 GAE $\lambda$（`critic/effective_combat_lambda`）与蒸馏指标（`distill/policy_kl`、`distill/critic_bce`、`distill/phase` 等）。
- **与既有 ADR 的关系**：[ADR-0002](0002-stateless-markov-recipe-policy.md) 中的无状态马尔可夫表示、Rust SSOT 与冷池压缩继续成立，V3 将后继头设为可选并叠加场景 MoE 与 4 套 `ActionHead`；[ADR-0003](0003-rloo-combat-gae-and-privileged-critic.md) 中的 Route B 分域信用框架继续成立，V3 将 Critic 扩展至 4 头双域、将回报切换为平稳里程碑权重并引入因果步数自适应 GAE。
- **与后续 ADR 的演进关系**：[ADR-0005](0005-v4-simplified-architecture.md) 承接 V3 的 `L8·D256·H4` 尺度、确定性 4 场景路由、公开确定性后果特征、4 头 A10 平稳里程碑奖励、因果步数自适应 GAE 与双环自适应优化，同时彻底移除 V2/V3 兼容分支、可选后继头与在线双模型 `distill.py`（改用离线软标签 `autospire-bootstrap-v1` 预热），并将三路 MoE、4 套独立 `ActionHead` 与双域 Critic readout 分别简化为统一 `StaticMoEBranch`、共享条件化 `ActionHead` 与单 MLP + 2 路域输出头（检查点升级至 `autospire-checkpoint-v6`）。
