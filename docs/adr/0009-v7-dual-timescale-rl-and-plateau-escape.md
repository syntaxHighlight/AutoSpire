---
id: ADR-0009
date: 2026-12-31
status: superseded
deciders: [user, antigravity, astra-max]
supersedes: [ADR-0008]
superseded_by: ADR-0010
---

# ADR-0009：AutoSpire Pure V7 双时间尺度信用分配、防死锁动作头、异步滞后解耦与零成本公开输入增强

## 背景与实证诊断

V6（[ADR-0008](0008-v6-from-scratch-rl.md)，`v6-l12-d512-rl`，`L12·D512·H8`）从零训练至 `R4864` 后，五个角色稳步攀升至 A5–A9（Defect A9 `21.9%`、Ironclad A8 `48.8%`、Regent A7 `52.3%`、Silent A6 `59.0%`、Necrobinder A5 `52.5%`），但暴露出四类结构性瓶颈，在 **愚者（Fool）长期卡死 A0 `43%–50%`（R4032–R4864 近 800 轮横盘）** 与 **R4096 续训后 LR 锯齿 / 早停率翻倍** 中集中显现：

1. **单尺度连续 GAE 导致长视野选牌信用衰减过快**：虽然 $\gamma=1.0$，但 `gaeLambda=0.99` 跨越整局约 464 个决策步后，终局残差传回一层选牌的直接权重仅剩 $0.99^{400} = 0.018$。多层多卡协同构筑高度依赖 Critic 中间估值，一旦某些组件牌早期未被采样，Critic 低估其后继状态，形成“不采样 → 低估 → 负优势 → 彻底灭绝”的死循环。
2. **层次化动作头 `logitSoftcap=24` + Shannon 熵导致不可逆选项灭绝**：实测 `R4864` 696 个愚者选牌决策，`mean_norm_ent = 0.250`，但 `p50_max_gap = 18.54`、`max_gap = 37.45`。愚者核心引擎牌（`ALL_IS_WELL`, `KI_CHANT`, `NOCK`, `RECALL`, `SONG_PATH`, `STEADY_CADENCE`, `KI_REST`, `ECSTASY`）被压至 $p \approx 10^{-8}$（`gap = 15–19`）。此时 Shannon 熵梯度 $p_i(\log p_i + H) \approx 2.7 \times 10^{-9}$ 实质归零；`betweenEntropyCeiling=0.35` 只看整体熵，前两张常用牌五五开即关闭熵项，后两张牌彻底死锁。
3. **非势函数进度塑形为前期打法筑起护城河**：愚者过一二层已达 `90.6% / 82.8%`，52/64 局见到三层 Boss，却在三层 Boss 阵亡 `27/52 (51.9%)`（`TEST_SUBJECT` 仅 `7/23 = 30.4%`）。前两层进度奖（~1.54）占通关奖（4.0）近 40%，稳定奖励“一二层直伤过关、三层 Boss 阵亡”的局部最优。
4. **`lag=1` 异步滞后与 PPO 近端更新耦合 + Critic 梯度耦合**：稳态下 4 个 minibatch 相对采样策略实际滞后 4–7 次 Actor 更新；`rloo.py` 在早停轮将“早停峰值 KL”混入 `EMA(0.85)` 驱动学习率，放大锯齿。共享主干 `stopGradient=false` 使多角色多进阶 Critic 梯度直接进入 Actor 裁剪组。
5. **公开观察仍有三处高信息密度且零额外 Backbone Token 的缺口**：战斗中 `map_summary` 缺少下一跳可达房型及距最近火堆/精英的跳数；`run_memory` 缺少本幕已打精英（用于抓袋排除与不连续重复推断）；战斗中敌人历史出招仅保留 1 回合（无法直接分辨 2–3 回合固定循环 AI）。

---

## 决策演进与防反复对照表（V4 → V5 → V6 → Pure V7）

> **设立目的**：明确区分“历史上确实失败的旧形式”、“Pure V7 采纳的最小核心”与“开训前经架构复审主动砍掉的过度设计”，避免后续迭代无依据地反复加回。

| 能力维度 | 曾取消的旧方案（版本） | 旧方案为什么失败 | Pure V7 采纳的新形式与本质区别 | 不得回退 / 触发复审边界 |
| --- | --- | --- | --- | --- |
| **双时间尺度信用分配** | V5 战斗内截断 GAE (`combatLambda`) + 局外 RLOO 控制变量 (`betweenCausalBeta`)（V6 取消） | 战斗末步用饱和的 `V ≈ 0` **截断**跨战斗链路，导致前两幕战斗完全拿不到终局通关信用；局外依赖同种子多局 RLOO，与 `256×1` 独立种子不兼容。 | **宏观 SMDP 战略 GAE + 微观战斗 GAE + 独立战略价值头**：微观链仍保持**完整跨战斗连续 GAE（绝不截断！）**；仅对战略节点序列 $t_0 < \dots < t_M$（约 20 步）额外计算宏观 SMDP GAE（$\lambda_M = 0.97$，$0.97^{20} = 0.544$，提升 ~30×），并用独立战略价值头去偏。 | 严禁重新引入“战斗末步截断跨战斗 GAE”；若微观与宏观双头出现方差发散，优先调 $\lambda_M$ 与战略 `monteCarloMix`，不退回单尺度 400 步 $0.99^{400}$ 衰减。 |
| **奖励函数（纯胜率 vs 进度塑形）** | V5 纯胜率 `0/1` 奖励（V6 改为通关主导里程碑塑形） | V5 在 A10 极低胜率下叠加 `1/√L` Critic 低估与截断 GAE，纯 0/1 导致全败局零信号。V6 改用固定非势函数进度奖，在冷启动后反而给愚者前期直伤筑起了护城河。 | **战略主目标回归纯通关 `Y` + 辅助预测分离（可选终止势为 0 的 PBRS 冷启动）**：楼层、Boss、战斗结束血量作为 Critic 辅助预测头提供稠密表示梯度；主奖励默认纯通关（`progressScale=0.0`），并保留严格 $\Phi(s_{\rm terminal}) = 0$ 的可选 PBRS（`pbrsScale`）。 | 严禁再引入死亡时不扣减势函数的非保守楼层/Boss 稠密奖励；若 A0 冷启动 256 轮内全角色胜率仍为 0%，仅允许开启保守 PBRS（死亡扣势）。 |
| **探索与防死锁正则** | V4/V5 动态自适应 Shannon 熵 + 无门控非对称局外熵（V6 改为固定小熵 + `betweenEntropyCeiling=0.35`） | 自适应 Shannon 熵因 $p \to 0$ 梯度归零，只把 $\alpha$ 砸向健康 top-2 选项导致周期震荡；V6 的 `betweenEntropyCeiling` 放任第 3/4 选项沉到 $p \approx 10^{-8}$ 永久灭绝。 | **静态组内截断对数屏障 `L_tail` + 组内去中心化分场景 `softcap`**：只在动作组内单个合法选项条件概率跌破阈值（$\eta/m_s$）时施压，不按 $K_g/K$ 扭曲组间概率；无动态反馈控制器，数学上不震荡。保留 `raw_max_gap` / `softcap_sat_frac` / `dead_option_frac` 健康监控。 | 严禁重新引入“按批平均熵动态调 $\alpha$”的连续反馈控制器；严禁对全叶子动作施加未分组的 Uniform KL。 |
| **Critic 梯度与共享主干隔离** | V5 严格 `stopGradient: true`（V6 改为 `stopGradient: false` 全量回传） | V5 `stopGradient: true` 让公开编码器丢失价值表示监督；V6 全量回传导致高进阶新样本的 Critic 梯度挤占 Actor 裁剪预算并干扰低阶角色表示。 | **可配置 Critic 主干梯度缩放（默认 `0.2`）+ Critic LR 从 Actor 自适应 KL 控制器解耦**：既保留共享表示监督，又防止 Critic 喧宾夺主，且 Actor KL 波动不再拉偏 Critic 学习率。 | Critic 梯度缩放系数允许在 `[0.0, 0.5]` 调优，但 Critic LR 保持与 Actor KL 控制器解耦。 |
| **公开输入增强（零 Token 开销）** | V6 战斗中 `map_summary` 仅含全局 min/max 统计；`run_memory` 无已打精英；敌人 `previous_intent` 仅 1 回合 | 战斗中无法感知“下层就是火堆/精英”；地图选路无法用抓袋排除法预判精英池；多回合循环 AI（如蓄力/攻击/增益 3 回合循环）仅靠 1 回合历史不可区分。 | **三项严格公开、+0 Backbone Token 输入**：(1) `map_summary` 增补下一跳房型标记与距最近火堆/精英跳数（含 WingedBoots）；(2) `run_memory` 原地编码本幕已遇精英集合与 `last_elite`；(3) 敌人 `PreviousIntent` 扩至最近 3 回合（借 `LEAF_FOLD_KINDS` 零额外主干 Token 折叠）。Rust `spire-sim` 与 C# Bridge 全同步。 | 严禁泄露任何未访问房间的未来精英/事件队列；保持三项均不增加 Backbone 序列长度。 |

### 开训前主动剔除的三项过度设计（防回流记录）

在 V7 原型实现完成后的开训前架构复审中，以下三项初版 V7 机制被明确判定为**收益未验证但系统复杂度和超参耦合极高**，因此在 Pure V7 开训前彻底删除，不在代码或预设中保留开关：

1. **剔除探索风格家族（`explorationStyles` / `style_embed` / `style_film` / Batch-UCB / `neutralDistillWeight`）**：
   - **剔除理由**：(a) 在纯通关主目标 + 双时间尺度 SMDP GAE + 组内去中心化 Softcap + 静态 `L_tail` 共同作用下，单策略已消除“选项灭绝死锁”与“400 步信用衰减”两大根因；(b) 15% 风格槽位分散有效采样规模并引入 4 路风格嵌入、双前向蒸馏及 UCB 调参复杂度，与单策略贪心评测存在额外分布迁移风险。
   - **复审条件**：仅当 Pure V7 在 ≥ 2048 轮后，监控确认 `dead_option_frac < 0.05` 且非战斗熵健康、但某角色仍明确陷入跨章节构筑局部最优时，再单独以受控消融验证是否需要局级探索。
2. **剔除平台期自动状态机与 2 级自动权重重置（`PlateauConfig` / `NORMAL→EXPLORE_BURST→RECOVER` / `force_weights`）**：
   - **剔除理由**：自动触发的脉冲/重置引入与课程升降阶、EMA 半衰期（~173 轮）及自适应 KL 控制器之间的多反馈环耦合，难以归因且易掩盖真实算法问题。Pure V7 只保留**纯观测型健康诊断指标**（`raw_max_gap`、`softcap_sat_frac`、`dead_option_frac`、`dead_option_by_character`），干预决策留给人机显式分析。
3. **剔除 `ActionHead` 角色×战略低秩适配器（`strategyAdapterRank`）**：
   - **剔除理由**：主干 A–H 层已配置大容量的角色 MoE（`expertWidth = 1024`），I–L 层已配置 4 场景 MoE（`expertWidth = 384`），本身已具备充裕的“角色 × 场景”表示分离能力。该适配器最初主要服务于 2 级自动局部重置；取消自动重置后，它只带来额外的 ActionHead 静态视图槽位（7→9 视图）与 GEMM 复杂度。

---

## 核心架构决策（Pure V7）

### 1. 双时间尺度 SMDP 信用分配（Micro-Combat + Macro-Strategic）
- **宏观战略节点**：所有非战斗实质决策（`scene_kind != combat`，覆盖 `card_select` / `map` / `meta`：选牌、商店、火堆、地图、遗物、事件）。
- **双价值头**：`CriticHead` 并联保留微观 HL-Gauss 价值头 $V_{\rm micro}(s)$（用于战斗步连续 GAE）与独立宏观战略价值头 $V_{\rm macro}(s)$（HL-Gauss，仅在战略节点监督与估值）。
- **微观战斗优势**：保持全轨迹不截断的连续 GAE（$\gamma = 1.0, \lambda_{\rm combat} = 0.99$），仅分配给战斗决策步。
- **宏观战略优势**：沿战略节点子序列 $t_0 < t_1 < \dots < t_M$ 累加区间奖励 $R_j^{\rm macro} = \sum_{k=t_j}^{t_{j+1}-1} r_k$，以 $\lambda_{\rm macro} = 0.97$ 计算 SMDP GAE，并与终局 MC 回报做可选混合（`strategicMonteCarloMix = 0.15`），仅分配给战略决策步。每个动作仍只进入一次 PPO 损失，不重复记账。
- **分域稳健标准化**：按战斗与战略分别维护稳健优势尺度（含 `advantageStdFloor = 0.1`），不按稀疏单卡小桶各自减均值除标准差。

### 2. 通关主目标与辅助预测分离（兼容可选保守 PBRS）
- 默认主任务奖励回归**纯通关主导**：胜利 `+4.0`（`victoryReward = 4.0`、`progressScale = 0.0`），彻底移除非保守楼层/Boss 进度护城河。
- 原有三个密集辅助头（`win` BCE、`remaining_floors` SmoothL1、`end_of_combat_hp` SmoothL1）全部保留，继续为表示学习提供稠密梯度。
- 保留可选**保守势函数塑形（PBRS）**开关（`pbrsScale`，默认 `0.0`）：定义 $\Phi(s)$ 为归一化楼层与 Boss 进度的单调势函数，**强制终止状态（含死亡与胜利）$\Phi(s_{\rm terminal}) = 0$**，步奖励为 $r'_t = r_t + \gamma\Phi(s_{t+1}) - \Phi(s_t)$，确保整局塑形严格抵消、不扭曲策略最优排序。

### 3. 组内去中心化分场景 Softcap 与截断对数屏障 `L_tail`
- **组内去中心化 + 分场景 Softcap**：在每个合法分布（组间与组内）先减均值 $u_i = x_i - \frac{1}{K}\sum_j x_j$ 再做 $z_i = c_d \tanh(u_i / c_d)$，默认分场景上限：`card_select = 8.0`、`map = 10.0`、`meta = 10.0`、`combat = 14.0`（组外默认 `10.0`），防止整体漂移导致 tanh 单侧饱和，同时保持 CUDA Graph 零 D2H 同步。
- **组内截断对数屏障 `L_tail`**：在多候选非战斗动作组内（不扭曲组间概率），施加静态屏障：
  $$L_{\rm tail} = \frac{\beta_{\rm tail}}{N_{\rm choice}} \sum_{s \in D} \frac{1}{m_s} \sum_{i=1}^{m_s} \left[\log\frac{\eta}{m_s} - \log p_\theta(i \mid g, s)\right]_+$$
  默认 `tailBarrierWeight = 0.005`、`tailUniformMass = 0.02`；取代易死锁的 `betweenEntropyCeiling` 截断，同时保留轻量静态战斗熵（`combatEntropyWeight = 0.005`）与温和非战斗熵（`betweenCombatEntropyWeight = 0.003`）。
- **细粒度健康监控**：训练日志与面板持续上报 `raw_max_gap`、`softcap_sat_frac`、`dead_option_frac`（战略多候选组内条件概率 $< 10^{-4}$）及 `dead_option_by_character`。

### 4. 解耦异步行为滞后 `D_lag` 与近端更新 `D_update`（Hilton et al., 2022）+ Critic 梯度/LR 解耦
- **三策略显式拆分**：
  - $\mu$：采集轨迹的行为策略（已记录 `behavior_logp`）；
  - $\nu$：本轮训练开始前（首个 minibatch 提交前）冻结的 Learner 策略（预评估记录 `proximal_logp`）；
  - $\pi_\theta$：当前正在更新的策略。
- **解耦 PPO 目标**：
  $$w_t = \operatorname{clip}\!\left(\frac{\nu(a_t|s_t)}{\mu(a_t|s_t)}, 0, w_{\max}\right),\qquad r_t = \frac{\pi_\theta(a_t|s_t)}{\nu(a_t|s_t)}$$
  $$L_{\rm actor} = -\mathbb{E}_\mu\!\left[\operatorname{sg}(w_t)\min\big(r_t A_t,\; \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t\big)\right]$$
  默认 $w_{\max} = 2.0$。当同策略（首轮或无 lag）时 $\nu = \mu \Rightarrow w_t = 1$，精确退化为标准 PPO。
- **分离 KL 监控与防锯齿 LR 控制**：
  - 独立记录 $D_{\rm lag} = D_{\rm KL}(\mu\|\nu)$（衡量异步滞后）与 $D_{\rm update} = D_{\rm KL}(\nu\|\pi_\theta)$（衡量本轮更新步幅），**不再把早停峰值替换进 `EMA`**：
  - 仅用已接受批次的 $D_{\rm update}$ 更新 KL EMA；触发 `D_update > target_kl` 早停时，仅执行一次降速并进入 `8` 轮禁止升速冷却，升速需连续 `4` 轮低 KL 才温和上调（`×1.03`）。
- **Critic 梯度缩放与独立 LR**：
  - 共享主干接收的 Critic + 辅助头回传梯度通过自定义 autograd 缩放器乘以 `trunkGradScale = 0.2`；
  - Critic 优化器分组保持独立学习率（`criticLearningRate`，默认 `6e-5`），**不再跟随 Actor 的自适应 KL 学习率上下锯齿波动**。

### 5. 三项严格公开、零额外 Backbone Token 的观察增强（Rust + C# Bridge 同步）
1. **`map_summary` 下一跳与最近房间前瞻（+0 行）**：在既有 `map_summary` 实体上增加 4 个下一跳房型布尔标记（`next_has_rest` / `next_has_elite` / `next_has_shop` / `next_has_event`）及 2 个按 WingedBoots 剩余次数精确 BFS 的最近跳数（`floors_to_next_rest` / `floors_to_next_elite`），战斗内外均可见。
2. **`run_memory` 本幕已遇精英（+0 行）**：仅从已进入的本幕精英战记录中提取已遇精英集合（`def:ENCOUNTER.<ID>`）与最近一场精英（`cat:last_elite:ENCOUNTER.<ID>`），直接写入既有 `memory.run_state` 行，捕捉抓袋排除与不连续重复的完整公开 Markov 状态，零未来信息泄露。
3. **敌人历史出招由 1 回合扩至最近 3 回合（+0 主干 Token）**：`PublicEnemyMemory.recent_turns` 保存每名敌人最近 3 个已执行回合的公开意图，通过带 `position ∈ {0, 1, 2}` 的 `PreviousIntent` 经既有 `LEAF_FOLD_KINDS` 折叠至敌人节点，主干序列长度严格不变。

### 6. 检查点与模拟器前置清理
- 遵循 `AGENTS.md` 打破兼容原则：检查点格式升至 `autospire-checkpoint-v9`（不保留 V6 `v8` 兼容/探测分支），同步提供 Pure V7 默认模型/训练预设（`scene-l12-d512-v7.yaml`、`ppo-256x1-g4-v7.yaml`，沿用 `L12·D512·H8`、`256×1`、4 minibatch 吞吐基线）与原始 7 视图静态动作布局。
- 同步修复 `vendor/spire-sim` 中 `training_actions.rs` 对 `CARD.TRICK_SHOT` 无箭时仍预测抽牌的前瞻瑕疵并重编原生扩展。

## 后果与验证要求

- **正面**：在极简架构表面下，从数学根源消除单尺度 GAE 400 步信用衰减（提升 ~30×）、层次化动作头选项灭绝（静态 `L_tail` 零震荡）、`lag=1` KL 控制器锯齿（`D_lag` / `D_update` 解耦）并零成本补齐关键公开视野；保持原始 7 视图静态动作布局、CUDA Graph 零同步与 BF16 吞吐基线。
- **代价**：打破 `autospire-checkpoint-v8` 权重兼容，需从 A0 重新启动 V7 实验；三项公开输入更新默认词表并同步 C# Bridge，需通过 Rust 单元测试、C# Bridge 构建与测试及 Python 全量测试验证一致性和零泄露。
