---
id: ADR-0009
date: 2026-12-31
status: accepted
deciders: [user, antigravity, astra-max]
supersedes: [ADR-0008]
superseded_by: null
---

# ADR-0009：AutoSpire V7 双时间尺度信用分配、防死锁动作头、异步滞后解耦与通用平台期逃离

## 背景与实证诊断

V6（[ADR-0008](0008-v6-from-scratch-rl.md)，`v6-l12-d512-rl`，`L12·D512·H8`）从零训练至 `R4864` 后，五个角色稳步攀升至 A5–A9（Defect A9 `21.9%`、Ironclad A8 `48.8%`、Regent A7 `52.3%`、Silent A6 `59.0%`、Necrobinder A5 `52.5%`），但暴露出四类结构性瓶颈，在 **愚者（Fool）长期卡死 A0 `43%–50%`（R4032–R4864 近 800 轮横盘）** 与 **R4096 续训后 LR 锯齿 / 早停率翻倍** 中集中显现：

1. **单尺度连续 GAE 导致长视野选牌信用衰减过快**：虽然 $\gamma=1.0$，但 `gaeLambda=0.99` 跨越整局约 464 个决策步后，终局残差传回一层选牌的直接权重仅剩 $0.99^{400} = 0.018$。多层多卡协同构筑高度依赖 Critic 中间估值，一旦某些组件牌早期未被采样，Critic 低估其后继状态，形成“不采样 → 低估 → 负优势 → 彻底灭绝”的死循环。
2. **层次化动作头 `logitSoftcap=24` + Shannon 熵导致不可逆选项灭绝**：实测 `R4864` 696 个愚者选牌决策，`mean_norm_ent = 0.250`，但 `p50_max_gap = 18.54`、`max_gap = 37.45`。愚者核心引擎牌（`ALL_IS_WELL`, `KI_CHANT`, `NOCK`, `RECALL`, `SONG_PATH`, `STEADY_CADENCE`, `KI_REST`, `ECSTASY`）被压至 $p \approx 10^{-8}$（`gap = 15–19`）。此时 Shannon 熵梯度 $p_i(\log p_i + H) \approx 2.7 \times 10^{-9}$ 实质归零；`betweenEntropyCeiling=0.35` 只看整体熵，前两张常用牌五五开即关闭熵项，后两张牌彻底死锁。
3. **非势函数进度塑形 + 无局级探索难以跨越“多卡协同山谷”**：愚者过一二层已达 `90.6% / 82.8%`，52/64 局见到三层 Boss，却在三层 Boss 阵亡 `27/52 (51.9%)`（`TEST_SUBJECT` 仅 `7/23 = 30.4%`）。前两层进度奖（~1.54）占通关奖（4.0）近 40%，为“一二层直伤打法”筑起护城河；同时独立逐决策随机探索凑齐 3–4 张协同牌的概率仅 $p^4 \sim 10^{-6}$。
4. **`lag=1` 异步滞后与 PPO 近端更新耦合 + Critic 梯度耦合**：稳态下 4 个 minibatch 相对采样策略实际滞后 4–7 次 Actor 更新；`rloo.py` 在早停轮将“早停峰值 KL”混入 `EMA(0.85)` 驱动学习率，放大锯齿。共享主干 `stopGradient=false` 使多角色多进阶 Critic 梯度直接进入 Actor 裁剪组。

---

## 决策演进与防反复对照表（V4 → V5 → V6 → V7）

> **设立目的**：明确区分“历史上确实失败的旧形式”与“V7 在不同数学基础上重新引入的新形式”，避免后续迭代无依据地反复取消又加回。

| 能力维度 | 曾取消的旧方案（版本） | 旧方案为什么失败 | V7 采纳的新形式与本质区别 | 不得回退 / 触发复审边界 |
| --- | --- | --- | --- | --- |
| **双时间尺度信用分配** | V5 战斗内截断 GAE (`combatLambda`) + 局外 RLOO 控制变量 (`betweenCausalBeta`)（V6 取消） | 战斗末步用饱和的 `V ≈ 0` **截断**跨战斗链路，导致前两幕战斗完全拿不到终局通关信用；局外依赖同种子多局 RLOO，与 `256×1` 独立种子不兼容。 | **宏观 SMDP 战略 GAE + 微观战斗 GAE + 独立战略价值头**：微观链仍保持**完整跨战斗连续 GAE（绝不截断！）**；仅对战略节点序列 $t_0 < \dots < t_M$（约 20 步）额外计算宏观 SMDP GAE（$\lambda_M = 0.97$，$0.97^{20} = 0.544$，提升 ~30×），并用独立战略价值头去偏。 | 严禁重新引入“战斗末步截断跨战斗 GAE”；若微观与宏观双头出现严重方差发散，先调 $\lambda_M$ 与战略 `monteCarloMix`，不退回单尺度 400 步 $0.99^{400}$ 衰减。 |
| **奖励函数（纯胜率 vs 进度塑形）** | V5 纯胜率 `0/1` 奖励（V6 改为通关主导里程碑塑形） | V5 在 A10 极低胜率下叠加 `1/√L` Critic 低估与截断 GAE，纯 0/1 导致全败局零信号。V6 改用固定非势函数进度奖，在冷启动后反而给愚者前期直伤筑起了护城河。 | **战略主目标回归纯通关 `Y` + 辅助预测分离（可选终止势为 0 的 PBRS 冷启动）**：楼层、Boss、战斗结束血量作为 Critic 辅助预测头提供稠密表示梯度；主奖励采用纯通关（或严格 $\Phi(s_{\rm terminal}) = 0$ 的势函数塑形，保证整局加总 $\sum r'_t = Y - \Phi(s_0)$ 不扭曲策略排序）。 | 严禁再引入死亡时不扣减势函数的非保守楼层/Boss 稠密奖励；若 A0 冷启动 256 轮内全角色胜率仍为 0%，仅允许开启保守 PBRS（死亡扣势）。 |
| **探索与防死锁正则** | V4/V5 动态自适应 Shannon 熵 + 无门控非对称局外熵（V6 改为固定小熵 + `betweenEntropyCeiling=0.35`） | 自适应 Shannon 熵因 $p \to 0$ 梯度归零，只把 $\alpha$ 砸向健康 top-2 选项导致周期震荡；V6 的 `betweenEntropyCeiling` 放任第 3/4 选项沉到 $p \approx 10^{-8}$ 永久灭绝。 | **静态组内截断对数屏障 `L_tail` + 组内去中心化分场景 `softcap`**：只在动作组内单个合法选项条件概率跌破阈值（如 $\eta/m_s$）时施压，不按 $K_g/K$ 扭曲组间概率；无动态反馈控制器，数学上不震荡。 | 严禁重新引入“按批平均熵动态调 $\alpha$”的连续反馈控制器；严禁对全叶子动作施加未分组的 Uniform KL。 |
| **多样化/连贯探索** | V5 采样期 Y-tree 反事实分叉（V6 取消） | Y-tree 依赖局部单步分叉与高复杂度的分支生命周期管理，无法跨越跨章节的多卡构筑协同山谷。 | **Agent57 式局级探索策略族（显式风格向量 $\xi$）**：开局采样整局固定的风格向量 $\xi$ 显式输入 Actor 与 Critic，85%–90% 槽位跑中性策略 $\xi=0$，10%–15% 跑探索风格，配合滑动窗口 UCB 分配与受限优势加权蒸馏回中性策略。 | 探索风格必须显式条件化（保持 $\mu_\xi$ 与 Learner $q_\theta^\xi$ 分布一致，防止 $r \approx 10^{-6}$ 失效），禁止仅在采样端偷偷加噪而让未条件化 PPO 硬算极小比率。 |
| **Critic 梯度与共享主干隔离** | V5 严格 `stopGradient: true`（V6 改为 `stopGradient: false` 全量回传） | V5 `stopGradient: true` 让公开编码器丢失价值表示监督；V6 全量回传导致高进阶新样本的 Critic 梯度挤占 Actor 裁剪预算并干扰低阶角色表示。 | **可配置 Critic 主干梯度缩放（默认 `0.2`）+ Critic LR 从 Actor 自适应 KL 控制器解耦**：既保留共享表示监督，又防止 Critic 喧宾夺主，且 Actor KL 波动不再拉偏 Critic 学习率。 | Critic 梯度缩放系数允许在 `[0.0, 0.5]` 调优，但 Critic LR 保持与 Actor KL 控制器解耦。 |
| **多角色单点恢复能力** | V6 仅有 A–H 共享角色 MoE、共享 I–L 场景 MoE 与完全共享的 `ActionHead` | 共享 `ActionHead` 固化单角色选牌排序后，重置整个角色 MoE 既会毁掉战斗能力又动不到共享评分器。 | **角色 × 战略低秩适配器（rank 16–32，零初始化）+ 低频事件驱动平台期状态机**：只对停滞且伴随探索退化的角色触发短脉冲探索 / 条件化适配器软重置（连带清 Muon/Adam 对应切片状态），零波及其他角色与战斗能力。 | 禁止周期性无条件重置整个角色 MoE；平台期干预必须带连续评测停滞门槛与冷却期，避免与 EMA 半衰期（~173 轮）共振。 |

---

## 核心架构决策（V7）

### 1. 双时间尺度 SMDP 信用分配（Micro-Combat + Macro-Strategic）
- **宏观战略节点**：所有非战斗实质决策（`scene_kind != combat`，覆盖 `card_select` / `map` / `meta`：选牌、商店、火堆、地图、遗物、事件）。
- **双价值头**：`CriticHead` 并联保留微观 HL-Gauss 价值头 $V_{\rm micro}(s, \xi)$（用于战斗步连续 GAE）与独立宏观战略价值头 $V_{\rm macro}(s, \xi)$（HL-Gauss，仅在战略节点监督与估值）。
- **微观战斗优势**：保持全轨迹不截断的连续 GAE（$\gamma = 1.0, \lambda_{\rm combat} = 0.99$），仅分配给战斗决策步。
- **宏观战略优势**：沿战略节点子序列 $t_0 < t_1 < \dots < t_M$ 累加区间奖励 $R_j^{\rm macro} = \sum_{k=t_j}^{t_{j+1}-1} r_k$，以 $\lambda_{\rm macro} = 0.97$ 计算 SMDP GAE，并与终局 MC 回报做可选混合（`strategicMonteCarloMix = 0.15`），仅分配给战略决策步。每个动作仍只进入一次 PPO 损失，不重复记账。
- **分域稳健标准化**：按战斗与战略分别维护稳健优势尺度（含 `advantageStdFloor = 0.1`），不按稀疏单卡小桶各自减均值除标准差。

### 2. 通关主目标与辅助预测分离（兼容可选保守 PBRS）
- 默认主任务奖励回归**纯通关主导**：胜利 `+4.0`（或 A10 首 Boss `+1.0` + 终胜 `+3.0` 可选，默认纯通关 `victoryReward = 4.0`、`progressScale = 0.0`），彻底移除非保守楼层/Boss 进度护城河。
- 原有三个密集辅助头（`win` BCE、`remaining_floors` SmoothL1、`end_of_combat_hp` SmoothL1）全部保留，继续为表示学习提供稠密梯度。
- 保留可选**保守势函数塑形（PBRS）**开关（`pbrsScale`，默认 `0.0`）：定义 $\Phi(s)$ 为归一化楼层与 Boss 进度的单调势函数，**强制终止状态（含死亡与胜利）$\Phi(s_{\rm terminal}) = 0$**，步奖励为 $r'_t = r_t + \gamma\Phi(s_{t+1}) - \Phi(s_t)$，确保整局塑形严格抵消、不扭曲策略最优排序。

### 3. 角色 × 战略低秩适配器、组内去中心化分场景 Softcap 与截断对数屏障 `L_tail`
- **角色 × 战略低秩残差适配器**：在 `ActionHead` 最终评分前，为 `(character, scene_kind)`（优先覆盖 `card_select` / `map` / `meta` 战略场景，默认 `adapterRank = 16`）增加零初始化低秩残差 $h' = h + U_{c,d}\,\mathrm{SiLU}(V_{c,d} h)$ 及独立轻量标量残差评分，冷启动与共享头完全等价，且支持对单角色战略适配器独立软重置（Shrink-and-Perturb）而不影响战斗与其他角色。
- **组内去中心化 + 分场景 Softcap**：在每个合法分布（组间与组内）先减均值 $u_i = x_i - \frac{1}{K}\sum_j x_j$ 再做 $z_i = c_d \tanh(u_i / c_d)$，默认分场景上限：`card_select = 8.0`、`map = 10.0`、`meta = 10.0`、`combat = 14.0`（组外默认 `10.0`），防止整体漂移导致 tanh 单侧饱和。
- **组内截断对数屏障 `L_tail`**：在多候选组内（优先覆盖所有非战斗多候选组及 `take_card_reward` 组，不扭曲组间概率），施加静态屏障：
  $$L_{\rm tail} = \frac{\beta_{\rm tail}}{N_{\rm choice}} \sum_{s \in D} \frac{1}{m_s} \sum_{i=1}^{m_s} \left[\log\frac{\eta}{m_s} - \log p_\theta(i \mid g, s)\right]_+$$
  默认 `tailBarrierWeight = 0.005`、`tailUniformMass = 0.02`；取代易死锁的 `betweenEntropyCeiling` 截断，同时保留轻量静态战斗熵（`combatEntropyWeight = 0.005`）与温和非战斗熵（`betweenCombatEntropyWeight = 0.003`）。
- **细粒度分布诊断**：训练日志拆分上报 `raw_max_gap`、`softcap_sat_frac`、`dead_option_frac`（组内条件概率 $< 10^{-4}$）、`take_group_prob` 与按 `character × scene` 的分项统计。

### 4. 解耦异步行为滞后 `D_lag` 与近端更新 `D_update`（Hilton et al., 2022）+ Critic 梯度/LR 解耦
- **三策略显式拆分**：
  - $\mu$：采集轨迹的行为策略（已记录 `behavior_logp`）；
  - $\nu$：本轮训练开始前（首个 minibatch 提交前）冻结的 Learner 策略（在首轮前向或预评估记录 `proximal_logp`）；
  - $\pi_\theta$：当前正在更新的策略。
- **解耦 PPO 目标**：
  $$w_t = \operatorname{clip}\!\left(\frac{\nu(a_t|s_t)}{\mu(a_t|s_t)}, 0, w_{\max}\right),\qquad r_t = \frac{\pi_\theta(a_t|s_t)}{\nu(a_t|s_t)}$$
  $$L_{\rm actor} = -\mathbb{E}_\mu\!\left[\operatorname{sg}(w_t)\min\big(r_t A_t,\; \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon) A_t\big)\right]$$
  默认 $w_{\max} = 2.0$。当同策略（首轮或无 lag）时 $\nu = \mu \Rightarrow w_t = 1$，精确退化为标准 PPO。
- **分离 KL 监控与防锯齿 LR 控制**：
  - 独立记录 $D_{\rm lag} = D_{\rm KL}(\mu\|\nu)$（衡量异步滞后）与 $D_{\rm update} = D_{\rm KL}(\nu\|\pi_\theta)$（衡量本轮更新步幅），**不再把早停峰值替换进 `EMA`**：
  - 仅用已接受批次的 $D_{\rm update}$ 更新 KL EMA；触发 `D_update > target_kl` 早停时，仅执行一次降速（`×0.85`）并进入 `8` 轮禁止升速冷却，升速需连续 `4` 轮低 KL 才温和上调（`×1.03`）。
- **Critic 梯度缩放与独立 LR**：
  - 共享主干接收的 Critic + 辅助头回传梯度通过自定义 autograd 缩放器乘以 `criticTrunkGradScale = 0.2`；
  - Critic 优化器分组保持独立固定/独立调度学习率（`criticLearningRate`，默认 `6e-5`），**不再跟随 Actor 的自适应 KL 学习率上下锯齿波动**。

### 5. Agent57 式局级探索策略族（显式风格向量 $\xi$）
- **风格空间（离散 ID + 可学习嵌入）**：定义 4 种公开、角色无关的局级探索风格 `style_id ∈ {0, 1, 2, 3}`：
  - `0`：**中性主策略**（评测与默认 85%–90% 槽位，无采样温度/偏置）；
  - `1`：**高探索选牌风格**（战略选牌采样温度 `T = 1.6` + 轻均匀保底 $\epsilon = 0.02$）；
  - `2`：**稳健防御/成长风格**（战略期强调低死率/长线协同探索，含独立风格条件嵌入与轻温度 `T = 1.3`）；
  - `3`：**激进机制/快节奏风格**（强调高节奏/协同组合探索，含独立风格条件嵌入与轻温度 `T = 1.3`）。
- **端到端条件化**：`style_id` 经零初始化嵌入注入 `ActionHead`（FiLM 调制）与 `CriticHead`（条件查询），确保 Actor 与 Critic 都显式知晓当前局的探索风格，**采样端与 Learner 端使用同一条件分布**（不破坏 PPO 重要性比率）。
- **按角色×进阶滑动窗口 UCB 槽位分配**：正常阶段 85% 中性 + 15% 探索风格（按外部通关胜率滑动窗口 UCB 分配至风格 1–3）；平台期脉冲时提升至 25% 探索风格。
- **中性策略知识迁移（受限优势加权蒸馏）**：对探索风格局（`style_id > 0`）中最终通关且正优势的战略决策，以极小权重（`neutralDistillWeight = 0.02`）向中性策略 $\pi_\theta(\cdot \mid s, \xi=0)$ 施加单向 KL/NLL 牵引（带梯度范数/权重护栏），将探索发现的强构筑迁回评测使用的中性策略。

### 6. 通用按角色平台期诊断与低频干预状态机
- 集成于 `CurriculumState`（按角色独立持久化到 `checkpoint.json`），状态流转：`NORMAL → EXPLORE_BURST (48 轮) → RECOVER (192 轮) → NORMAL`。
- **触发条件**（须同时满足，防止误伤正常方差与与 EMA 半衰期共振）：
  1. 连续 `stagnationEvals = 6` 次完整评测（384 轮）未晋级且胜率相对窗口起点提升 `< 0.02`；
  2. 不在冷却期内（默认冷却 `256` 轮），且检测到探索退化指标（`dead_option_frac > 0.15` 或连续两次停滞未解）。
- **分级干预**：
  - **1 级（首次停滞）**：启动 `EXPLORE_BURST`，将该角色探索槽位占比从 15% 提至 25%、战略 `L_tail` 权重加倍，持续 48 轮后切入 192 轮无干预 `RECOVER` 窗口。
  - **2 级（连续两次脉冲后仍无改善）**：在同步边界对**仅该角色的战略低秩适配器**执行温和 Shrink-and-Perturb（$\rho = 0.25$）并重置对应参数切片的优化器动量，零干扰战斗能力与其他角色。

### 7. 检查点与模拟器前置清理
- 遵循 `AGENTS.md` 打破兼容原则：检查点格式升至 `autospire-checkpoint-v9`（不保留 V6 `v8` 兼容/探测分支），同步新增 V7 默认模型/训练预设（沿用 `L12·D512·H8`、`256×1`、4 minibatch 吞吐基线）并清理过时配置断言。
- 同步修复 `vendor/spire-sim` 中 `training_actions.rs` 对 `CARD.TRICK_SHOT` 无箭时仍预测抽牌的前瞻瑕疵并重编原生扩展。

## 后果与验证要求

- **正面**：从数学根源消除单尺度 GAE 400 步信用衰减（提升 ~30×）、层次化动作头选项灭绝（静态 `L_tail` 零震荡）、`lag=1` KL 控制器锯齿（`D_lag` / `D_update` 解耦）以及多卡协同平台期死锁（局级显式风格族 + 单角色隔离恢复），且不牺牲单卡 G4 CUDA Graph 与 BF16 吞吐基线。
- **代价**：打破 `autospire-checkpoint-v8` 权重兼容，需从 A0 重新启动 V7 实验；引入双时间尺度 GAE、双价值头与风格嵌入后，需通过单元测试严格验证 CPU/CUDA 前反向等价、CUDA Graph 捕获兼容、零初始化中性行为等价性及检查点往返一致性。
