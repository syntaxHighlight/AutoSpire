---
id: ADR-0008
date: 2026-12-30
status: superseded
deciders: [user, antigravity]
supersedes: [ADR-0006]
superseded_by: ADR-0009
---

# ADR-0008：AutoSpire V6 从零起步统一 RL、HL-Gauss 分布 Critic 与历史包袱清理

- 状态：已替代（取代 ADR-0006；已被 [ADR-0009](0009-v7-dual-timescale-rl-and-plateau-escape.md) 替代）
- 日期：2026-12-30

## 背景与诊断结论

V5（`v5-l8-d256-rl`）在单卡 G4 上运行至第 896 轮后暴露出多组互相耦合的结构性缺陷，导致故障机器人在 A10 从峰值 `23.8%` 雪崩至 `0.0%`（首幕 Boss 胜率跌至 `1.2%`，并反噬至 A9），同时亡灵契约师与愚者因 `minCriticEv` 长期卡死：

1. **Critic `1/√L` 逆局长加权存在数学低估偏差**：在胜局远长于败局的低胜率场景下，最优 BCE 解系统性向短败局偏移超过 2×，导致 Critic 在 A10 饱和到 `V ≈ 0.000`。
2. **单战斗截断 GAE 在低估值下切断跨战斗信用**：战斗末步用饱和的 `V(s_after) ≈ 0` 截断后，前两幕战斗优势归零，即使最终通关也无法回传正信用。
3. **无门控非对称固定熵 + 分域 RMS 破坏局外策略**：局外熵权重相对战斗放大约 `4.46×`，分域 RMS 把战斗噪声放大 `4×`；在全败局中熵奖励把奖励页与商店动作压平为均匀噪声，使单项 `leave_rewards`/`leave_room` 成为贪婪 argmax。
4. **未证明净收益的复杂度叠加**：根级 RLOO 控制变量（`betweenCausalBeta=0.2`）、Y-tree 反事实分叉与 `fork_rank_loss`、`minCriticEv` 硬门槛增加了大量耦合维护成本，却未带来实测正收益。
5. **确定性小批耦合与 KL 早停丢弃 Critic**：旧课程的 10% 保底复习组确定性落入第 4 小批，并在 KL 早停时连同 Critic 更新一起丢弃。

参考同题超人 STS2 强化学习系统（`SpireNet` A10 91.83%、`AlphaDefect` A10 62–77%、`sts2ai`），从随机初始化与 A0 起步建立简洁统一的 V6 主线成本可控，并可借此彻底清除 V5 历史包袱。

## 核心决策

### 1. 彻底清理 V5 历史包袱（遵循 `AGENTS.md` 打破兼容原则）
- 删除 Y-tree 反事实分叉全链路（`rollouts/forking.py`、`fork_rank_loss`、采样替代分支）、根级 RLOO 控制变量（`betweenCausalBeta`）、单战斗截断 GAE（`combatLambda`）、分域 RMS 与 `combatPolicyShare`、Critic `1/√L` 加权、`minCriticEv`/`critic_bss` 硬否决以及旧 V5 YAML。
- 检查点格式升至 `autospire-checkpoint-v8`（新增可选 `ema_model.pt`），不保留 `v7` 或 V5 字段兼容分支。

### 2. 通关主导里程碑塑形奖励（零 Rust 重编）
- 直接利用 `PyFrame` 已暴露的 `floors`、`bosses`、`cleared_act3_first_boss`、`player_hp_fraction` 在 Python 层按步增量计算 `r_t`：每过一层 `+0.02`，一幕首领 `+0.10`，二幕首领 `+0.50`，A10 三幕首领 `+1.50`，最终通关 `+4.00`。
- 不引入任何 HP/遗物/卡牌升级手工塑形；支持 `progressScale` 与 `withholdProgressUntilWin` 供后期退火回纯胜率目标。

### 3. HL-Gauss 128-bin 分布 Critic + 三辅助头 + 共享主干梯度
- 主价值头输出 128-bin HL-Gauss 分布（覆盖 `[-0.5, 7.5]`，`σ = 0.75·Δbin`），以 GAE λ-return `R_t = A_gae_t + V_frozen_t` 的高斯核投影做交叉熵监督，期望值作为 `V(s)`，所有步等权 `1.0`。
- 并联三个轻量辅助读出头：`win`（终局胜率 BCE，权重 `0.25`）、`remaining_floors`（归一化剩余楼层 SmoothL1，权重 `0.10`）、`end_of_combat_hp`（战斗结束血量 SmoothL1，仅战斗步，权重 `0.10`）。
- 默认 `stopGradient: false` 允许 Critic 与辅助头联合塑造共享公开编码器表征（保留配置开关）；Critic 进阶条件化增加连续 `ascension / 10` 标量投影与零初始化 `(character, ascension)` 残差，防止单角色 A10 样本污染其他角色。

### 4. 全场景统一单尺度连续 GAE + 全局优势标准化 + 有上限对称熵
- 取消战斗/局外分域 GAE 与分域 RMS，整局所有步共享同一条连续 GAE 链（默认 `γ = 1.0, λ = 0.99`，支持可选 `monteCarloMix`）。
- 优势按整轮所有选择步统一标准化并设置下限 `advantageStdFloor = 0.1` 防止全败局除零放大。
- 战斗与局外采用对称温和熵（`0.01 / 0.01`），并对局外多选项步施加归一化熵上限门控（`betweenEntropyCeiling = 0.35`，超过即关闭该步熵奖励），防止把选牌/商店洗成噪声。

### 5. 稳定 PPO、分层打乱分批、KL 早停解耦与 EMA 评测
- `updateMinibatches = 2`，按 `(character, ascension)` 分层并基于每轮确定性种子打乱分批，确保保底复习与各进阶样本均匀落入所有小批。
- Actor 触发 `approx_kl > target_kl` 时，仅冻结 Actor 与共享主干，使用 `critic_trunk_grad = False` 独立继续更新 `model.critic` 参数，彻底避免 Critic 漏看小批。
- 维护偏置修正 EMA 阴影权重（`emaDecay = 0.999`，有效衰减 `min(d, (1 + s) / (10 + s))`），随 `autospire-checkpoint-v8` 持久化为 `ema_model.pt`，默认用于训练期贪婪评测与独立 `autospire eval`。
- 优化器默认启用 Cosine 学习率退火（`warmupUpdates = 32, decayUpdates = 4096, minLearningRateRatio = 0.2`）。

### 6. 平滑相邻进阶课程与健康回退
- 取消 `minCriticEv` 硬门槛，晋级严格由贪婪评测胜率（常规 `≥ 55%` 连续 2 次，或 `≥ 85%` 级联）驱动。
- 采样配额改为平滑四档确定性配比：常规 `55% f / 20% f-1 / 15% f+1 / 10% retention`；新晋后 `cooldownRounds = 32` 轮保护 `45/40/5/10`；若 `f > 0` 近期窗口（`≥ 64` 局）采样胜率跌破 `10%` 或贪婪评测较该阶峰值下跌超过 `25pp`，自动进入健康回退 `35/55/0/10` 直至恢复至 `≥ 18%`。

## 后果

- 正面：彻底消除 Critic 系统性低估偏差、跨战斗信用断裂、局外熵放大与小批耦合 Bug；算法结构从多套启发式拼接收敛为标准 PPO + 连续 GAE + HL-Gauss + 辅助头 + EMA；零 Rust 修改即可直接启动 G4 从 0 训练。
- 代价：放弃 V5 检查点与配置向后兼容，需从 A0 随机初始化重新训练；在 `L8 D256` 2048 轮完整实验验证前，暂不引入 Failure-Driven Restarts 或 L12 扩容。
