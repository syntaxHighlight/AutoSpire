# RL 算法 v2 规格（HL-Gauss Critic、双时间尺度逐决策信用、分域熵与 PPO 裁剪）

日期：2026-12-08
关联工单：[model-023](../issues/model-023.md) · [model-024](../issues/model-024.md) · [model-025](../issues/model-025.md)

## 1. 背景与目标

基于 v8 26M 五角色 2,009 轮长跑复盘（`rloo-all-characters-v8-26M-16x4`）：

- 非战斗决策（选牌、商店、篝火、事件、路线）在 R1996 已发生严重熵坍缩：`89.6%` 决策的最大动作概率 `p > 0.98`，平均选择概率 `0.960`（战斗侧 `p > 0.98` 为 `68.7%`，平均 `0.881`），导致同开局平局率从 `12.4%` 爬升至 `40–42%`。
- 旧 `critic_credit.py` 将整段非战斗区间赋予单一常数优势，区间内的选牌/买牌/升级/选路无法区分贡献；同时 `A_RLOO + w * (GAE - baseline)` 在平局组（`A_RLOO = 0`）仍减去高方差整局 MC 残差，引入噪声。
- 标量 MSE Critic 在 `[0, 1]` 离散剩余进度上梯度易受极端局影响，且 `combat_survival` 辅助头仅对战斗提供微弱常量目标 `10/191`，已无保留价值。
- `maxPolicyLag: 1` 下仅存在单侧 detached 重要性截断，无双向 PPO 裁剪，也不支持按需配置多 epoch 复用；`configs/training/rloo-all-characters.yaml` 亦未启用 `maxGradNorm` 与学习率调度。

### 本版目标

1. **分布 Critic（HL-Gauss）+ TD(λ) 价值目标 + 移除 `combat_survival`**：将 `CriticHead` 改为 `[0, 1]` 区间上的 HL-Gauss 分类头（默认 `bins=51`，$\sigma = 0.75 \Delta$），以交叉熵拟合双时间尺度 $\text{TD}(\lambda)$ 目标；彻底移除 `survival_readout` 与 `combat_survival` 目标/指标。
2. **双时间尺度逐决策信用与无偏凸混合**：非战斗区间内改为逐决策 GAE（跨战斗视为 1 步宏观跃迁）；优势采用无偏凸混合 $(1 - w) A^{\text{RLOO}} + w A^{\text{GAE}}$，并支持按阶段保底 RMS 缩放（`advantageNormFloor`）。
3. **分域熵正则、Logit Softcap 与分域策略归一化**：在模型前向与训练重评分中对称加入可选 `logitSoftcap`；计算逐决策精确策略熵并分别施加战斗/非战斗熵权重；支持 `policyReduction: balancedByPhase` 防止长战斗淹没非战斗构筑梯度。
4. **PPO 双向比率裁剪与可配置 `updateEpochs`**：替换单侧 detached 重要性截断为标准 PPO 裁剪目标（`ppoClipEpsilon`），支持 `updateEpochs >= 1`（本机默认 `1`），同步上报 `approx_kl`、`ppo_clip_fraction` 与分域熵/平均选择概率。
5. **保留原生里程碑奖励与后继预测**：不修改 `native_progress_score`，保留 `difference_loss` 与非对称 PCGrad 机制；在默认五角色配置中启用 `maxGradNorm` 与余弦学习率衰减。

### 非目标

- 不更改游戏原生剩余进度奖励函数（`native_progress_score`）。
- 不保留旧版标量 Critic 或 `combat_survival` 检查点/字段兼容分支（遵循项目开发阶段契约策略）。
- 不引入 ANE/CoreML 采样路径。

---

## 2. 数学与接口契约

### 2.1 HL-Gauss 分布 Critic（`src/autospire/mlx_model/critic.py`）

- 配置：`ModelConfig.critic.bins: int = 51`（最小 `2`）。
- 支撑域：`[0.0, 1.0]` 均匀划分为 $B$ 个桶，边为 $e_k = k / B$（$k = 0, \dots, B$），桶宽 $\Delta = 1 / B$，桶中心 $c_k = (k + 0.5) / B$，平滑标准差 $\sigma = 0.75 \Delta$。
- 目标分布：给定标量目标 $y$，先截断至 $\tilde{y} = \operatorname{clip}(y, 0, 1)$，计算截断高斯在各桶内的质量
  $$m_k(\tilde{y}) = \Phi\!\left(\frac{e_{k+1} - \tilde{y}}{\sigma}\right) - \Phi\!\left(\frac{e_k - \tilde{y}}{\sigma}\right), \qquad p_k(\tilde{y}) = \frac{m_k(\tilde{y})}{\sum_{j=0}^{B-1} m_j(\tilde{y})}.$$
- 头结构：移除 `survival_readout`；`readout = nn.Linear(output_width, bins)`，权重初始化为 `0.01 * weight`、偏置 `0`；`forward_packed` 返回 `[N, bins]` FP32 logits。
- 期望值与损失：
  $$\hat{V}(z) = \sum_{k=0}^{B-1} \operatorname{softmax}(z)_k \cdot c_k, \qquad \mathcal{L}_{\text{HL}}(z, y) = -\sum_{k=0}^{B-1} p_k(\tilde{y}) \log \operatorname{softmax}(z)_k.$$
- 解释方差（EV）始终以 $\hat{V}(z)$ 对照真实剩余进度 MC 目标 $S - s_t$ 计算，确保评估基准平稳可比。

### 2.2 双时间尺度逐决策信用与 TD(λ) 目标（`src/autospire/training/critic_credit.py`）

设一局包含 $T$ 个已结算决策 `steps[0..T-1]`，每步含 `(score_before, in_combat, battle)`（移除 `battle_survived`），终局总分为 $S$，组留一优势为 $A^{\text{RLOO}}$，冻结 Critic 期望值为 $V_0, \dots, V_{T-1}$。

按连续 `(in_combat, battle)` 将轨迹划分为若干区间 $[a, b)$，自后向前遍历（初始 `outer_score = S`, `outer_value = 0.0`, `outer_gae = 0.0`）：

1. **战斗区间（`in_combat == True`）**：
   - 区间出口边界为 $(s_{\text{next}}, V_{\text{next}}) = (s_b, V_b)$（若 $b < T$）或 $(S, 0)$（若 $b = T$）；区间内 `combat_gae = 0.0`。
   - 对 $t = b - 1, \dots, a$：
     $$\delta_t = (s_{\text{next}} - s_t) + V_{\text{next}} - V_t, \qquad A^{\text{GAE}}_t = \delta_t + \lambda_{\text{cbt}} \cdot \text{combat\_gae},$$
     更新 `combat_gae = A_GAE[t]`，$(s_{\text{next}}, V_{\text{next}}) \leftarrow (s_t, V_t)$。
2. **非战斗区间（`in_combat == False`）**：
   - 区间末步 $b - 1$ 跨越后续所有相邻战斗区间直连下一非战斗入口（或终局）$(s_{\text{outer}}, V_{\text{outer}})$：
     $$\delta_{b-1} = (s_{\text{outer}} - s_{b-1}) + V_{\text{outer}} - V_{b-1}, \qquad A^{\text{GAE}}_{b-1} = \delta_{b-1} + \lambda_{\text{btw}} \cdot \text{outer\_gae}.$$
   - 区间内其余步 $t = b - 2, \dots, a$ 逐决策连接下一步 $t + 1$：
     $$\delta_t = (s_{t+1} - s_t) + V_{t+1} - V_t, \qquad A^{\text{GAE}}_t = \delta_t + \lambda_{\text{btw}} \cdot A^{\text{GAE}}_{t+1}.$$
   - 区间结束后更新 $(s_{\text{outer}}, V_{\text{outer}}, \text{outer\_gae}) \leftarrow (s_a, V_a, A^{\text{GAE}}_a)$。
3. **$\text{TD}(\lambda)$ 价值目标**：对所有 $t \in [0, T)$，
   $$y^{\text{TD}(\lambda)}_t = \operatorname{clip}\!\left(V_t + A^{\text{GAE}}_t,\ 0.0,\ 1.0\right).$$
4. **无偏凸混合优势**：令 $w_t = w_{\text{cbt}}$（战斗）或 $w_{\text{btw}}$（非战斗），
   $$A^{\text{raw}}_t = (1 - w_t) \cdot A^{\text{RLOO}} + w_t \cdot A^{\text{GAE}}_t.$$
5. **保底 RMS 归一化（可选，`advantageNormFloor: float | None = None`）**：
   - 设为正数 $\sigma_{\min}$ 时，按阶段（有 Critic 信用步时分战斗/非战斗，否则全局）对所有活跃策略选择决策计算 $\sigma_p = \sqrt{\frac{1}{|p|}\sum_{i \in p} (A^{\text{raw}}_i)^2}$，不减均值，仅缩放 $A_i = A^{\text{raw}}_i / \max(\sigma_p, \sigma_{\min})$，保留精确零点与正负号，同时避免极小噪声被放大。

### 2.3 Logit Softcap 与精确逐决策熵（`src/autospire/mlx_model/recipe_policy.py`）

- `ModelConfig.logit_softcap: float | None = None`（非空时须 $> 0$）。
- 在 `_read_training_decisions`（根动作打分，采样与训练共用）及 `_prefix_log_probs`（多选前缀打分，采样与训练共用）的 `log_softmax` 之前应用：
  $$\tilde{z} = C \cdot \tanh(z / C).$$
- 逐决策策略熵：
  - 根动作分布熵 $H_{\text{root}} = -\sum_k p_k \log p_k$（使用 `mx.where(p > 0, p * lp, 0.0)` 防止下溢产生 NaN），在 `_read_training_decisions` 中按决策向量化一次规约。
  - 若所选根动作含多选前缀（`len(legal) > 1`），累加已采样前缀步分布熵 $H_{\text{prefix}}$。
- `RLOOModel.training_batch_losses` 返回 3 元组 `(policy_logps, difference_losses, policy_entropies)`。

### 2.4 分域策略归一化、熵正则、PPO 裁剪与多 Epoch（`src/autospire/training/rloo.py`）

新增 `RLOOOptions` 配置字段：

| YAML 键 | 字段名 | 默认值 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `ppoClipEpsilon` | `ppo_clip_epsilon` | `None` | `None` 或 `> 0` | 双向 PPO 裁剪 $\epsilon$ |
| `updateEpochs` | `update_epochs` | `1` | 整数 `>= 1`；`> 1` 须配 `ppoClipEpsilon` | 同轮数据优化 epoch 数 |
| `policyReduction` | `policy_reduction` | `"episodeSum"` | `episodeSum \| perDecision \| balancedByPhase` | 策略损失规约方式 |
| `advantageNormFloor` | `advantage_norm_floor` | `None` | `None` 或 `> 0` | 分阶段保底 RMS 归一化下限 |
| `combatEntropyWeight` | `combat_entropy_weight` | `0.0` | `>= 0` | 战斗策略熵奖励权重 |
| `betweenCombatEntropyWeight` | `between_combat_entropy_weight` | `0.0` | `>= 0` | 非战斗策略熵奖励权重 |

- **PPO 目标**（启用 `ppo_clip_epsilon` 时）：
  $$\Delta_t = \operatorname{clip}(\log \pi_\theta - \log \pi_{\text{old}}, -20, 20),\quad r_t = e^{\Delta_t},\quad \mathcal{L}^{\text{pol}}_t = -\min\!\left(r_t A_t,\ \operatorname{clip}(r_t, 1 - \epsilon, 1 + \epsilon) A_t\right).$$
- **分域策略与熵缩放**：
  - `episodeSum`：保持按局缩放 `1 / (G * K)`（兼容小单测数值断言）。
  - `perDecision`：按活跃策略决策总数 `1 / N_act` 归一。
  - `balancedByPhase`：战斗与非战斗均存在时，战斗决策乘 `0.5 / N_cbt`，非战斗决策乘 `0.5 / N_btw`；仅单一阶段存在时退化为 `1 / N_act`。
  - 熵项始终按所在阶段策略选择决策平均后乘以对应权重：
    $$\mathcal{L}_{\text{ent}} = -w^{\text{ent}}_{\text{cbt}} \cdot \bar{H}_{\text{cbt}} - w^{\text{ent}}_{\text{btw}} \cdot \bar{H}_{\text{btw}}.$$
- **多 Epoch 流程**：
  - 轮初一次无梯度 Critic 前向获取冻结 $V^{(0)}$，据此一次性计算全部轨迹的 $\text{TD}(\lambda)$ 目标与优势（及保底 RMS 缩放）；单 cohort 场景在 epoch 0 复用已算历史前向读出，零重复开销。
  - 循环 `epoch in range(update_epochs)`：epoch 0 在 `debug_validation and not stale_behavior` 时执行行为 logP 审计；epoch >= 1 自动以 `stale_behavior=True, audit_behavior=False` 针对固定 `behavior_logs`、`advantages`、`td_targets` 进行 PPO 裁剪更新与 Critic 更新，并在每次更新后推进 `scene_encoder_ema`。
  - `online.py` 的 `optimizer_updates` 仍按已发布策略版本（每轮 +1）递增，保持 `maxPolicyLag: 1` 语义不变；优化器内部 step 随实际更新次数递增。

### 2.5 配置身份与观测指标

- `TrainingConfig.experiment_id`：
  - 将 `identity["critic_target"]` 更新为 `"hl-gauss-td-lambda-v2"`。
  - 将新增训练字段纳入 `_TRAINING_IDENTITY_DEFAULTS` 参与实验身份哈希。
- `RLOOMetrics` / `events.jsonl` / `console.py` / `dashboard.py` / `dashboard_ui.html`：
  - 移除 `critic_combat_survival_loss` / `criticCombatSurvivalLoss` / `critic/combat_survival_loss`。
  - 新增 `combat_entropy`、`between_combat_entropy`、`combat_mean_prob`、`between_combat_mean_prob`、`ppo_clip_fraction`、`approx_kl`（及对应 camelCase JSON 键与 `signal/`、`opt/` 面板曲线）。

---

## 3. 默认生产配置调整

- `configs/models/scene-20m-mingru-critic.yaml`：
  - `logitSoftcap: 15.0`
  - `critic.bins: 51`
- `configs/training/rloo-all-characters.yaml`：
  - `maxGradNorm: 3.0`
  - `learningRateSchedule: constant`，`warmupUpdates: 16`（课程晋级期间保持恒定学习率）
  - `ppoClipEpsilon: 0.2`，`updateEpochs: 1`
  - `policyReduction: balancedByPhase`，`advantageNormFloor: 0.02`
  - `combatEntropyWeight: 0.005`，`betweenCombatEntropyWeight: 0.02`
  - `criticValueWeight: 0.5`，`criticValueReduction: balancedByPhase`，`criticWarmupRounds: 32`
  - `combatCreditWeight: 0.5`，`betweenCombatCreditWeight: 0.5`，`combatLambda: 0.95`，`betweenCombatLambda: 0.9`
  - 优化器路由：`critic.readout.weight`（HL-Gauss 分类输出头）归入伴生 AdamW，隐藏层 2D 矩阵走 Moonlight Muon。

---

## 4. 验收标准

- [x] **A1（HL-Gauss Critic & 移除 survival）**：`CriticHead` 输出 `[N, bins]` logits，HL-Gauss 目标概率归一且精确匹配期望值与交叉熵单测；代码中无 `combat_survival` / `survival_readout` / `battle_survived` 残留。
- [x] **A2（双时间尺度逐决策信用 & TD(λ)）**：非战斗区间内各步优势可逐决策区分，跨战斗 1 步宏观跃迁在 $\lambda_{\text{btw}} = 1$ 时精确伸缩至 MC 优势；凸混合在平局组无 MC 残差泄漏；$\text{TD}(\lambda)$ 目标截断于 `[0, 1]` 且按阶段保底 RMS 缩放保留零点与符号。
- [x] **A3（Logit Softcap & 精确熵）**：采样与训练前向应用同一 `logitSoftcap`，`--debug-validation` 行为审计误差 `0.0001 < 0.005`；单测验证根动作与多选前缀熵精确值及分域熵梯度方向。
- [x] **A4（PPO 裁剪 & 多 Epoch & 分域策略权重）**：PPO 双向裁剪在超界时梯度归零、在 `r=1` 时与 REINFORCE 梯度一致；`updateEpochs=2` 更新两次且 `approx_kl` / `ppo_clip_fraction` 有限合理；`balancedByPhase` 平衡战斗与非战斗梯度权重。
- [x] **A5（全量测试与在线冒烟）**：`tests/autospire` 与 `tests/kernels` 全通过（`838 passed, 30 skipped`），改动文件 `ruff check` 零告警；5 角色 `--debug-validation` 实跑 2 轮验证所有 v2 指标与行为审计通过，面板与控制台可正常解析渲染。
