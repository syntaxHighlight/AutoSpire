# Critic 与信用分配 v2 规格（3 条件分幕 Boss 头、宏步 GAE 与双时间尺度信用）

状态：已完成（Implemented & Verified）

## 问题陈述

历史数据分进度切片显示，旧版 HL-Gauss `remaining_progress` Critic 的全局 EV（`0.667`）受进度项混淆严重，同进度切片内真实 EV 在一幕仅 `0.034–0.141`、二幕仅 `0.304`；同时战间信用分配为全轨迹平铺的纯 RLOO 标量，在三幕（EV `0.638`）未能剥离沉没历史噪声，且多辅助头（`act_remaining_progress`、`post_battle_hp`）增加了调参负担而缺乏直接对齐。

## 解决方案

重构 Critic 目标、Critic 训练损失与 Actor 双时间尺度信用分配，并升级检查点格式至 `autospire-checkpoint-v5`：
1. **3 条件分幕 Boss 概率头**：`q1 = P(beat Act 1 | s_t)`、`q2 = P(beat Act 2 | beat Act 1, s_t)`、`q3 = P(victory | beat Act 2, s_t)`（A10 双 Boss 归入 `q3`），按当前幕连乘还原边际概率 `1 >= p1 >= p2 >= p3 >= 0`。
2. **按角色自适应权重与分幕楼层退火**：跟踪每角色滑动过幕/通关率 `(r1, r2, r3)`，自动退火每幕楼层兜底权重 $u_m = \max(0, 1 - r_m / \tau)$ 并将 $(w_1, w_2, w_3)$ 从冷启动配比 `(0.25, 0.30, 0.45)` 平滑收敛至成熟配比 `(0.02, 0.03, 0.95)`，保留 `efficiencyPenalty = 0.03`，保证 $V(s_t)$ 与终局 $Y_i$ 严格同构。
3. **Critic 宏步 GAE 三头加权软 BCE**：基于 Phase A 冻结预测在战间宏步链（跳过战斗微步）上做高 $\lambda_{\text{critic}} = 0.985$ 三头加权掩码软目标 BCE 训练（初版草案中的同种子相对损失 $L_{\text{rel}}$ / `criticRelativeLossWeight` 已于后续主线精简移除）。
4. **双时间尺度 Actor 信用**：战斗内保持单场独立 `GAE(0.985)`；战间保留同种子分组 RLOO，升级为同种子残差因果基线 $A^{\text{between}}_{i,t} = (Y_i - V_{\text{frozen}}(s_{i,t})) - \beta^*_b(\overline{Y}_{-i} - V_{\text{frozen}}(s_{i,0}))$，其中各进度桶 $\beta^*_b$ 由上一轮批内经验最优协方差/方差比经 EMA 更新。

## 调用场景

1. **Phase A 冻结估值**：对每轮合格轨迹前向计算 3 头冻结 logits，还原 $(q_1, q_2, q_3)$ 与标量 $V_{\text{frozen}}(s_t)$，生成宏步 GAE 软目标与双时间尺度 Actor 优势。
2. **Phase B 联合反传**：对每个微批计算 3 头加权掩码软 BCE，并记录分头损失/EV 及新的 `credit_diagnostics`。
3. **检查点与仪表盘**：检查点升级为 `autospire-checkpoint-v5`，持久化 `actClearRates` 与 `adaptiveEntropyState`；同步更新仪表盘配置与前端 UI。

## 实现决策

- **核心数学模块（`task-013`）**：
  - `CriticCreditStep` 包含 `score_before`、`in_combat`、`battle`、`act`、`act_floor_fraction`、`decisions_so_far`。
  - `ActClearRates` 维护每角色最近 128 局有效局的 `(cleared_act1, cleared_act2, victory)`，进阶晋升时重置该角色窗口。
  - `macro_step_gae_targets` 仅沿战间宏步递推，战斗内步继承下一有效宏步目标（若无则取真实二值结果 `b_k`）；当 `critic_lambda == 1.0` 时严格退化为纯 MC。
  - `policy_advantages_v2` 在进度起点（$\beta = 1$）严格退化为纯同种子 RLOO，在 $\beta = 0$ 时退化为纯因果残差 $Y_i - V(s_{i,t})$；现行在线训练按进度桶采用上一轮经验最优 $\beta^*_b$ 的 EMA。
- **全链路集成（`task-014`）**：
  - `rloo_math.py`、`rloo.py`、`credit_diagnostics.py`、`recipe_collection.py`、`online.py`、`checkpoint.py`（`autospire-checkpoint-v5`）、`publication.py`、`config.py`、`configs/training/base.yaml`、`dashboard.py`、`dashboard_ui.html`、`deploy/dashboard-worker/public/dashboard-config.json` 与 `sync-ui.sh` 同步更新。
  - 更新 `docs/architecture.md`、`docs/training-guide.md` 与 `docs/adr/0003-rloo-combat-gae-and-privileged-critic.md`。

## 测试与验收

验证入口：`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`、`bash deploy/dashboard-worker/sync-ui.sh` + `cmp`、`node --test deploy/dashboard-worker/test/*.test.mjs`。

- [x] **CC-1**：`conditional_to_marginal` 满足 `1 >= p1 >= p2 >= p3 >= 0`；`state_value` 与 `terminal_return` 在 `u == (0,0,0)` 时严格同构；`ActClearRates` 序列化往返无损。
- [x] **CC-2**：`macro_step_gae_targets` 在 `critic_lambda == 1.0` 时退化为纯二值 MC，且战斗微步不触发 $\lambda$ 衰减；`policy_advantages_v2` 在 $\beta = 1$ 退化为纯 RLOO、在 $\beta = 0$ 退化为纯因果残差。
- [x] **CC-3**：`train_rloo` 与 `online` 端到端通过三头加权掩码软 BCE 更新且指标/诊断有限（早期草案 `L_rel` / `criticRelativeLossWeight` 已移除）；检查点 `autospire-checkpoint-v5` 往返加载通过；仪表盘 UI 与 worker 零漂移。

## 范围之外

- 不兼容 `autospire-checkpoint-v4` 旧检查点；不回退到战间全轨无 RLOO 模式。

## 补充说明

实施就绪；对应工单：`issues/task-013.md`、`issues/task-014.md`。
