---
id: perf-064
title: 主线接入 Actor GPU 驻留 H 复用给 Learner Critic 并完成第 2 轮 L4 验收
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-063]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-2-轮phase-2perf-063perf-064-whole-actor-single-cuda-graph-与主线-b2-gpu-驻留-h-复用)

## 背景与现状

Learner 中 `targets.critic_inputs` 耗时 **397 ms/轮**，其唯一目的是在 `no_grad` 下重跑一遍 8 层 Actor 主干产出归一化可见表征 `H`（`summary + visible_entities`）喂给 Critic。而 Actor 在采样 `_score_decisions`（`recipe_policy.py:1179`）时已经算出了逐行完全一致的 `context_packed`（`RMSNorm` 逐行独立），每轮可见 `H` 仅占 ~108 MB（BF16）或 ~216 MB（FP32），完全可以直接驻留 GPU 供 Learner Critic 零拷贝消费。

## 改造范围

1. **Actor GPU 驻留 `H` 缓冲与 Learner 复用（B2 主线化）**：
   - Actor 整图出口将 `context_packed` 的可见行（`summary + visible_entities`）D2D 写入预分配的 GPU 驻留缓冲（按步索引寻址，零额外前向算力、零 D2H/H2D）。
   - Learner Critic 直接读取驻留 `H` 作为 `packed_visible` 与可见敌人/房间锚点，保留隐藏地图房间 `room_hidden_batch` 的轻量编码，并保留离线/单测及 `debug_validation` 下的重算对照回退路径。
   - Lag 0 下数值严格等价；Lag 1 下 Critic 消费与行为策略同版本的 `H(\theta_{t-1})`（Critic 自身 3 层参数与 HistoryEncoder 仍用最新 $\theta_t$ 训练）。
2. **第 2 轮 L4 + Metal 端到端实机验收**：
   - 在单台 Colab L4 上执行无探针多种子同机对照（20M BF16、16×4、3+6+1、Lag 0/1 各 ≥ 3 种子），同步运行 `scripts/bench_root.py` 与 `scripts/bench_gpu.py learner --fusion --sync-stages`。
   - 专项验证 Lag 0 下复用 `H` 与重算 `H` 数值一致，以及 Lag 1 下 `critic_explained_variance` 正常无退化。
   - 释放云端实例并执行 `colab sessions` 核实无活动会话；完成本地 Metal 短轮、5 角色评估与检查点恢复回归。

## 验收条件

- [ ] **端到端硬验收（L4 无探针多种子）**：Lag 1 有效提交达到 **≥ 2,200 决策/s**（冲刺 2,800+），零失败/重试/递归异常，Lag 0 `H` 数值严格等价、Lag 1 `critic_explained_variance` 健康，峰值活跃显存符合预算。
- [x] **诊断参考**：`scripts/bench_root.py` 热态整批墙钟从 5.84 ms 压至 **≤ 2.5 ms**，Learner `targets.critic_inputs` 显著下降。
- [x] 本地静态检查、`pytest` 与 Metal 短轮恢复全通过；远端 L4 实例已释放且无活动会话；报告与 JSON 摘要写入 `reports/native-rollout-round2-20261214.md` 与 `.json`。

## 第 2 轮进度 · 2026-12-14

已接入 FP32 轮级 H、跨流交接、Critic 复用和调试重算。CPU 原生 91 步、3,823 行对拍最大绝对差 7.15×10⁻⁷。前置 perf-063 未关闭。

初版本地 ruff、ty 通过，pytest 939 通过、80 跳过，Metal 续训、评估和恢复通过。前次 L4 运行时 HTTP 404，已释放。

### 替代 L4 实测

同台 L4 两版 Lag 0/1 各 3 个种子。修复后 Lag 1 为 1,326.0 决策/s，低于 2,200。Lag 0 为 885.5。零失败、重试、截断和递归异常，峰值在 8 GiB 内。根批热态 2.339 ms，Critic 输入由 398.655 降至 45.037 ms。Lag 0 融合档 8 对拍 154,732 行，最大绝对差 0.02588055，相对 L2 0.00154539，严格一致性未过。Lag 1 解释方差均值由 -0.011703 变为 -0.012787，尚不能证明无退化。硬验收保持开放。

修复后 L4 目标测试 114 通过。本地 ruff、ty 通过，pytest 941 通过、80 跳过，Metal 续训、五角色评估和恢复通过。替代首台 404 已释放，换名重试成功，验收后已停机并确认无活动会话。[报告](../reports/native-rollout-round2-20261214.md) · [JSON](../reports/native-rollout-round2-20261214.json)

2026-12-19：12-14 旧 20M 吞吐预估门槛未达标且已被后续架构演进取代，按维护者确认取消。
