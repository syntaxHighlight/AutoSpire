---
id: task-063
title: 实现极简 V4 离线软标签 Bootstrap 预热入口与指标/面板同步
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-056, task-062]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的离线冷启预热能力（US-1）：以约 250–400 行的极简离线软标签 Bootstrap 预热入口彻底替代已删除的 2,074 行在线 `distill.py`，让任意 V4（及未来架构）实验从 `autospire-bootstrap-v1` 语料快速预热策略与 4 头 Critic 后无缝接力在线 RL，并同步控制台与仪表盘指标。

## 必要上下文

- `task-056` 已建立 `autospire-bootstrap-v1` 软标签语料格式（`(seed, character, ascension, sim_version)` + 每步 `(chosen_ordinal, action_counts, log_probs_f16, q_probs_f16)`）与导出器；
- `task-058` 已删除旧 `distill.py`；`task-062` 已完成 V4 主线打包、单 Slab、优化器与 `autospire-checkpoint-v6`。
- 离线 Bootstrap 不做在线双模型 DAgger，仅作为高质量冷启预热：利用 Rust `spire-sim` 满核确定性重放语料生成 V4 原生帧，直接复用 V4 主线 `prepare_training_batch`、Forward-KL（按 `combatPolicyShare` 均衡）+ 4 头按幕掩码 Critic 软 BCE 与 `commit_gradient_step` 训练若干 epoch，产出标准 `autospire-checkpoint-v6` 供 `autospire train --init-from` 接力 RL。

## 交付范围

- **离线重放与预热训练模块**（如 `src/autospire/training/bootstrap.py` + `autospire bootstrap` CLI 子命令）：
  - 读取本地或 S3/R2 上的 `autospire-bootstrap-v1` 语料，校验 `sim_version` 与每步 `len(legal_actions) == K`、`chosen_ordinal < K`（不匹配即 Fail-Fast）；
  - 使用 Rust 线程池并行重放生成 V4 原生帧，复用主线微批规划、单 Slab 预取、`commit_gradient_step` 与原子检查点发布（标记 `experimentKind: "bootstrap"`，禁止 `autospire resume`，支持 `autospire train --init-from` 接力 RL 并继承课程状态/初始权重）；
  - 支持配置预热 epoch 数、学习率调度（cosine/warmup）与可选留出贪心评估。
- **指标、控制台与 Dashboard 清理/同步**：
  - 清理 `run_metrics.py`、`console.py`、`configs/dashboard.json` 与 `dashboard_ui.html` 中已删除的后继损失/PCGrad/旧在线蒸馏字段，接入简洁的 V4 RL 与 Bootstrap 预热指标（`bootstrap_policy_kl`、`bootstrap_critic_bce` 等）。

## 验收条件

- [x] `autospire bootstrap` 能读取 `task-056` 导出的 `autospire-bootstrap-v1` 语料，通过 Rust 确定性重放完成 V4 策略 Forward-KL 与 4 头 Critic 软 BCE 预热，核心实现简洁高内聚且复用主线打包与梯度提交。
- [x] 端到端集成测试通过：`export bootstrap -> autospire bootstrap (产出 autospire-checkpoint-v6) -> autospire train --init-from (执行 V4 在线 RL 并完成跨轮 resume)` 全链路打通，且预热后留出帧 KL 与 Critic BCE 明显下降。
- [x] 语料版本不匹配或重放合法动作数错位时 Fail-Fast 报错，不静默跳过或截断。
- [x] `run_metrics.py`、控制台与仪表盘 UI/Worker 同步完成，所有校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire` 及 `bash deploy/dashboard-worker/sync-ui.sh && node --test deploy/dashboard-worker/test/*.test.mjs`。

## 验证证据

- `test_bootstrap_pretrain.py`、`test_bootstrap_cli.py`、`test_dashboard.py` 随全仓 `pytest -q tests/autospire tests/kernels`（1,285 passed, 0 failed）通过；Dashboard Worker/UI `node --test` 43/43 通过。
