---
id: task-038
title: 修正存储监控、观战路径、面板进度口径与图表刷新缓存
status: done
category: bug
triage: ready-for-agent
depends_on: [task-030]
parent: code-quality-remediation
---

# 修正存储监控、观战路径、面板进度口径与图表刷新缓存

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#22`、`#23`）。

## 目标与上下文

1. **监控与观战语义不一致（`#22`）**：`storage.py`（L540-588, L666-707）在关闭面板或面板分桶时无法判断实验已完成而误报 `running`/`stalled`；`cli/play.py`（L318-329）未复用裸名与 `--storage` 路径解析规则；`cli/play.py`（L65-68, L81-94）无 Critic 估值时在前端显示 `0.000`。
2. **指标口径混淆与缓存漏刷（`#23`）**：训练将动态终局回报记为 `mean_progress`（`online_outcomes.py` L224-232, L295-317），而评估 `mean_remaining_progress` 使用原生进度（`trajectory.py` L53-77）；`run_metrics.py`（L402-455）对跨段 `rloo_started` 增量合并配置，关闭的可选参数残留在当前配置中；`dashboard_ui.html`（L2583-2611）的 `computeChartDataSig` 在中间值原地替换或调整标记换轮时可产生哈希碰撞跳过重绘。

## 验收条件

- [x] 训练归档提供明确的完成证据；关闭面板或面板分桶时，`autospire storage watch` 仍能准确识别已完成状态，证据不足时显示未知，且不把旧 run 误判为新 run。
- [x] `play` 共用本地实验解析（覆盖裸名、显式 `./` 路径、本地 `--storage` 根与 S3）；无估值时界面显示不可用（如 `—`），不伪造 `0.000`，同时维持采样权重过滤不引入特权输入。
- [x] 日志与仪表盘明确分列“原生进度”与“训练回报”，同一轨迹在不同通关率下原生进度保持不变。
- [x] `run_metrics.py` 按最新训练段替换当前配置并保留历史段快照，扩展 `tests/autospire/test_dashboard.py` 覆盖关闭 `target_kl`/自适应熵后的续训展示。
- [x] 修复 `dashboard_ui.html` 图表数据签名/版本机制，使中间点数值替换与调整标记轮次变更必触发重绘；在 `dashboard_ui.test.mjs` 补齐对应反例并保留交互中延迟刷新的行为。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_storage.py tests/autospire/test_play_server.py tests/autospire/test_dashboard.py`
- `node --test deploy/dashboard-worker/test/*.test.mjs`
