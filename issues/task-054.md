---
id: task-054
title: 重构蒸馏模块（原子提交、帧解包、指标分离）并修复招式映射、内存预算与 A10 安全
status: todo
category: bug
triage: ready-for-agent
depends_on: [task-049, task-051, task-052, task-053]
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **04、19、20**，落实结构性简化 **#1（蒸馏与 RL 共享提交/解包、分离蒸馏指标）** 与用户决策 **#2（蒸馏不涉及 A10 且代码层防御 `q3` 错位监督）**。

## 独占修改范围

- `src/autospire/training/distill.py`
- `src/autospire/training/console.py`
- `src/autospire/training/run_metrics.py`（仅蒸馏指标适配，串行于 `task-053` 之后）
- `tests/autospire/test_distill.py`、`tests/autospire/test_dashboard.py`

## 验收条件

- [ ] (**04**) 蒸馏复用与 RL 同源的不可分割更新提交与取消顺序，屏障控制中断测试证明真实清单、`optimizer.step`、模型权重与课程来自同一轮。
- [ ] (**19**) 未知招式使用独立缺失哨兵并同步过滤招式与敌人行号，不回退到第 0 招；删除缺少映射依据时按数量猜顺序的分支。
- [ ] (**20**) 蒸馏复用 RL 微批不可行判定，严格遵守 `training_memory_budget_bytes` 并在单步不可行时报错而非强制前向。
- [ ] (**用户决策 #2**) 当 3 头教师监督 4 头学生且步处于 A10（`dual_boss=True`）时自动屏蔽 `q3`（与 `q4`）监督，杜绝跨事件对齐；默认配置上限为 A9。
- [ ] (**简化 #1**) 复用 `task-052` 抽出的共享梯度提交与 11 元组原生帧解包，删除假模型代理、只写生产者计数与丢弃的空元组；蒸馏事件不再伪造 `successor_loss=0` 或将 KL/BCE 复制成 RL 损失，控制台与 `RunCache` 正确消费蒸馏指标。
- [ ] 补齐留出帧跨阶段 KL/BCE 收敛测试及真实蒸馏事件→控制台/面板测试，`ruff` / `ty` / `pytest` 全部通过。
