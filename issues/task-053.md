---
id: task-053
title: 修复仪表盘稀疏指标采样、交互刷新防过期、检查点回跳与完成语义
status: todo
category: bug
triage: ready-for-agent
depends_on: [task-049]
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **12（面板侧）、29、30、31** 以及面板测试徽标集合断言，并同步 `sync-ui.sh`。

## 独占修改范围

- `src/autospire/training/run_metrics.py`
- `src/autospire/training/dashboard_ui.html`
- `deploy/dashboard-worker/src/index.mjs`、`deploy/dashboard-worker/src/series.mjs`
- `configs/dashboard.json`（及 `sync-ui.sh` 生成物）
- `tests/autospire/test_dashboard.py`、`deploy/dashboard-worker/test/dashboard_ui.test.mjs`、`deploy/dashboard-worker/test/worker.test.mjs`

## 验收条件

- [ ] (**29**) Python `run_metrics.py` 与 Worker `series.mjs` 在采样预算内为稀疏指标（如仅在晚期出现的 `critic/critic_q4_mc_ev`）保留首末有效点，两端共用同一稀疏夹具通过验证。
- [ ] (**30**) 图表交互期间若最新签名回到已显示版本（A→B→A），清空待刷新槽或松手时按当前状态重绘，不回放过期数据 B。
- [ ] (**31**) 检查点页面回跳按精确实验名选中训练实验，不被同名基准实验（如 `bench--trial` vs `exp--bench--trial`）截胡。
- [ ] (**12 面板侧**) 本地面板与 Worker 结合显式完成事件判断运行完成状态，不再仅凭达到目标轮号误报完成。
- [ ] 修正 `dashboard_ui.test.mjs` 徽标集合断言，`sync-ui.sh` 字节一致，`test_dashboard.py` 与 Worker 全部测试通过。
