---
id: task-055
title: 校准训练文档语义、全仓集成验收、独立复核与仪表盘部署
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-054]
parent: v3-code-quality-remediation
---

## 目标

对齐外审报告中的 4 项训练语义与文档（[architecture.md](../docs/architecture.md)、[training-guide.md](../docs/training-guide.md)、[0004-v3-scene-moe-and-distillation.md](../docs/adr/0004-v3-scene-moe-and-distillation.md)），运行全仓六维校验，派发空白上下文独立复核，清理临时报告或按需留档，推送主线并执行 `npx wrangler deploy` 部署线上仪表盘。

## 验收条件

- [x] 同步文档：明确蒸馏 A0–A9 对齐与 A10 `q3` 屏蔽、三头停训（仅作只读教师）、楼层奖励终局同构边界、省略 λ 与 `null` 默认值、组内平局非战斗残差优势公式及删去 `act_clear_rates` 的现行契约。
- [x] 全仓校验全部通过：`ruff`、`ty`、Rust `build_campaign.py --offline && --test --offline`、全量 `pytest tests/autospire tests/kernels`、`sync-ui.sh` + `node --test deploy/dashboard-worker/test/*.test.mjs`、C# `Sts2Bridge.Tests`。
- [x] 独立空白上下文 `reviewer` 审查通过（所有发现已修复并复验）。
- [x] 所有工单与规格勾选关闭，按意图分组提交并快进推送 `origin/main`，执行 `npx wrangler deploy` 验证线上版本生效。
