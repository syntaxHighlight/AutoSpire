---
id: task-048
title: 同步 V3 仪表盘指标、文档、ADR 与全仓集成验收
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-047]
parent: architecture-and-training-v3
---

# 同步 V3 仪表盘指标、文档、ADR 与全仓集成验收

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)。

## 目标与上下文

V3 新增了场景 MoE、4 套 ActionHead、4 头 A10 Critic、双环自适应 LR/熵、步数自适应 GAE 与独立蒸馏实验。本工单补齐仪表盘指标提取与中文配置翻译，同步项目架构/训练文档与新 ADR，并执行全仓验证与独立只读审查。

## 修改范围

- `src/autospire/training/run_metrics.py`、`configs/dashboard.json`（及 `deploy/dashboard-worker/sync-ui.sh` 同步本地静态产物）
- `docs/architecture.md`、`docs/training-guide.md`、`docs/adr/0003-rloo-combat-gae-and-privileged-critic.md`、`docs/adr/0004-v3-scene-moe-and-distillation.md`（新增）
- `tests/autospire/test_dashboard.py`、`deploy/dashboard-worker/test/dashboard_ui.test.mjs`

## 验收条件

- [x] `run_metrics.py` 与 `configs/dashboard.json` 完整提取并翻译新增 V3 指标与配置字段（`opt/lr_scale`、`opt/lr_cap`、`opt/desired_kl`、`signal/combat_entropy_target`、`signal/between_combat_entropy_target`、`critic/critic_q4_ev`、`critic/critic_q4_mc_ev`、`critic/effective_combat_lambda`、`distill/policy_kl`、`distill/critic_bce` 等），`sync-ui.sh` 产物与源文件字节一致。
- [x] 同步 `docs/architecture.md`、`docs/training-guide.md`，新建 `docs/adr/0004-v3-scene-moe-and-distillation.md` 并在 ADR-0003 中标注演进链接。
- [x] 全仓校验（`ruff`、`ty`、Rust `build_campaign.py --test --offline`、`pytest tests/autospire tests/kernels`、`node --test deploy/dashboard-worker/test/*.test.mjs`、C# `Sts2Bridge.Tests`）全部通过。

## 验证入口

- `bash deploy/dashboard-worker/sync-ui.sh && cmp -s src/autospire/training/dashboard_ui.html deploy/dashboard-worker/public/index.html && cmp -s configs/dashboard.json deploy/dashboard-worker/public/dashboard-config.json`
- `uv run ruff check src tests && uv run ty check src`
- `PYTHONPATH=. uv run pytest -q tests/autospire tests/kernels && node --test deploy/dashboard-worker/test/*.test.mjs`
