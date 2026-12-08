---
id: model-025
title: 接入 RL v2 配置默认、观测面板指标、文档同步与端到端冒烟验证
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-023, model-024]
---

规格见 [RL 算法 v2 规格](../specs/rl-algorithm-v2-20261208.md)。

- 更新 `config.py` 实验身份与默认值、`configs/models/scene-20m-mingru-critic.yaml`、`configs/training/rloo-all-characters.yaml`（含 `maxGradNorm: 1.0` 与余弦学习率调度）。
- 更新 `online.py`、`console.py`、`dashboard.py`、`dashboard_ui.html` 与 `docs/engine.md`，移除 `combat_survival` 展示并新增战斗/非战斗熵、平均选择概率、PPO 裁剪率与近似 KL 曲线。
- 完成全量单元测试、`ruff check` 以及 5 角色 `--debug-validation` 在线 2 轮冒烟验证。

验收：
- [x] `pytest tests/autospire tests/kernels -q`（`838 passed, 30 skipped`）与改动文件 `ruff check` 全通过。
- [x] 5 角色 `--debug-validation` 实跑 2 轮通过，行为审计误差 `0.0001 < 0.005`，所有 v2 指标有限且面板可解析。
- [x] 规格与工单验收勾选完毕。
