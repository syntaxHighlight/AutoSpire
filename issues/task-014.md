---
id: task-014
title: 训练主循环、检查点 v5、配置、仪表盘与文档全链路集成
status: todo
depends_on: [task-011, task-012, task-013, task-015, task-016]
category: enhancement
---

# 目标

按 [specs/critic-and-credit-v2.md](../specs/critic-and-credit-v2.md)、[specs/model-architecture-v2.md](../specs/model-architecture-v2.md) 与 [specs/training-schedule-and-curriculum-v2.md](../specs/training-schedule-and-curriculum-v2.md) 完成训练循环、3 头软 BCE + `L_rel`、双时间尺度信用、归一化熵与自适应熵、后继退火短路、检查点 `autospire-checkpoint-v5`、仪表盘 UI 与文档全链路集成。

# 修改边界

- `src/autospire/rollouts/recipe_collection.py`
- `src/autospire/training/{rloo_math.py,rloo.py,credit_diagnostics.py,online.py,checkpoint.py,publication.py,dashboard.py,dashboard_ui.html}`
- `src/autospire/config.py`、`configs/training/base.yaml`
- `deploy/dashboard-worker/public/{dashboard-config.json,index.html}`（经 `sync-ui.sh` 同步）
- `docs/{architecture.md,training-guide.md,adr/0003-rloo-combat-gae-and-privileged-critic.md}`
- 受影响的 `tests/autospire/*`

# 验收条件

- [ ] `CC-3`：端到端训练、3 头软 BCE + `L_rel`、`autospire-checkpoint-v5` 往返与仪表盘零漂移全部通过
- [ ] 全量 `ruff check`、`ty check`、`pytest` 与 `node --test` 全绿
