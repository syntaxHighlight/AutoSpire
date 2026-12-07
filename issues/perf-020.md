---
id: perf-020
title: 并行化留出评估并复用训练温引擎池
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

已发布 · 已授权实施 · 2026-12-06

解除 [online.py](../src/autospire/training/online.py) 留出评估中硬编码的 `concurrency=1`、`actor.set_producers(1)`、单 `lane,` 解包与每次冷建 `RecipeCollector` 的限制（268 轮中 8 次评估累计耗时 1,116.7 s，占总墙钟 12.9%，第 256 轮单次达 187.8 s）。底层 [recipe_collection.py](../src/autospire/rollouts/recipe_collection.py) 的 `collect_recipes` 已支持按 seed 固定 `policy_seed` 的多并发采集。[规格 A2](../specs/local-training-performance-20261206.md#5-测试与验收)

- [x] 训练引擎配置已是 `exact` RNG 模式时评估直接复用训练 `RecipeCollector` 温引擎池；否则按当前有效并发度创建并发评估池。
- [x] 解除单 `lane` 解包耦合，按全部 lanes 校验种子覆盖与结果归位，并在多角色评估时共享引擎并发池与 `RecipeActor` 生产者计数，同步修复 [console.py](../src/autospire/training/console.py) 多角色并发评估进度键。
- [x] `test_online_curriculum.py`、`test_online_metrics.py`、`test_recipe_collection.py` 与 `test_training_console.py` 全部通过；同第 267 轮权重 2 角色 × 8 种子（16 局）实测墙钟由 20.58 s 降至 4.48 s（4.59× 加速），两角色平均层数与平均剩余进度与单并发逐位一致。

2026-12-06 完成，实现见 [online.py](../src/autospire/training/online.py)、[recipe_collection.py](../src/autospire/rollouts/recipe_collection.py) 与 [console.py](../src/autospire/training/console.py)。说明：因 C# 引擎会话仅允许安装一次配方词表，复用带 `critic_inputs=True` 的训练温池时保留 `critic_inputs=True`，不影响评估行为与 RNG。
