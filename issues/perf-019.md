---
id: perf-019
title: 消除训练批规划 plan_scenes 与 plan_critic 的 CPU 二次开销
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

已发布 · 已授权实施 · 2026-12-06

消除接入场景压缩后 [recipe_batching.py](../src/autospire/mlx_model/recipe_batching.py) 中 `plan_scenes` 与 `plan_critic` 的纯 Python 嵌套循环瓶颈（32 局实测占更新耗时 21.5%–23.9%，共 4.48 s，其中 `plan_scenes` 4.02 s、`plan_critic` 0.36 s）。同时缓存 `SceneEncoding.compression_work` 避免重复计算。[规格 A1](../specs/local-training-performance-20261206.md#5-测试与验收)

- [x] 展开 `plan_scenes` / `plan_critic` 内层 `CompressionWork` 标量累加与循环不变量，消除内层高频 dataclass 分配，并为数学上严格最优的整段（不会超过预算且不可能被任何切分降低代价）提供 O(N) 快速路径。
- [x] `tests/autospire/test_recipe_batching.py` 全部通过（离线环境未装 `z3-solver`，`test_batch_planning_z3.py` 跳过），已补充压缩场景与快速路径边界的精确 DP 对照测试并在 1,952 次随机规划中核验输出逐批一致。
- [x] 同第 267 轮 32 局样本复测 `_plan_recipe_update` 由 4.484 s 降至 0.174 s（`plan_scenes` 4.015 s → 4.6 ms、`plan_critic` 0.361 s → 61.3 ms），同步 profiling 批规划总计 0.118 s（占比 21.5% → 1.0%）。

2026-12-06 完成，实现见 [recipe_batching.py](../src/autospire/mlx_model/recipe_batching.py) 与 [scene_layout.py](../src/autospire/mlx_model/scene_layout.py)，回归见 [test_recipe_batching.py](../tests/autospire/test_recipe_batching.py)。独立代码审查确认快速路径代数下界严格成立。
