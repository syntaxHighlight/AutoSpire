---
id: perf-022
title: 轻量化在线推理批处理、复用 scene_layout 并修复 Metal 动态模板重编译
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
parent: null
---

已发布 · 已授权实施 · 2026-12-06

降低在线采集与推理的 GPU/CPU 延迟，防止训练更新提速后采集反超成为新的关键路径，同时修复 Metal 自定义内核将动态 `B`/`T` 编入编译模板导致的 JIT 重编译。[规格 A4](../specs/local-training-performance-20261206.md#5-测试与验收)

- [x] 为在线冻结 `RecipeActor` 实现 `enable_frozen_cache` / `disable_frozen_cache` 与 `load_weights` 自动刷新、`update()` 自动失效，缓存融合场景权重、操作表与压缩层权重；将 `decisions()` 切至批处理版根决策评分，并在 `RecipePolicyDecision.choice_contexts` 缓存 `_choice_context`。
- [x] 修复 [recipe_runtime.py](../src/autospire/mlx_model/recipe_runtime.py) 中 Prefix 请求虚耗 `work_limit` 的记账（改为 `1`），合并 `_sample()` 中的 `logp` 批量同步并在退出时还原外部传入模型缓存状态。
- [x] 在 [recipe_steps.py](../src/autospire/mlx_model/recipe_steps.py) 保留 `after_scene` 并由 [recipe_runtime.py](../src/autospire/mlx_model/recipe_runtime.py) 传给 `prepare_decision`，消除同一帧重复 `scene_layout()`（单位请求 `host_prepare_service_ms` 降 23.9%）。
- [x] 修复 [mlx_affine_scan.py](../src/kernels/mlx_affine_scan.py) 与 [_mlx_segmented_readout.py](../src/kernels/_mlx_segmented_readout.py)，改从输入 `*_shape` 动态读取 `B`/`T`。
- [x] `tests/kernels/`（154 passed）与相关 Python 回归全通过；实机 32 局 4,303 策略决策 `--debug-validation` 最大行为 logP 误差 `0.002799 < 0.005`；交错对照 width=8 `decisions()` 冻结缓存 5.70 ms vs 未缓存 5.80 ms，批处理评分单测 0.54 → 0.34 ms。

2026-12-06 完成，已通过独立代码审查并补全 `update()` 缓存失效、外部模型退出还原与梯度流回归测试。
