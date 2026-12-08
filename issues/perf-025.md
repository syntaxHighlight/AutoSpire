---
id: perf-025
title: 在线推理宽批 GPU 路径加速
status: done
depends_on: []
category: enhancement
---

# 在线推理宽批 GPU 路径加速

关联规格：[v8 本地训练采集与更新吞吐优化](../specs/local-v8-throughput-optimization-20261207.md)

## 背景与问题

在 `lag=1` 基线下，`RecipeActor._sample` 的 `device_service_ms` 达 `8.3–11.1 s`（占采集墙钟 `97%`），`lag=0` 下为 `4.82 s`（占 `94%`）。微基准表明，除 12 层编译主干外，未编译的 `advance_histories`、`SceneEncoder`、`_read_training_decisions` 与 `sample_roots_arrays` 占单批 GPU/构图时间约一半，且存在冗余 Python 切片与分散 Metal 算子启动。

## 交付范围

- 修改边界：`src/autospire/mlx_model/recipe_policy.py`（在线推理路径）、`src/autospire/mlx_model/scene_encoder.py`、`src/autospire/mlx_model/recipe_runtime.py` 及对应测试。
- 具体工作：
  1. 对宽批（`w=8, 16, 24`）在线 `_sample` 做分阶段微基准剖析，定位除 12 层编译主干外最耗时的构图/算子环节。
  2. 优化在线 `decisions` / `_read_training_decisions` / `advance_histories` / `sample_roots_arrays` / `SceneEncoder` 路径（减少冗余同步、切片与小算子启动；评估并落地安全无抖动的 `mx.compile` 或融合优化）。
  3. 保证在线采样结果与训练重算 logP 误差严格满足 `< 0.005`。

## 验收条件

- [x] 在线 `_sample` 实现批宽无关向量化逆 CDF 采样（`w=24` 采样 `1.13 → 0.43 ms`，`-62%`）、`RecipePolicyDecision` 延迟切片与 `SceneEncoder._relate` 2-matmul 合并，无新增 Metal 编译抖动；`lag=1` 下 `device_service_ms` 由 `8.3–11.1 s` 降至 `6.7–7.3 s`。
- [x] 模型与 runtime 相关及全量 `pytest`（835 passed, 30 skipped，含新增 `test_sample_roots_arrays_is_batch_width_invariant` 与键长/`u==0`/跨批边界测试）和 `ruff check` 全通过。
- [x] 5 角色 2 轮实机 `--debug-validation` 行为 logP 审计最大误差 `0.000107 / 0.000139`（`< 0.005`）。
