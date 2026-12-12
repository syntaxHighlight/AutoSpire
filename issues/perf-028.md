---
id: perf-028
title: 将在线 settled_steps 打包下沉至并发准备线程并压缩历史编码开销
status: done
parent: sim-000
category: enhancement
depends_on: []
---

# 背景

A100 53M 同步分项剖析显示，在线推理单批 `dev_ms_b ≈ 44 ms` 中：
- `advance_histories` 占 `10.95 ms/批`（其中 `settled_vectors` 占 `5.79 ms`，`pack_settled_steps` 目前在单 GPU 线程 `autospire-torch` 上串行执行，阻塞 GPU 派发）；
- `SceneEncoder` 占 `7.53 ms/批`（CPU 边遍历与索引拼装仍在 GPU 线程上执行）。

# 目标

1. 将在线批次所需的 `settled_steps` 准备/打包从单 GPU 线程下沉至 `RecipeActor._prepare_executor` 并发线程池（与 `prepare_decision` 同路径异步准备），避免阻塞 GPU 线程。
2. 审视并压缩 `HistoryEncoder` 在线步进与 `SceneEncoder` 在线边打包的剩余 Python/CPU 开销。

# 验收条件

- [x] `RecipeActor` 并发准备与历史状态归属行为保持完全等价，`tests/autospire/test_recipe_actor.py`、`test_history_mingru.py`、`test_recipe_policy.py`、`test_preparation_ownership.py` 全通过（`677 passed, 19 skipped`）。
- [x] `ruff check src tests` 与 `ty check` 0 错误。
- [ ] 在 CUDA 实测中，`advance_histories` / `dev_ms_b` 呈现可测量的下降，且 2 轮 `--debug-validation` `maxBehaviorLogProbabilityError < 0.005`（计划与 `perf-029` 一并上 L4/A100 联合验收）。

# 验证方式

- 本机：`uv run --project . --no-sync pytest -q tests/autospire/`
- 基准：与 `6e65d78b` 同配置对照 `dev_ms_b` 与 `cap_s`。
