---
id: perf-024
title: 采集端事件循环去阻塞与绑定/结算并行化
status: done
depends_on: []
category: enhancement
---

# 采集端事件循环去阻塞与绑定/结算并行化

关联规格：[v8 本地训练采集与更新吞吐优化](../specs/local-v8-throughput-optimization-20261207.md)

## 背景与问题

在 `2223a121` 基线（M4 Pro 14 核、Python 3.14t 无 GIL、28 路引擎、64 局/轮）下，`lag=0` 采集耗时 `5.12 s`，但单线程 `asyncio` 事件循环被同步 Python 处理占满 `4.31 s`（84%）：
- `recipe_binding_and_settlement_ms`：`3.14 s`
- `native_decode_ms`：`0.67 s`
- `host_prepare_service_ms`：`0.44 s`

单步串行耗时 `~1.13 ms` 导致 GPU 每次跑完 ~7.5 ms 批后队列里只攒到 6–7 个请求，使在线批宽被锁死在 `mean_w=6.2`（`lag=1` 下 `7.9`），远低于配置的 `rolloutBatchSize=16`。

## 交付范围

- 修改边界：`src/autospire/rollouts/recipe_collection.py`、`src/autospire/recipe_wire.py`、`src/autospire/recipes.py`、`src/autospire/critic_inputs.py`、`src/autospire/mlx_model/recipe_steps.py`、`src/autospire/mlx_model/recipe_runtime.py`、`src/autospire/engine/transport.py` 及对应测试。
- 具体工作：
  1. 剖析 `recipe_binding_and_settlement_ms`（`3.14 s`）具体热点，消除重复分配/冗余逐边拷贝与不必要校验（保留信任边界校验）。
  2. 利用 Python 3.14t 自由线程，将单局回执的 `bind_with_continuity` + `bind_critic_inputs` + `_Ledger.commit`（同一 `run_id` 严格串行，跨局并发）以及 `RecipeActor` 中的 `prepare_decision` 从单线程 `asyncio` 事件循环卸载到有界工作线程池，并按核数调优传输层 `_DECODE_WORKERS`。
  3. 保持确定性、错误处理与异常传播契约不变，不触碰 MLX 线程所有权。

## 验收条件

- [x] 剖析并显著降低单局绑定/结算 CPU 开销与事件循环阻塞时间（卸载 `_settle_reply` 与 `_prepare_root` 至有界自由线程池，加入取消安全 `shield` 等待；优化 `_same_coefficients`、`_slice` 空位置跳过与 `edge.position` 存在性判断，调优 `_DECODE_WORKERS`）。
- [x] `lag=0` 64 局采集下在线平均批宽由 `6.2` 升至 `10.2`（采集批数 `619 → 407`/轮），采集墙钟由 `5.12 s` 降至 `3.74 s`（单决策 `-32.0%`）。
- [x] 并发/采集/wire 相关与全量 `pytest`（835 passed, 30 skipped）及 `ruff check` 全通过，独立审查确认自由线程安全。
