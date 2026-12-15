---
id: perf-075
title: 下沉模型无关 SettledStep 到 Rust 并通过 PyO3 + rust-numpy 零拷贝暴露
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-073]
---

[PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格](../specs/pyo3-settled-step-and-backpressure-20261215.md)

## 改造范围

1. `spire_native/src/training/` 与 `py_ext.rs`：在 Rust 侧一次完成模型无关的 `SettledStep` 结算（`after_scene`、`actor_encoding`、`visible_*_rows`、`target_encoding`、`target_recipes`、`observed`、`history_csr`、`history_record`、`planning_record`），以 `#[pyclass(frozen)]` + 零拷贝 `rust-numpy` 视图暴露。
2. `src/autospire/representation/recipe_steps.py` 与 `src/autospire/rollouts/native_round.py`：薄化 `RecipeStep`，移除独立 Python `settle` 线程池（保留非原生路径单测兼容）。

## 验收条件

- [x] 原生 `SettledStep` 输出与现有 Python `RecipeStep` 逐字段完全一致（`tests/autospire/test_native_settle.py` 实测通过）。
- [x] 单步结算已融合为单次 PyO3 `settle_step` 调用（零 `_Actions._read()`、零中间 ctypes FFI 往返）。
