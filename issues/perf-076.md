---
id: perf-076
title: 实现批打包 out-buffer 单遍直写并收缩旧 ctypes FFI 胶水层
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-073, perf-075]
---

[PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格](../specs/pyo3-settled-step-and-backpressure-20261215.md)

## 改造范围

1. `spire_native/src/py_ext.rs` 与 `src/autospire/torch_model/static_*.py`、`actor_graph.py`：提供 `pack_static_history_into`、`pack_static_actions_into`、`pack_static_scene_tiles_into` 等 `PyReadwriteArray1` 单遍直写原语，消除 `PackedSettledBatch` / `_settled_routes` / `HistoryRecords` 中间对象与二次拷贝；模型布局与 CUDA Graph 100% 留在 Python。
2. 逐步将热路径 `src/autospire/engine/native_*.py` 中的 `ctypes` + `weakref.finalize` 胶水迁移至 PyO3 `#[pyclass]`。

## 验收条件

- [x] `out`-buffer 单遍直写结果与原打包路径逐位一致（`tests/autospire/test_static_pack_native.py` 及 `static_pack.rs` 单测通过）。
- [x] 热路径静态打包已通过 PyO3 + `rust-numpy` 原地直写，全量本地及 L4 `ruff`/`ty`/`pytest` 通过。
