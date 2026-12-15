---
id: perf-073
title: 引入 parking_lot/crossbeam-channel 与 PyO3 3.14t + rust-numpy 扩展底座
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格](../specs/pyo3-settled-step-and-backpressure-20261215.md)

## 改造范围

1. Cargo 与构建链：`vendor/spire-sim/tools/campaign-workspace.toml`、`spire_native/Cargo.toml`、`spire_native/build.rs`、`vendor/spire-sim/tools/build_campaign.py`、`scripts/prepare_colab.sh`、`vendor/spire-sim/campaign/Cargo.lock`。
2. Rust 并发底座：`spire_native/src/training/pool.rs` 与 `rollout.rs` 切换 `parking_lot::{Mutex, Condvar}` 与 `crossbeam_channel::bounded`。
3. PyO3 3.14t 扩展模块：`spire_native/src/py_ext.rs`（`#[pymodule(gil_used = false)]` + `rust-numpy 0.30`）、`src/autospire/engine/native_ext.py` 与 `tests/autospire/test_native_ext.py`。

## 验收条件

- [x] `env -u PYTHON_GIL python3 vendor/spire-sim/tools/build_campaign.py --test` 纯 Rust 单测通过（无 `libpython` 依赖：`spire-native` 34 passed、`spire-campaign` 5 passed）。
- [x] `PYO3_PYTHON="$PWD/.venv/bin/python" .venv/bin/python vendor/spire-sim/tools/build_campaign.py` 构建通过并生成 `_spire_native.so`，已同步 `vendor/spire-sim/campaign/Cargo.lock`。
- [x] `_spire_native` 加载后 `sys._is_gil_enabled() is False`，`rust-numpy` 原地 `PyReadwriteArray1` 直写、只读零拷贝返回及 8 线程并发测试通过（`tests/autospire/test_native_ext.py`）。
- [x] `.venv/bin/ruff check src/ tests/`、`.venv/bin/ty check src/` 与核心 `pytest`（63 passed, 3 skipped）全部通过。
