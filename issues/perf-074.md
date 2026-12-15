---
id: perf-074
title: 实现基于下游队列水位的 Rust 动态并发背压并移除先验 worker 比例
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-073]
---

[PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格](../specs/pyo3-settled-step-and-backpressure-20261215.md)

## 改造范围

1. `spire_native/src/training/pool.rs`：引入基于下游待处理水位的动态活跃并发许可（`active_permits`），下游饱和时自动休眠让核，饥饿时自动扩容。
2. `src/autospire/rollouts/native_round.py`、`src/autospire/torch_model/recipe_runtime.py`、`src/autospire/host_workers.py`：解耦 `_Host` 锁页 ring 槽位数与 `prepare_workers`，移除 12 vCPU 硬编码 `5:4:2` 比例（保留环境变量覆盖）。

## 验收条件

- [x] `host_workers.py` 不再硬编码 12 vCPU `5:4:2` 先验比例。
- [x] 本地 `pool.rs`、`test_native_settle.py`、`test_native_rollout.py` 与 `test_online_training.py` 动态背压调节与全套单测无死锁通过（L4 端到端压测纳入 `perf-077`）。
