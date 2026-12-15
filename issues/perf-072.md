---
id: perf-072
title: 集成细粒度流水线改造并完成本地 Metal 回归与单台 Colab L4 同机对照验收
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-069, perf-070, perf-071]
---

[细粒度流水线、高并行度与代码结构优化规格](../specs/fine-grained-pipeline-and-structure-20261214.md)

## 改造范围

1. 集成 `perf-069`、`perf-070`、`perf-071`，检查跨模块契约与基准脚本兼容性，跑通全量本地 `ruff`、`ty`、`pytest` 及 Metal 续训/评估/恢复回归。
2. 在单台 Colab L4 上与 `4ec25592` 执行同机对照（`bench_root.py`、`bench_gpu.py learner --fusion --sync-stages`、`bench_gpu.py online` `round/1` / `streaming/1` / `streaming/2` 16×4 与 32×4），用毕停机并核实 `colab sessions` 为空。
3. 写入 `reports/fine-grained-pipeline-20261214.md` 与 `reports/fine-grained-pipeline-20261214.json`。

## 验收条件

- [x] 全量本地静态检查、`pytest` 与 Metal 回归通过；L4 9 个 CUDA/Triton 单测文件 219 passed, 1 skipped。
- [x] 单台 Colab L4 经 3 轮迭代完成最终同机配对对照，报告已写入 `reports/fine-grained-pipeline-20261214.md` 与 `.json`，远端实例已释放（`colab sessions` 为空）。
- [x] 已完成 Rust 原生下沉与单池按槽释放（`rollout.rs` / `routes.rs` / `scene/ffi.rs`），Colab L4 同机配对验证通过（`reports/rust-native-pushdown-20261215.md` 与 `.json`）：`16×4 round/1` **+19.5%**、`16×4 stream/1` **+4.1%**、`16×4 stream/2` **+2.8%**、`32×4 stream/2 r10` 零 Rust arena OOM 稳定跑完 10 轮且峰值 RSS 降低 **454–785 MB**，`update_seconds` 全线下降 **18.2%–28.8%**。
