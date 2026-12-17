---
id: perf-082
title: 优化 Learner Triton 内核与 Packed-QKV Attention 消除反向 aten::cat
status: done
depends_on: []
priority: p0
labels: [perf, kernels, learner]
spec: specs/learner-kernels-and-cohort-packing-20261218.md
---

## 目标

降低 GAE/RLOO Learner 的核心 CUDA/CPU 算子开销：

1. 将 `_add_norm` 与 `_add_norm_bwd` 升级为 multi-row 分块实现，并在 `_add_norm_bwd` 中融合/分块归约 `dw`，消除大矩阵 `dw.sum(0)`（~`192 ms`）。
2. 让 `_TritonSceneAttentionFn` 直接接收连续 packed `qkv` 并在反向直接写出 `dqkv`，消除 296 层 Transformer 反向的 `aten::cat([dq, dk, dv], dim=-1)` / `CatArrayBatchedCopy`。
3. 优化 `_Relations` / `_RelationsBackward` 的 CPU 调度开销与 `DWeight`/`DReverse`/`DEmbedding` 全局原子写竞争。

## 验收标准

- 对应单元测试覆盖前向与反向数值精度（含 BF16/FP32 梯度对齐），在 L4 CUDA 上全部通过。
- `bench_learner` 梯度余弦相似度 `>= 0.9995`，无 NaN/Inf。
- `ruff check` 与 `ty check` 零错误。

## 验收证据

2026-12-18 在同一 L4 验证了多行 ResidualNorm 及分块权重归约、打包 QKV 反向和关系边归约。自注意力反向测试禁止 `cat` / `stack`。两模式裁剪前梯度余弦最低 0.9999999923，未发现非有限值。L4 两组测试分别通过 508 和 12 项，本地 ruff 与 ty 均通过。见[内核测量及限制](../reports/learner-kernels-cohort-20261218.md)与[原始数据](../reports/learner-kernels-cohort-20261218.json)。
