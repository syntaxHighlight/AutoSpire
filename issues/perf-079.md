---
id: perf-079
title: 2D 向量化 Triton SwiGLU、Actor CUDA Graph 融合专家 FFN/RMSNorm 与 greedy 进图支持
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

对应 [第 1 轮优化规格](../specs/gae-capture-and-actor-graph-opt-20261217.md) 的 B 部分。

## 改造范围

1. **2D 向量化 `_swiglu_kernel`（`src/kernels/_triton_cuda.py`、`src/autospire/torch_model/layers.py`）**：
   - 将 `_swiglu_kernel` 改为 `(row, col)` 2D 连续分块访存，保留 BF16 双重舍入精度，并在 CUDA 推理路径启用。
2. **Actor CUDA Graph 融合优化（`layers.py`、`recipe_policy.py`、`static_backbone.py`、`_triton_cuda.py`）**：
   - `TransformerStack.packed_static` 启用 `fused_norm=True`。
   - `[G-L]` 角色专家层预融合 `shared (224w) + expert (448w)` 为单组 `672w` 堆叠权重，在 `packed_static` 中合并为单次分组 FFN（2 GEMM + 1 融合 SwiGLU），并调优 `triton_grouped_linear` 分块与去掉多余 `.contiguous()`。
3. **支持 `greedy=True` 走 `ActorGraphs`（`actor_graph.py`、`static_actions.py`、`_triton_actor.py`、`recipe_runtime.py`）**：
   - 移除 `not self._greedy` 限制；在 `_draw_roots` 中通过 `u < 0.0` 哨兵执行确定性 `argmax`（平局取最小索引），复用已捕获 CUDA Graph。

## 验收条件

- [x] 2D 向量化 `_swiglu_kernel` 前反向数值与参考实现一致，并在 `tests/kernels/` 补充回归测试。
- [x] `packed_static` 融合 `RMSNorm` + 单次分组专家 FFN 通过数值与 `VisibleRound` 对拍测试。
- [x] 贪心 CUDA Graph 与 eager 贪心动作完全一致，64 局 Ironclad `--greedy` 评估提速 ≥ 2×。

## 2026-12-18 验收

L4 验证了 BF16 前反向、专家与可见行对拍、贪心平局和图重放。同检查点、相同分批、独立进程各预热 4 局后，64 局 6,689 个动作完全一致，端到端提速 2.31 倍。相同分批的进程冷启动为 1.87 倍。旧版 eager 修正取数后，自然调度下两次对照提速 2.04 至 2.12 倍，但独立分批的动作序列不能保证相同。详见[验收报告](../reports/gae-capture-actor-graph-20261217.md)。
