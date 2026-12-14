---
id: perf-048
title: Learner 微批去碎片化：向量化损失、后继读出 Triton 核与无拷贝 QKV
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-047]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

在 L4 上，单个策略微批的 Kineto 记录仍高达 **2,757 个 CUDA 活动（其中 1,837 个 < 5 μs）**（[learner-utilization-20261213.md](../reports/learner-utilization-20261213.md#合批后的-learner-优化复测)），主要来源：
1. `src/autospire/torch_model/recipe_policy.py:1514, 1564` 先将打包的 1D 损失/概率/熵张量 `unbind()` 为数百个 0-D 标量，随后 `src/autospire/training/rloo.py:440-567`（`_block_loss` / `_stack_reports`）又按 episode `_Block` 逐块 `stack()` 并各执行 ~25 个小算子。
2. `src/kernels/torch_scene_attention.py:23, 649-650` 将 `_MAX_CUDA_READOUT_QUERIES` 设为 16，但 `_successor_readout_packed`（`recipe_policy.py:875-896`）的查询行数中位数 ~57（> 16），导致后继读出几乎必然回退到 `_bucketed_scene_attention` → FP32 带 bool mask 的填充 SDPA（丧失 Triton 分块优势并引入 CPU `argsort` 与 H2D）。
3. `src/kernels/_triton_cuda.py:348, 469` 在 Triton 自注意力入口对 `q, k, v` 无条件调用 `.contiguous()`，但来自 `.chunk(3, dim=-1)` 的视图已满足 `stride(-1) == 1` 且内核本身已接收全部 stride，造成每层 3 次冗余全张量拷贝。
4. `recipe_policy.py:844-872`（`_successor_pack_packed`）分散发起多达 7 次 `to_device`；`recipe_policy.py:1540` 逐决策调用 `_choice_context`，`recipe_policy.py:981-1028`（`_prefix_log_probs_batch`）逐前缀在 Python 循环里切片索引。

## 改造范围

- **物理微批损失向量化**：
  - 消除 `recipe_policy.py` → `rloo.py` 之间 `unbind()` 再按 `_Block` `stack()` 的标量往返，改为对整个物理微批一次性向量化计算 PPO ratio/clip、分域熵、KL、clip fraction、后继 MSE 与统计量（精确保留 `episodeSum`、`balancedByPhase` 与 `audit_behavior` 定位语义）。
- **2D 分块 Triton 分段读出核（支持 `Q >= 1` 与 FP32）**：
  - 在 `src/kernels/_triton_cuda.py` 实现 2D 分块（如 `BLOCK_Q=32, BLOCK_K=32`）的 Triton 分段读出前向与无原子反向核，支持任意 `Q >= 1`、`D <= 64` 及 FP32 精度（守住后继末层 FP32 读出语义）。
  - 在 `src/kernels/torch_scene_attention.py` 移除 CUDA 路径对 `_MAX_CUDA_READOUT_QUERIES = 16` 的填充 SDPA 回退。
- **消除 Triton 注意力非必要 `contiguous()` 拷贝**：
  - 在 `_triton_cuda.py:348, 469` 及对应反向入口，仅在 `tensor.stride(-1) != 1` 时调用 `.contiguous()`，直接消费 stride 对齐的 Q/K/V 视图。
- **合并后继与前缀打包**：
  - 将 `_successor_pack_packed` 的多次 `to_device` 合并为单次打包传输；批量化 `_choice_context` 路由编码并向量化 `_prefix_log_probs_batch`。
- **非目标**：不改变 PCGrad 投影逻辑、不改变 Metal/CPU 算子路径。

## 验收条件

- [x] 新增/更新 `tests/kernels/` 测试，验证 2D 分块 Triton 读出核（含 `Q > 16`、变长多场景、FP32/BF16 前反向）与 stride-aware QKV 自注意力相对参考实现数值一致。
- [x] `rloo.py` 与 `recipe_policy.py` 物理微批损失向量化后，单步损失、梯度、行为审计误差与原实现在浮点容差内一致（`test_rloo.py`、`test_recipe_policy.py` 全通过）。
- [x] L4 单策略微批 Kineto 追踪中，CUDA 活动数较 2,757 基线降幅 ≥ 40%，且后继读出在 `Q > 16` 不再触发填充 SDPA 回退。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过。

## 2026-12-13 验证

L4 分段读出与视图反向测试通过。合批 8 行为审计误差 0.000127。单策略微批 1,794 个 CUDA 活动，较历史下降 34.9%，未达 40%。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)

## 第二轮收口衔接

- 单策略微批剩余活动数缺口（1,794 → ≤ 1,500，其中 1,108 个 < 5 μs）由 [perf-056](perf-056.md) 通过训练路径 `SceneEncoder` Triton 反向核融合收口。
- 微批内 2 次同步隐患由 [perf-053](perf-053.md) 扩容 `_PinnedPool` 中等缓冲环形槽位一并排查修复。

## 第二轮实施与验证（2026-12-13）

第二个策略微批记录到 1,500 个 CUDA 活动，较 2,757 降低 45.6%。此前的非填充读出和 QKV 步幅回归仍通过。该数据来自种子 76312640 的单个微批。 [第二轮同机实测](../reports/cuda-end-to-end-training-round2-20261213.md)
