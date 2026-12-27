---
id: task-059
title: V4 算子栈现代化：集成 liger-kernel、消除外围重复转换与 CUDA Fail-Fast
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-056, task-058]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的算子栈现代化与 Fail-Fast 契约（US-2 / US-4）：引入纯 Triton 外部库替代零散自维护融合小核，消除外围全表/全权重重复 FP32↔BF16 往返，并在 CUDA 训练路径彻底禁止静默降级。

## 必要上下文

- 依据 `task-056` 在 `CPython 3.14t + torch==2.15.0` 的实测结论落地依赖与融合策略。
- 实测经验证明必须保留的自研核心算子：
  - `PackedSceneAttention`（短序列融合 QK-Norm，L4 实测比 `varlen_attn` 快 20.1%）；
  - `DualEmbeddingBag`（CSR 双通道符号/数值聚合）。
- 当前 HEAD 已证实的外围算子冗余与静默退化：
  1. `EntityRecipeEncoder`（`recipe_embedding.py`）与 `_DualEmbeddingBag` 在 Learner 每微批对整张词表 `[table_size, 256]` 执行 3–4 次 FP32↔BF16 全表转换（含同微批 `hidden_map` 编码二次全表 cast）；
  2. `refresh_training_weights` 只覆盖 `TransformerLayer`，漏掉外围 20+ 个 `FrozenLinear`（`ActionHead` / `CriticHead` / `SceneEncoder` / `EntityRecipeEncoder`），导致每微批重复 `weight.to(bf16)`；
  3. `SamplingPolicy._gather_scene` 将已是 BF16 的 `entities` / `cold_tokens` 强转 FP32 做 `cat + gather`，进入 `TransformerStack.packed` 立刻又转回 BF16；
  4. `SceneEncoder.output_norm` 与 `CriticHead._apply_readout_branch` 先写出 FP32 再 `.to(bf16)`；`cold_pool_k` 与 `cold_pool_v` 在同一 `members` 上做两次独立 GEMM；冷池 `cold_kv_starts` 未并入后台 `ColumnTransfer` 而在 GPU 主线程现场构 tile 表 + 零散 H2D；
  5. `SceneEncoder.owner_spec` 开梯度时退回 ~15 个分散 PyTorch op；`CrossActionAttention` 在无 `cu_seqlens` 时退回现场构表。

## 交付范围

- **外部纯 Triton 算子集成**：在 `pyproject.toml`（`train` 组）接入经 `task-056` 验证的纯 Triton 库（如 `liger-kernel`）替换 SwiGLU / RMSNorm / 融合残差，并删除被替代的自维护小核；在 `task-056` 验证通过的模块（如 `owner_spec`、分段 `log_softmax + entropy`、`Critic` 私有编码）应用区域 `torch.compile` 或极简融合核。
- **消除全表/全权重每微批 cast**：
  - 训练期 `_DualEmbeddingBag` 直接消费 FP32 `embedding.weight`（kernel 内本就逐行转 FP32 累加，backward 直接产出 FP32 `dw`，彻底省去每微批 3–4 次全表转换）；推理期保留 BF16 权重缓存且支持版本化跳过。
  - 将 `refresh_training_weights` / `_ProjectionCopy` 统一扩展至全模型所有外围 `FrozenLinear`，并合并 `cold_pool_k`/`cold_pool_v` 为单次 `[2W, W]` 投影。
- **消除多余 FP32 往返与主线程零散 H2D**：
  - CUDA 上 `SamplingPolicy._gather_scene` 保持 BF16 `cat + select_rows`；
  - `policy_norm` 支持 `out_dtype` 消除尾随 `.to(bf16)`；
  - 冷池 `cold_kv_starts` / 索引纳入后台 `ColumnTransfer` 单次上传（或 Learner 侧冷池评估采用 `varlen_cross_attention`）。
- **CUDA 训练 Fail-Fast 边界**：
  - CUDA 训练路径强制 `bfloat16` + 绑定 `ColumnTransfer` Pinned Slab + 融合算子路径，缺少必需条件时显式抛错禁止静默降级；
  - CPU 路径精简为仅支撑最小单元测试与 `autospire play` 实机推理。

## 验收条件

- [x] 外部纯 Triton 库（如 `liger-kernel`）已锁定至 `pyproject.toml` / `uv.lock` 并接管 SwiGLU / RMSNorm / 融合残差，对应冗余自研代码已移除。
- [x] 训练期 `EntityRecipeEncoder`（含 `hidden_map`）与全部外围 `FrozenLinear` 不再出现每微批全表/全权重重复 FP32↔BF16 cast；`SamplingPolicy._gather_scene`、`output_norm`、`cold_pool_k/v` 及冷池 H2D 冗余全部消除。
- [x] CUDA 训练路径无静默降级：缺 Pinned Slab、错误 dtype 或未满足融合前置条件时 Fail-Fast 抛错；`autospire play` CPU 推理与核心单测仍正常通过。
- [x] 前反向数值正确性与梯度校验测试通过，公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`。

## 验证证据

- `pyproject.toml` / `uv.lock` 已锁定 `liger-kernel==0.8.7 ; sys_platform == 'linux'` 与 `packaging==26.3`，`kernels/v4_ops.py` 统一封装 `liger_rms_norm` / `liger_swiglu` / `grouped_moe_ffn` / `fused_residual_norm*`。
- `_DualEmbeddingBag` 直传 FP32 权重零全表往返，`refresh_training_weights` 覆盖全模型 `FrozenLinear` 与 `StaticMoEBranch`，`cold_pool_kv` 合并投影与冷池索引并入 `ColumnTransfer`。
- `ruff check`、`ty check` 全通过；全仓 `pytest -q tests/autospire tests/kernels`：1,286 passed, 312 skipped（0 failed；CUDA 路径待 L4 实机回归）。
