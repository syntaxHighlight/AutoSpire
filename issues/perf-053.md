---
id: perf-053
title: 修复第一轮审查发现的前缀错位、张量键、Pinned 槽位与 Triton 核边界缺陷
status: done
category: bug
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md#第二轮收敛规格2026-12-13-审查与深度归因)

## 背景与现状

2026-12-13 对第一轮（`perf-045` ~ `perf-051`）实现的代码审查发现以下 4 类已确认缺陷或潜在崩溃/同步隐患，需在第二轮性能优化前先行修复：

1. **`prepare_prefixes` / `sample_prefixes` 混合强制前缀越界（已本地复现 `IndexError`）**：
   - `src/autospire/torch_model/recipe_policy.py:1211-1227`（`prepare_prefixes`）对所有请求（含 `len(legal) == 1` 的强制前缀）生成 `rows`、`parents` 与 `base_indices`，并隐含假设 `len(context.bases) == 1`。
   - `src/autospire/torch_model/recipe_policy.py:1369-1386`（`sample_prefixes`）将 `len(legal) == 1` 过滤进 `forced`，再把缩减后的 `batch_items` 传给 `_prefix_log_probs_batch(batch_items, prepared)`（`L1252-L1262`），导致 `base[base_idx]` 越界。
2. **`_prefix_log_probs_batch` 使用 `torch.Tensor` 作 `dict` 键**：
   - `src/autospire/torch_model/recipe_policy.py:1237-1251` 使用 `token_offsets: dict[torch.Tensor, int]` 与 `base_offsets`。一旦两个不同多元素张量发生哈希桶碰撞，Python 调用 `tensor_a == tensor_b` 会抛出 `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`。
3. **`_PinnedPool` 对 >64 KiB 传输仅分配 2 槽且 `to_device(list[bool])` 跨设备 dtype 不一致**：
   - `src/kernels/torch_device.py:72-88`（`_PinnedPool.acquire`）对 `capacity > 65536` 仅允许 2 个环形槽；8× 策略合批、3 批 Critic 和全轮历史打包的 128 KiB–4 MiB 传输若在同一微批内连续触发 3 次同桶传输，会直接 `event.synchronize()` 阻塞主机线程（Kineto 实测单策略微批仍有 `syncs: 2`）。
   - `src/kernels/torch_device.py:127-129` 对非 ndarray 序列按 `array.dtype.kind == "f"` 分支，使 `to_device([True, False], cuda_device)` 返回 `torch.long` 而 CPU/MPS 返回 `torch.bool`。
4. **CUDA 推理 Triton 核缺少局部边界守卫**：
   - `src/kernels/_triton_actor.py:24-169`：`fold_input`、`scatter_silu`、`relations`、`norm`、`decision_log_probs` 未守卫空输入（`len == 0` 发射 0-grid）或非连续张量；`_norm` 未将 `x` 转为 `tl.float32` 累加（传入 BF16 时精度退化）；`_score` 无条件 `tl.load(Bias)`，对无 bias 线性层会报错。
   - `src/kernels/_triton_cuda.py:64-73`（`advance_interleaved`）：未校验 `projected` 连续性与 `float32` dtype。

## 改造范围

- 修复 `RecipePolicy.prepare_prefixes` / `sample_prefixes`：跳过 `len(legal) == 1` 的强制前缀（或按非强制子集对齐 `rows`、`parents` 与 `base_indices`），并正确使用 `context.index` 支持 `len(context.bases) > 1` 的缓存上下文。
- 将 `_prefix_log_probs_batch` 中 `token_offsets` / `base_offsets` 改为以 `id(tensor)` 为键，并用并行列表保持张量引用存活。
- 调整 `_PinnedPool.acquire` 槽位上限：保持 `<= 64 KiB` 为 16 槽，将 `<= 4 MiB` 中等缓冲提升至 8 槽（`> 4 MiB` 保留 2 槽）；修复 `to_device` 对 `array.dtype.kind == "b"` 映射为 `torch.bool`。
- 为 `src/kernels/_triton_actor.py` 各入口及 `src/kernels/_triton_cuda.py:advance_interleaved` 补齐空张量早退、`.contiguous()`、`_norm` 内部 FP32 累加、`_score` 可选 bias 及输入 dtype 校验。

## 验收条件

- [x] `tests/autospire/test_recipe_policy.py` 新增回归测试，验证混合 `len(legal) == 1` 与 `len(legal) > 1` 请求调用 `prepare_prefixes` + `sample_prefixes(..., prepared=...)` 及多 base 缓存上下文结果与无 `prepared` 路径一致。
- [x] `tests/kernels/test_device_streams.py` 覆盖 `to_device([True, False], device)` 返回 `torch.bool` 及中等容量（如 256 KiB）连续 8 次 H2D 不触发环形槽同步阻塞。
- [x] `tests/kernels/test_actor_fusion.py` 覆盖空输入、非连续输入、无 bias `decision_log_probs`、BF16 `norm` 及 `advance_interleaved` 边界校验。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 全通过；L4 上相关 CUDA 测试通过。

## 第二轮实施与验证（2026-12-13）

修复强制请求过滤和多 base 行对齐，改按对象身份去重，补齐锁页缓冲、布尔类型与 Triton 核入口保护。L4 上八个连续 256 KiB 传输在事件未完成时不等待，第九个传输等待最早槽位。前缀与核边界回归通过。 [第二轮同机实测](../reports/cuda-end-to-end-training-round2-20261213.md)
