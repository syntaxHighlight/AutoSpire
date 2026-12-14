---
id: perf-049
title: 优化器与参数发布向量化（Muon 批量 NS5、Fused AdamW 与轻量校验）
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

L4 实测单轮 `_validate_and_publish` 耗时 **~237 ms**（占单轮更新 5.4%，内含优化器步进 ~140 ms，见 [learner-utilization-20261213.md](../reports/learner-utilization-20261213.md)）。20M 模型单步优化本应在数毫秒量级，当前耗时来自大量逐张量循环与冗余拷贝：
1. `src/autospire/training/optimizing.py:95-124`（`MoonlightMuon.step`）：逐参数在 Python 循环中串行执行 5 步 FP32 Newton-Schulz（约上千个小 GEMM），未按同形状矩阵（如 8 层 QKV/O、30 个专家 FFN）合并批量 `torch.bmm` 与 `_foreach_*`。
2. `src/autospire/training/optimizing.py:170-209`（`CompanionAdamW.step`）：逐参数循环发射 ~2,000 个微小核，未使用 PyTorch `fused` / `_foreach_*`。
3. `src/autospire/training/rloo.py:863-884`（`_all_finite`、`_gradient_norm`）：对梯度、参数、优化器状态逐张量发射 ~1,100 个归约核并触发多次同步。
4. `src/autospire/training/rloo.py:898-923`（`_publish_update`）：每步前在 GPU 上逐个 `.clone()` 全部 ~308 个参数和 ~500 个优化器状态张量（~800 次分配与拷贝）用于失败回滚。

## 改造范围

- **`MoonlightMuon` 批量化**：按 `(rows, cols)` 形状对 2D 参数分组，使用 `torch.bmm` 批量执行 5 步 Newton-Schulz 正交化（保留 FP32 精度与极端值缩放保护 `peak > 1e15`），配合 `_foreach_mul_` / `_foreach_add_` 完成动量与权重衰减更新。
- **`CompanionAdamW` 向量化**：在 CUDA 上改用 `_foreach_*` 或 PyTorch `fused` AdamW，精确保留 `bias_correction=True/False`、权重衰减与 `eps` 语义。
- **合并有限性与范数检查**：用 `torch._foreach_norm` 与单次归约替代 `_all_finite` 的 ~1,100 次逐张量检查，保留 `_gradient_norm` 的次正规数保护与宿主双精度求和语义。
- **轻量事务回滚备份**：在 `_publish_update` 中使用预分配/平铺缓冲或 `_foreach_copy_` 替代每步 ~800 次独立 GPU `clone()` 分配，**100% 保持异常与非有限更新时的原子回滚契约**（参考 `tests/autospire/test_rloo.py:645-665`）。
- **非目标**：不改变学习率调度、检查点状态键名或优化器数学定义。

## 验收条件

- [x] `MoonlightMuon` 与 `CompanionAdamW` 更新结果相对原实现在浮点容差内一致（覆盖有无 `bias_correction`、缺席角色专家 `grad=None`、极端梯度范数场景）。
- [x] `tests/autospire/test_rloo.py` 中所有非有限梯度、非有限 Adam 槽位（`test_rloo_rejects_nonfinite_adam_slots_from_a_finite_gradient`）与步进异常回滚测试全部通过。
- [x] L4 20M 模型单轮 `_validate_and_publish` 墙钟从 ~237 ms 压至 ≤ 60 ms。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/autospire` 全通过。

## 2026-12-13 验证

CPU、Metal、CUDA 优化器对照和事务回滚通过。L4 合批 8 校验及发布独立 43 ms，并发 45 ms。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)
