---
id: task-017
title: 优化 Learner MoE 线性层路径与大批量 Phase A FFN 门控
status: done
depends_on: []
parent: gpu-learner-optimization
category: enhancement
---

# 目标

消除 Learner 端 MoE 层的 `F.grouped_mm` SM80 回退与偏置全量物化（基线实测涉及 `~4.25s/轮`），并修复 Phase A 百万行大批量下 `triton_linear_swiglu` 慢核问题（基线实测 `0.374s/16次`），同时保持 Actor CUDA Graph 推理路径与 BF16 数值语义不变。

关联规格：[specs/gpu-learner-optimization.md](../specs/gpu-learner-optimization.md)

# 现状与修改边界

**独占写入范围**：
- `src/autospire/torch_model/layers.py`
- `tests/autospire/test_bf16_projections.py`（或 `tests/autospire/test_perf_layers.py`，按现有测试结构补充单测）

**改动要求**：
1. 在 `src/autospire/torch_model/layers.py` 中：
   - 新增 `_learner_grouped_mm_enabled()`，读取环境变量 `AUTOSPIRE_LEARNER_GROUPED_MM`（默认 `"0"`），与 Actor 用的 `AUTOSPIRE_CUDA_GROUPED_MM`（默认 `"1"`）解耦；
   - 在 `TransformerLayer.training_residual` 处理 `character_slices`（`len > 1`）时，仅当 `_learner_grouped_mm_enabled() and _can_use_grouped_mm(...)` 才走 `F.grouped_mm`，默认走逐角色切片 `parts = [_training_ffn(inputs[start:stop], weights.ffns[name].bind()) for name, start, stop in character_slices]`，再 `pad_tokens(torch.cat(parts), len(tokens))`（原生命中 Blackwell `nvjet_sm120` 并融合 bias，消除 `bi_rows`/`bo_rows` `cat(expand)`、`aten::add`、`reduce_kernel` 及 `cudaMemcpyAsync` host 等待）；
   - 顺手检查 `_training_ffn` 本身是否还有多余拷贝或低效实现，确保其直接使用 `F.linear`（内部走 `addmm`）；
   - 在 `TransformerLayer.projection_residual` 中，为无梯度 `triton_linear_swiglu` 快速路径增加行数门控 `len(ffn_in_tokens) <= 16384`，使大批量 Phase A Critic 前向直接走 `policy_linear`（cuBLAS `nvjet_sm120`）+ `_swiglu`，保留 Actor 小批量推理融合收益。
2. 严禁修改 `actor_graph.py` 行为或破坏 Actor CUDA Graph 捕获。

# 验收条件

- [ ] 默认配置下，Learner `training_residual` 对多角色 `character_slices` 不调用 `F.grouped_mm`，且开启 `AUTOSPIRE_LEARNER_GROUPED_MM=1` 时仍可切换对照；前向输出与反向梯度与参考实现数值对齐。
- [ ] `projection_residual` 在 `len(ffn_in_tokens) > 16384` 时跳过 `triton_linear_swiglu` 走 `policy_linear + _swiglu`，在 `<= 16384` 时保持原有路径。
- [ ] `ruff check`、`ty check` 与 `pytest tests/autospire/test_bf16_projections.py tests/autospire/test_perf_layers.py tests/autospire/test_cuda_graph.py` 全部通过。
