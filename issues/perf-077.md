---
id: perf-077
title: 补测编译态 FlexAttention 对照并完成单台 Colab L4 端到端配对验收
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-074, perf-075, perf-076]
---

[PyO3 3.14t 底座、整步 SettledStep 下沉、水位背压与批打包直写规格](../specs/pyo3-settled-step-and-backpressure-20261215.md)

## 改造范围

1. `scripts/bench_varlen.py`：复用 Round 3 `varlen_attn` L4 结论（Triton 3.275 ms vs Varlen Flash 6.186 ms），新增编译态 `torch.nn.attention.flex_attention` 同机基准对照。
2. 在单台 Colab L4 上对 `base (ddd17645)` 与 `next` 执行完整配对基准（`bench_varlen.py`、`bench_root.py`、`bench_gpu.py learner`、`online` `16×4`/`32×4` 及 `32×4 stream/2 r10`），用毕停机并核实 `colab sessions` 为空，写入报告。

## 验收条件

- [x] `FlexAttention` L4 实测数据与保留自写 Triton 决策已留档（`reports/pyo3-settled-backpressure-20261215.md`：`FlexAttention` 在 `T=57,700` 下 `create_block_mask` 触发 24.83 GiB OOM，`varlen_flash` 6.146 ms 慢于 Triton `64×32` 的 3.270 ms）。
- [x] Colab L4 全套配对验证完成，实例 `asp-pyo3` 已停止且 `colab sessions` 核实为空，报告已写入 `reports/pyo3-settled-backpressure-20261215.md` 与 `.json`。
