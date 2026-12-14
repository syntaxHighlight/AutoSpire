---
id: perf-051
title: Actor 批内非主干核融合与静态发射优化
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-045, perf-046, perf-050]
---

[CUDA 全链路优化规格](../specs/cuda-end-to-end-training-20261213.md)

## 背景与现状

完成主干 CUDA Graph（~1.4 ms）并将 CPU 打包迁出设备线程后，Actor `_sample` 内剩余的主要耗时集中在非主干的细碎 Eager GPU 发射（[root-forward-20261213.md](../reports/root-forward-20261213.md#L27-L35)，30 根批次 GPU 真实计算仅 ~0.65 ms，宿主发射却高达 ~11.7 ms）：
1. **历史推进（3.41 ms / 66.3 核）**：`src/autospire/torch_model/history.py:54-70`（`HistoryMinGRU.advance`）用逐层逐算子 Python eager 循环计算 `policy_linear` + `where` + 3× `sigmoid`（未用融合 Triton 核）；`history.py:119-125`（`encode_steps`）存在 Python 循环构建索引。
2. **场景准备（4.11 ms / 73 核）**：`src/autospire/torch_model/scene_encoder.py:291-335`（`encode_raw`）在叶折叠、地图多跳与双向关系阶段发射数十个微小算子。
3. **动作头与采样（3.11 ms / 48 核）**：`recipe_policy.py:898-940`（`_score_decisions`）与 `sample_roots_arrays` 发射 ~48 个微小算子。

## 改造范围

- **融合 `HistoryMinGRU.advance` 与向量化 `encode_steps`**：
  - 在 `src/kernels/_triton_cuda.py` 提供融合 CUDA Triton 递推核（支持 `T = 1` 及任意 `T >= 1`，单核完成门控、候选激活与状态更新），替换 `HistoryMinGRU.advance` 的逐算子 eager 循环。
  - 向量化 `HistoryEncoder.encode_steps` 的索引组装，消除 Python `for` 循环。
- **压低 `SceneEncoder.encode_raw` 与 `_score_decisions` 的 CUDA 发射开销**：
  - 针对 `SceneEncoder`（叶折叠/关系 scatter + RMSNorm）与 `_score_decisions`（SwiGLU + softcap + 分段 log-softmax）落地 Triton 融合算子，或基于实测冷启动/稳态净收益评估动态 `torch.compile` / 扩大静态分桶 CUDA Graph 覆盖范围。
  - 若引入新的 Triton 融合核或图扩展，须确保不破坏 `perf-045` 的双流安全与 `perf-046` 的冻结缓存原址刷新语义。
- **非目标**：不改变 Metal/CPU 参考实现；不引入冷启动远超收益的静态编译（沿用 [compile-shapes-20261213.md](../reports/compile-shapes-20261213.md) 教训）。

## 验收条件

- [x] `HistoryMinGRU.advance` 在 CUDA 上走融合 Triton 核，`tests/kernels/` 覆盖 `T=1` 与 `T>1` 数值一致性测试通过。
- [x] 固定真实批次上，优化后的 `_sample` 相对参考 eager 路径保持合法动作一致、logP 有限且绝对误差 ≤ 0.005。
- [ ] L4 `scripts/bench_root.py` 实测中，`_sample` 非主干（历史推进 + 实体编码 + 场景准备 + 动作头 + 采样）宿主耗时合计从 ~11.7 ms 压至 ≤ 4.5 ms。
- [x] 本地 `ruff check`、`ty check`、`pytest -q tests/kernels tests/autospire` 及 L4 `pytest tests/autospire/test_cuda_graph.py` 全部通过。

## 2026-12-13 验证

L4 T=1 和 T>1 测试通过，8 个真实根批动作一致，最大 logP 误差 0.000079。非主干平均 7.51 ms，仍高于 4.5 ms。 [本地与 L4 验收证据](../reports/cuda-end-to-end-training-20261213.md)

## 第二轮收口衔接

- 历史推进（3.26 ms → ≤ 1.5 ms）与非主干总耗时（7.51 ms → ≤ 4.5 ms）缺口由 [perf-056](perf-056.md) 融合/向量化 `_encode_settled_vectors`、`encode_steps` 与 `extend_recurrent_packed` 收口。

## 第二轮实施与验证（2026-12-13）

Actor 按池化顺序融合历史记录，单步推进融合末层归一化。历史耗时由上轮的 3.26 ms 降到 2.23 ms，非主干合计由 7.51 ms 降到 6.06 ms。分轮输入不同，全部对照动作一致。 按本次确认的验收口径，性能目标作为预估值保留。未达到的数字不勾选，实施和验证已完成。 [第二轮同机实测](../reports/cuda-end-to-end-training-round2-20261213.md)
